from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agenttrace_sandbox.tracing import read_jsonl


DEFAULT_INPUT = Path("data/experiments/second_stage_1k_hq/wiki/repair_cards.jsonl")
DEFAULT_OUTPUT_ROOT = Path("data/experiments/active_reading_wiki_mvp")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def reject_eval_output(path: Path) -> None:
    resolved = path.resolve()
    eval_root = Path("data/eval").resolve()
    if resolved == eval_root or eval_root in resolved.parents:
        raise SystemExit(f"Refusing to write Active Reading outputs under shared eval data: {path}")


def clip_text(text: Any, limit: int) -> str:
    compact = " ".join(str(text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 3)].rstrip() + "..."


def evidence_by_type(card: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    evidence = card.get("evidence", [])
    if not isinstance(evidence, list):
        return []
    return [item for item in evidence if isinstance(item, dict) and item.get("type") == kind]


def evidence_text(card: dict[str, Any], kinds: list[str], max_items: int, max_chars: int) -> str:
    parts: list[str] = []
    for kind in kinds:
        for item in evidence_by_type(card, kind):
            label = str(item.get("file") or item.get("anchor") or kind)
            text = clip_text(item.get("text", ""), max_chars)
            if text:
                parts.append(f"{label}: {text}")
            if len(parts) >= max_items:
                return "\n".join(parts)
    return "\n".join(parts)


def repair_card_section(card: dict[str, Any], name: str, fallback: str = "") -> str:
    repair_card = card.get("repair_card", {})
    if not isinstance(repair_card, dict):
        return fallback
    section = repair_card.get(name, {})
    if not isinstance(section, dict):
        return fallback
    return clip_text(section.get("text", fallback), 900)


def problem_summary(card: dict[str, Any]) -> str:
    symptom = repair_card_section(card, "symptom")
    if symptom:
        return symptom
    text = evidence_text(card, ["issue_text", "pr_text"], max_items=2, max_chars=700)
    return clip_text(text, 900)


def format_paths(paths: Any, limit: int = 12) -> str:
    if not isinstance(paths, list):
        return ""
    clean = [str(path) for path in paths if str(path)]
    shown = clean[:limit]
    suffix = f" ... (+{len(clean) - limit} more)" if len(clean) > limit else ""
    return ", ".join(shown) + suffix


def make_active_reading_card(card: dict[str, Any]) -> dict[str, Any] | None:
    source_files = [str(path) for path in card.get("source_files", []) if str(path)]
    if not source_files:
        return None
    test_files = [str(path) for path in card.get("test_files", []) if str(path)]
    files = [str(path) for path in card.get("files", []) if str(path)]
    quality = card.get("quality", {}) if isinstance(card.get("quality"), dict) else {}
    source_diff = evidence_text(card, ["source_diff"], max_items=4, max_chars=900)
    test_diff = evidence_text(card, ["test_diff"], max_items=4, max_chars=650)
    issue_pr = evidence_text(card, ["issue_text", "pr_text"], max_items=2, max_chars=900)
    patch_intent = repair_card_section(card, "patch_intent", fallback="The source patch changes the localized files to address the reported bug.")
    test_oracle = repair_card_section(card, "test_oracle", fallback="Changed tests provide the nearest executable oracle.")

    localization_reason = (
        f"The repair touches source file(s): {format_paths(source_files)}. "
        f"These files are the primary implementation locations linked to the issue and source diff evidence."
    )
    if test_files:
        localization_reason += f" Test evidence is concentrated in: {format_paths(test_files)}."

    wiki = {
        "problem_summary": problem_summary(card),
        "active_reading_notes": clip_text(issue_pr, 1600),
        "root_cause_hypothesis": clip_text(
            f"The bug is localized by matching the issue/PR description to implementation changes in {format_paths(source_files)}. "
            f"The source diff indicates: {patch_intent}",
            1400,
        ),
        "localization_rationale": localization_reason,
        "repair_rationale": patch_intent,
        "test_oracle": test_oracle,
        "validation_plan": (
            f"Run the changed tests ({format_paths(test_files)}) and any focused project tests covering {format_paths(source_files)}."
            if test_files
            else f"Run focused project tests covering {format_paths(source_files)}."
        ),
        "source_evidence": clip_text(source_diff, 2400),
        "test_evidence": clip_text(test_diff, 1800),
    }
    return {
        "id": card.get("id", ""),
        "repo": card.get("repo", ""),
        "source_record": card.get("source_record", {}),
        "files": files,
        "source_files": source_files,
        "test_files": test_files,
        "active_reading_wiki": wiki,
        "quality": quality,
    }


def make_corpus_row(row: dict[str, Any]) -> dict[str, Any]:
    wiki = row["active_reading_wiki"]
    text = "\n\n".join(
        [
            f"Repository: {row.get('repo', '')}",
            f"Repair ID: {row.get('id', '')}",
            f"Problem Summary:\n{wiki['problem_summary']}",
            f"Active Reading Notes:\n{wiki['active_reading_notes']}",
            f"Root Cause Hypothesis:\n{wiki['root_cause_hypothesis']}",
            f"Relevant Source Files:\n{format_paths(row.get('source_files', []), limit=20)}",
            f"Localization Rationale:\n{wiki['localization_rationale']}",
            f"Repair Rationale:\n{wiki['repair_rationale']}",
            f"Test Oracle:\n{wiki['test_oracle']}",
            f"Validation Plan:\n{wiki['validation_plan']}",
            f"Source Evidence:\n{wiki['source_evidence']}",
            f"Test Evidence:\n{wiki['test_evidence']}",
        ]
    )
    return {
        "id": row.get("id", ""),
        "repo": row.get("repo", ""),
        "text": text,
        "metadata": {
            "source": "active_reading_wiki_mvp",
            "source_files": row.get("source_files", []),
            "test_files": row.get("test_files", []),
            "quality": row.get("quality", {}).get("overall"),
            "bug_fix_score": row.get("quality", {}).get("bug_fix_score"),
        },
    }


def make_fileloc_row(row: dict[str, Any]) -> dict[str, Any]:
    wiki = row["active_reading_wiki"]
    return {
        "id": row.get("id", ""),
        "repo": row.get("repo", ""),
        "problem_statement": wiki["problem_summary"],
        "candidate_files": row.get("files", []),
        "source_files": row.get("source_files", []),
        "active_reading_context": {
            "root_cause_hypothesis": wiki["root_cause_hypothesis"],
            "localization_rationale": wiki["localization_rationale"],
            "test_oracle": wiki["test_oracle"],
        },
        "metadata": {
            "source": "active_reading_wiki_mvp",
            "test_files": row.get("test_files", []),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic Active Reading Wiki MVP data from repair cards.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--min-quality", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    reject_eval_output(args.output_root)
    rows: list[dict[str, Any]] = []
    for card in read_jsonl(args.input) or []:
        quality = card.get("quality", {}) if isinstance(card.get("quality"), dict) else {}
        if float(quality.get("overall", 0)) < args.min_quality:
            continue
        row = make_active_reading_card(card)
        if row:
            rows.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.limit > 0:
        rows = rows[: args.limit]
    rows.sort(key=lambda item: str(item.get("id", "")))

    corpus_rows = [make_corpus_row(row) for row in rows]
    fileloc_rows = [make_fileloc_row(row) for row in rows]

    write_jsonl(args.output_root / "wiki" / "active_reading_wiki_cards.jsonl", rows)
    write_jsonl(args.output_root / "corpus" / "active_reading_wiki_corpus.jsonl", corpus_rows)
    write_jsonl(args.output_root / "fileloc" / "active_reading_fileloc.jsonl", fileloc_rows)

    summary = {
        "input": str(args.input),
        "output_root": str(args.output_root),
        "rows": len(rows),
        "corpus_rows": len(corpus_rows),
        "fileloc_rows": len(fileloc_rows),
        "min_quality": args.min_quality,
        "source_files_avg": sum(len(row.get("source_files", [])) for row in rows) / len(rows) if rows else 0,
        "test_files_avg": sum(len(row.get("test_files", [])) for row in rows) / len(rows) if rows else 0,
        "shared_eval_data_touched": False,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
