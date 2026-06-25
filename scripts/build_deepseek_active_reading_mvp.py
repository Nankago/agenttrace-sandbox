from __future__ import annotations

import argparse
import getpass
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agenttrace_sandbox.tracing import read_jsonl


DEFAULT_INPUT = Path("data/experiments/second_stage_1k_hq/wiki/repair_cards.jsonl")
DEFAULT_OUTPUT_ROOT = Path("data/experiments/deepseek_active_reading_mvp")
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
SOURCE_SUFFIXES = {
    ".py",
    ".pyi",
    ".pyx",
    ".pxd",
    ".pxi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".cpp",
    ".cc",
    ".cxx",
    ".c",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".kts",
    ".scala",
    ".sh",
    ".sql",
}
NON_SOURCE_PARTS = {"docs", "doc", "test", "tests", "testing", "changelog", "changes", "news"}
NON_SOURCE_NAMES = {"authors", "license", "notice", "readme", "changelog"}


SYSTEM_PROMPT = """You are building grounded Active Reading data for repository bug fixing.
Use only the provided evidence. Do not invent files, APIs, classes, errors, or tests.
Return one valid JSON object and no markdown."""


def reject_eval_output(path: Path) -> None:
    resolved = path.resolve()
    eval_root = Path("data/eval").resolve()
    if resolved == eval_root or eval_root in resolved.parents:
        raise SystemExit(f"Refusing to write DeepSeek Active Reading outputs under shared eval data: {path}")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clip_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def evidence_items(card: dict[str, Any], max_source: int, max_test: int, max_chars: int) -> list[dict[str, str]]:
    evidence = card.get("evidence", [])
    if not isinstance(evidence, list):
        return []
    selected: list[dict[str, str]] = []
    source_count = 0
    test_count = 0
    for item in evidence:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "")
        if kind == "source_diff":
            if source_count >= max_source:
                continue
            source_count += 1
        elif kind == "test_diff":
            if test_count >= max_test:
                continue
            test_count += 1
        elif kind not in {"issue_text", "pr_text", "other_diff"}:
            continue
        selected.append(
            {
                "id": str(item.get("id") or ""),
                "type": kind,
                "file": str(item.get("file") or ""),
                "anchor": str(item.get("anchor") or ""),
                "text": clip_text(item.get("text", ""), max_chars),
            }
        )
    return [item for item in selected if item["id"] and item["text"]]


def quality_ok(card: dict[str, Any], min_quality: float) -> bool:
    quality = card.get("quality", {}) if isinstance(card.get("quality"), dict) else {}
    return float(quality.get("overall", 0)) >= min_quality


def source_files(card: dict[str, Any]) -> list[str]:
    return [str(path) for path in card.get("source_files", []) if source_like(str(path))]


def source_like(path: str) -> bool:
    lowered = path.lower()
    name = Path(lowered).name
    stem = Path(lowered).stem
    if stem in NON_SOURCE_NAMES:
        return False
    if any(part in NON_SOURCE_PARTS for part in Path(lowered).parts[:-1]):
        return False
    return any(lowered.endswith(suffix) for suffix in SOURCE_SUFFIXES)


def test_files(card: dict[str, Any]) -> list[str]:
    return [str(path) for path in card.get("test_files", []) if str(path)]


def changed_files(card: dict[str, Any]) -> list[str]:
    return [str(path) for path in card.get("files", []) if str(path)]


def make_prompt(card: dict[str, Any], max_source: int, max_test: int, max_chars: int) -> str:
    evidence = evidence_items(card, max_source=max_source, max_test=max_test, max_chars=max_chars)
    payload = {
        "id": card.get("id", ""),
        "repo": card.get("repo", ""),
        "changed_files": changed_files(card),
        "known_changed_source_files": source_files(card),
        "known_changed_test_files": test_files(card),
        "evidence": evidence,
    }
    schema = {
        "bug_summary": "one concise paragraph grounded in issue/PR evidence",
        "failure_condition": "what input/state triggers the bug; cite evidence ids separately",
        "failure_condition_evidence_ids": ["E1"],
        "root_cause": "why the bug happens, grounded in issue/PR and source diff evidence",
        "root_cause_evidence_ids": ["E1", "E3"],
        "relevant_files": [
            {
                "path": "must be one of known_changed_source_files",
                "reason": "why this source file is relevant",
                "evidence_ids": ["source diff or issue/pr evidence ids"],
            }
        ],
        "repair_rationale": "why the source change fixes the bug",
        "repair_rationale_evidence_ids": ["source diff evidence ids"],
        "test_oracle": "what changed tests or test evidence assert",
        "test_oracle_evidence_ids": ["test diff evidence ids"],
        "edge_cases": ["optional grounded edge cases"],
        "validation_plan": "focused tests or checks to run",
    }
    return (
        "Create a grounded Active Reading JSON for this bug-fix PR.\n"
        "Rules:\n"
        "- Use only the evidence packet.\n"
        "- Every evidence id you cite must exist in the packet.\n"
        "- Every relevant file path must be from known_changed_source_files.\n"
        "- Do not list test files as relevant_files.\n"
        "- If evidence is weak, say so briefly, but still stay grounded.\n"
        "- Return JSON only, matching this schema.\n\n"
        f"Schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        f"Evidence packet:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def api_key_from_args(args: argparse.Namespace) -> str:
    if args.api_key_stdin:
        return getpass.getpass("DeepSeek API key: ").strip()
    value = os.getenv(args.api_key_env)
    if not value:
        raise SystemExit(f"Missing API key. Set {args.api_key_env} or pass --api-key-stdin.")
    return value


def deepseek_chat(
    *,
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    timeout: int,
    temperature: float,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    choices = payload.get("choices", [])
    if not choices:
        raise RuntimeError("DeepSeek response has no choices")
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    content = message.get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("DeepSeek response content is empty")
    return content


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model output is not a JSON object")
    return value


def evidence_index(card: dict[str, Any]) -> dict[str, str]:
    index: dict[str, str] = {}
    evidence = card.get("evidence", [])
    if not isinstance(evidence, list):
        return index
    for item in evidence:
        if isinstance(item, dict) and item.get("id"):
            index[str(item["id"])] = str(item.get("type") or "")
    return index


def list_of_strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item)]


def cited_ids(active: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in (
        "failure_condition_evidence_ids",
        "root_cause_evidence_ids",
        "repair_rationale_evidence_ids",
        "test_oracle_evidence_ids",
    ):
        ids.extend(list_of_strings(active.get(key)))
    relevant = active.get("relevant_files", [])
    if isinstance(relevant, list):
        for item in relevant:
            if isinstance(item, dict):
                ids.extend(list_of_strings(item.get("evidence_ids")))
    return ids


def validate_active_reading(card: dict[str, Any], active: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    known_sources = set(source_files(card))
    known_tests = set(test_files(card))
    evidence_types = evidence_index(card)
    existing_eids = set(evidence_types)

    for key in ("bug_summary", "failure_condition", "root_cause", "repair_rationale", "test_oracle", "validation_plan"):
        if len(clip_text(active.get(key, ""), 2000)) < 20:
            errors.append(f"too_short:{key}")

    all_cited = cited_ids(active)
    invalid = [eid for eid in all_cited if eid not in existing_eids]
    if invalid:
        errors.append("invalid_evidence_ids:" + ",".join(sorted(set(invalid))[:10]))

    relevant = active.get("relevant_files")
    if not isinstance(relevant, list) or not relevant:
        errors.append("missing_relevant_files")
    else:
        for item in relevant:
            if not isinstance(item, dict):
                errors.append("bad_relevant_file_item")
                continue
            path = str(item.get("path") or "")
            if path not in known_sources:
                errors.append(f"ungrounded_relevant_file:{path}")
            if path in known_tests:
                errors.append(f"test_file_as_relevant:{path}")
            item_eids = list_of_strings(item.get("evidence_ids"))
            if not item_eids:
                errors.append(f"missing_file_evidence:{path}")

    repair_eids = list_of_strings(active.get("repair_rationale_evidence_ids"))
    if not any(evidence_types.get(eid) == "source_diff" for eid in repair_eids):
        errors.append("repair_rationale_missing_source_diff_evidence")

    if known_tests:
        test_eids = list_of_strings(active.get("test_oracle_evidence_ids"))
        if not any(evidence_types.get(eid) == "test_diff" for eid in test_eids):
            errors.append("test_oracle_missing_test_diff_evidence")

    return not errors, errors


def make_mock_active_reading(card: dict[str, Any]) -> dict[str, Any]:
    src = source_files(card)
    tests = test_files(card)
    evidence_types = evidence_index(card)
    source_eids = [eid for eid, kind in evidence_types.items() if kind == "source_diff"]
    test_eids = [eid for eid, kind in evidence_types.items() if kind == "test_diff"]
    text_eids = [eid for eid, kind in evidence_types.items() if kind in {"issue_text", "pr_text"}]
    return {
        "bug_summary": "The issue and PR describe a bug fixed by changing the localized source files.",
        "failure_condition": "The failing behavior is described by the issue or PR evidence.",
        "failure_condition_evidence_ids": text_eids[:2],
        "root_cause": f"The source diff points to implementation behavior in {', '.join(src[:3])}.",
        "root_cause_evidence_ids": (text_eids[:1] + source_eids[:2]),
        "relevant_files": [
            {
                "path": path,
                "reason": "This changed source file contains the implementation repair.",
                "evidence_ids": source_eids[:1] or text_eids[:1],
            }
            for path in src
        ],
        "repair_rationale": "The source change updates the implementation so the reported behavior is handled correctly.",
        "repair_rationale_evidence_ids": source_eids[:2],
        "test_oracle": "The changed tests describe the expected behavior after the fix.",
        "test_oracle_evidence_ids": test_eids[:2],
        "edge_cases": [],
        "validation_plan": f"Run the changed tests: {', '.join(tests[:5])}" if tests else "Run focused project tests for the changed source files.",
    }


def make_accepted_row(card: dict[str, Any], active: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": card.get("id", ""),
        "repo": card.get("repo", ""),
        "source_record": card.get("source_record", {}),
        "files": changed_files(card),
        "source_files": source_files(card),
        "test_files": test_files(card),
        "deepseek_active_reading": active,
        "quality": card.get("quality", {}),
    }


def format_paths(paths: Any, limit: int = 20) -> str:
    if not isinstance(paths, list):
        return ""
    clean = [str(path) for path in paths if str(path)]
    shown = clean[:limit]
    suffix = f" ... (+{len(clean) - limit} more)" if len(clean) > limit else ""
    return ", ".join(shown) + suffix


def make_corpus_row(row: dict[str, Any]) -> dict[str, Any]:
    active = row["deepseek_active_reading"]
    relevant = active.get("relevant_files", [])
    relevant_text = "\n".join(
        f"- {item.get('path')}: {item.get('reason')}"
        for item in relevant
        if isinstance(item, dict)
    )
    text = "\n\n".join(
        [
            f"Repository: {row.get('repo', '')}",
            f"Repair ID: {row.get('id', '')}",
            f"Problem Summary:\n{active.get('bug_summary', '')}",
            f"Failure Condition:\n{active.get('failure_condition', '')}",
            f"Root Cause:\n{active.get('root_cause', '')}",
            f"Relevant Source Files:\n{format_paths(row.get('source_files', []))}",
            f"Localization Rationale:\n{relevant_text}",
            f"Repair Rationale:\n{active.get('repair_rationale', '')}",
            f"Test Oracle:\n{active.get('test_oracle', '')}",
            f"Edge Cases:\n{'; '.join(list_of_strings(active.get('edge_cases')))}",
            f"Validation Plan:\n{active.get('validation_plan', '')}",
        ]
    )
    return {
        "id": row.get("id", ""),
        "repo": row.get("repo", ""),
        "text": text,
        "metadata": {
            "source": "deepseek_active_reading_mvp",
            "source_files": row.get("source_files", []),
            "test_files": row.get("test_files", []),
            "quality": row.get("quality", {}).get("overall") if isinstance(row.get("quality"), dict) else None,
        },
    }


def make_fileloc_row(row: dict[str, Any]) -> dict[str, Any]:
    active = row["deepseek_active_reading"]
    return {
        "id": row.get("id", ""),
        "repo": row.get("repo", ""),
        "problem_statement": active.get("bug_summary", ""),
        "candidate_files": row.get("files", []),
        "source_files": row.get("source_files", []),
        "active_reading_context": {
            "failure_condition": active.get("failure_condition", ""),
            "root_cause": active.get("root_cause", ""),
            "relevant_files": active.get("relevant_files", []),
            "repair_rationale": active.get("repair_rationale", ""),
            "test_oracle": active.get("test_oracle", ""),
        },
        "metadata": {"source": "deepseek_active_reading_mvp", "test_files": row.get("test_files", [])},
    }


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    for row in read_jsonl(path) or []:
        source_id = str(row.get("id") or "")
        if source_id:
            done.add(source_id)
    return done


def load_accepted(path: Path) -> list[dict[str, Any]]:
    return [row for row in (read_jsonl(path) or []) if isinstance(row, dict)]


def summarize(output_root: Path, input_path: Path, accepted: list[dict[str, Any]], rejected_count: int, attempted: int) -> dict[str, Any]:
    summary = {
        "input": str(input_path),
        "output_root": str(output_root),
        "attempted_this_run": attempted,
        "accepted_total": len(accepted),
        "rejected_total": rejected_count,
        "accept_rate_total": len(accepted) / (len(accepted) + rejected_count) if (len(accepted) + rejected_count) else 0,
        "source_files_avg": sum(len(row.get("source_files", [])) for row in accepted) / len(accepted) if accepted else 0,
        "test_files_avg": sum(len(row.get("test_files", [])) for row in accepted) / len(accepted) if accepted else 0,
        "shared_eval_data_touched": False,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DeepSeek-grounded Active Reading Wiki MVP data from repair cards.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--min-quality", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--base-url", default=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL))
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--api-key-stdin", action="store_true")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-source-evidence", type=int, default=5)
    parser.add_argument("--max-test-evidence", type=int, default=5)
    parser.add_argument("--max-evidence-chars", type=int, default=1400)
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock output; does not call DeepSeek.")
    parser.add_argument("--dry-run-prompt", action="store_true", help="Print the first prompt and exit without calling DeepSeek.")
    args = parser.parse_args()

    reject_eval_output(args.output_root)
    accepted_path = args.output_root / "wiki" / "deepseek_active_reading_accepted.jsonl"
    rejected_path = args.output_root / "wiki" / "deepseek_active_reading_rejected.jsonl"
    raw_path = args.output_root / "raw" / "deepseek_active_reading_raw.jsonl"

    cards = [
        card
        for card in (read_jsonl(args.input) or [])
        if isinstance(card, dict) and quality_ok(card, args.min_quality) and source_files(card)
    ]
    rng = random.Random(args.seed)
    rng.shuffle(cards)
    if args.limit > 0:
        cards = cards[: args.limit]
    cards.sort(key=lambda item: str(item.get("id", "")))

    if args.dry_run_prompt:
        if not cards:
            raise SystemExit("No eligible cards.")
        print(make_prompt(cards[0], args.max_source_evidence, args.max_test_evidence, args.max_evidence_chars))
        return

    done_ids = load_done_ids(raw_path)
    api_key = "" if args.mock else api_key_from_args(args)
    attempted = 0
    rejected_count_start = sum(1 for _ in (read_jsonl(rejected_path) or []))

    for card in cards:
        source_id = str(card.get("id") or "")
        if source_id in done_ids:
            continue
        prompt = make_prompt(card, args.max_source_evidence, args.max_test_evidence, args.max_evidence_chars)
        attempted += 1
        raw_content = ""
        parsed: dict[str, Any] | None = None
        errors: list[str] = []
        for attempt in range(1, args.max_retries + 1):
            try:
                raw_content = json.dumps(make_mock_active_reading(card), ensure_ascii=False) if args.mock else deepseek_chat(
                    api_key=api_key,
                    base_url=args.base_url,
                    model=args.model,
                    prompt=prompt,
                    timeout=args.timeout,
                    temperature=args.temperature,
                )
                parsed = parse_json_object(raw_content)
                ok, errors = validate_active_reading(card, parsed)
                if ok:
                    row = make_accepted_row(card, parsed)
                    append_jsonl(accepted_path, row)
                    append_jsonl(raw_path, {"id": source_id, "status": "accepted", "model": args.model})
                    print(json.dumps({"event": "accepted", "id": source_id}, ensure_ascii=False), flush=True)
                    break
                append_jsonl(rejected_path, {"id": source_id, "status": "rejected", "errors": errors, "active_reading": parsed})
                append_jsonl(raw_path, {"id": source_id, "status": "rejected", "model": args.model, "errors": errors})
                print(json.dumps({"event": "rejected", "id": source_id, "errors": errors}, ensure_ascii=False), flush=True)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError, ValueError) as exc:
                errors = [f"{type(exc).__name__}: {exc}"]
                if attempt >= args.max_retries:
                    append_jsonl(rejected_path, {"id": source_id, "status": "error", "errors": errors})
                    append_jsonl(raw_path, {"id": source_id, "status": "error", "model": args.model, "errors": errors})
                    print(json.dumps({"event": "error", "id": source_id, "errors": errors}, ensure_ascii=False), flush=True)
                    break
                time.sleep(args.retry_sleep * attempt)

    accepted = load_accepted(accepted_path)
    corpus_rows = [make_corpus_row(row) for row in accepted]
    fileloc_rows = [make_fileloc_row(row) for row in accepted]
    write_jsonl(args.output_root / "corpus" / "deepseek_active_reading_corpus.jsonl", corpus_rows)
    write_jsonl(args.output_root / "fileloc" / "deepseek_active_reading_fileloc.jsonl", fileloc_rows)

    rejected_total = sum(1 for _ in (read_jsonl(rejected_path) or []))
    summary = summarize(args.output_root, args.input, accepted, rejected_total, attempted)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
