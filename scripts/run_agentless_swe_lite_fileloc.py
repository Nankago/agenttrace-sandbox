from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


SWE_BENCH_LITE_DATASET = "princeton-nlp/SWE-bench_Lite"
DEFAULT_MODEL = "/gfs/space/private/fengzl/Models/Qwen/Qwen3-1.7B-Base"
PATH_PATTERN = re.compile(r"(?<![\w./-])[\w./-]+\.[A-Za-z0-9_]+")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_swe_records(input_path: Path | None, split: str) -> list[dict[str, Any]]:
    if input_path is not None:
        return read_jsonl(input_path)
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "datasets is not installed. Install the optional benchmark dependency or pass "
            "--input /path/to/swe_bench_lite.jsonl."
        ) from exc
    dataset = load_dataset(SWE_BENCH_LITE_DATASET, split=split)
    return [dict(row) for row in dataset]


def changed_files_from_patch(patch: str) -> list[str]:
    files: list[str] = []
    seen: set[str] = set()
    for line in patch.splitlines():
        path = ""
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                path = parts[3]
        elif line.startswith("+++ b/"):
            path = line[6:]
        if path.startswith("b/"):
            path = path[2:]
        if path and path != "/dev/null" and path not in seen:
            seen.add(path)
            files.append(path)
    return files


def source_like(path: str) -> bool:
    lowered = path.lower()
    name = Path(lowered).name
    if lowered.startswith(("test/", "tests/")) or "/tests/" in lowered or name.startswith("test_"):
        return False
    if lowered.endswith((".md", ".rst", ".txt", ".yml", ".yaml", ".json", ".lock")):
        return False
    return True


def gold_source_files(record: dict[str, Any]) -> list[str]:
    files = changed_files_from_patch(str(record.get("patch", "")))
    source_files = [path for path in files if source_like(path)]
    return source_files or files


def repo_context(record: dict[str, Any], max_candidate_files: int, max_repo_chars: int) -> str:
    candidate_files = record.get("candidate_files")
    if isinstance(candidate_files, list):
        paths = normalize_paths([str(path) for path in candidate_files])
        if paths:
            return "Candidate repository files:\n" + "\n".join(paths[:max_candidate_files])

    for key in ("repo_structure", "file_tree", "repository_tree"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return f"Repository structure:\n{value.strip()[:max_repo_chars]}"
    return "Repository structure: unavailable."


def make_prompt(record: dict[str, Any], max_candidate_files: int = 800, max_issue_chars: int = 6000, max_repo_chars: int = 12000) -> str:
    issue = str(record.get("problem_statement") or "").strip()
    repo = str(record.get("repo") or "").strip()
    instance_id = str(record.get("instance_id") or record.get("id") or "").strip()
    return (
        "Repository: "
        + repo
        + "\n"
        + "Instance: "
        + instance_id
        + "\n\n"
        + "Issue:\n"
        + issue[:max_issue_chars]
        + "\n\n"
        + repo_context(record, max_candidate_files, max_repo_chars)
        + "\n\n"
        + "Task: identify up to 5 source files that are most likely to need edits to fix the issue.\n"
        + "Rank the files from most likely to least likely. Do not include tests, docs, or config files unless no source file fits.\n"
        + 'Return JSON only with one key named "source_files"; its value must be an array of repository file paths.\n'
        + "JSON:\n"
    )


def make_compact_prompt(record: dict[str, Any], max_candidate_files: int = 300, max_issue_chars: int = 3000) -> str:
    issue = str(record.get("problem_statement") or "").strip()
    repo = str(record.get("repo") or "").strip()
    instance_id = str(record.get("instance_id") or record.get("id") or "").strip()
    candidate_files = record.get("candidate_files")
    paths = normalize_paths([str(path) for path in candidate_files]) if isinstance(candidate_files, list) else []
    return (
        "Select source files to edit for this software bug.\n"
        f"Repository: {repo}\n"
        f"Instance: {instance_id}\n"
        f"Issue:\n{issue[:max_issue_chars]}\n\n"
        "Candidate files:\n"
        + "\n".join(paths[:max_candidate_files])
        + "\n\n"
        'Return exactly one line of JSON: {"source_files":["path/to/file.py"]}\n'
        "JSON:"
    )


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    start = text.find("{")
    while start >= 0:
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(value, dict):
                        objects.append(value)
                    start = text.find("{", index + 1)
                    break
        else:
            start = text.find("{", start + 1)
            continue
        if start < 0:
            break
    return objects


def extract_json_object(text: str) -> dict[str, Any] | None:
    objects = extract_json_objects(text)
    if not objects:
        return None
    for obj in reversed(objects):
        values = None
        for key in ("source_files", "files", "paths"):
            if key in obj:
                values = obj[key]
                break
        if isinstance(values, str):
            paths = normalize_paths([values])
        elif isinstance(values, list):
            paths = normalize_paths([str(item) for item in values])
        else:
            paths = []
        if paths:
            return obj
    return objects[-1]


def normalize_paths(paths: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for path in paths:
        clean = path.strip().strip("`'\",[](){}")
        clean = clean.removeprefix("./").removeprefix("a/").removeprefix("b/")
        if not clean or "/" not in clean and "." not in clean:
            continue
        if clean not in seen:
            seen.add(clean)
            normalized.append(clean)
    return normalized


def parse_predicted_files(text: str) -> tuple[list[str], bool]:
    obj = extract_json_object(text)
    if obj is not None:
        values = None
        for key in ("source_files", "files", "paths"):
            if key in obj:
                values = obj[key]
                break
        if isinstance(values, str):
            return normalize_paths([values]), True
        if isinstance(values, list):
            return normalize_paths([str(item) for item in values]), True
    return normalize_paths(PATH_PATTERN.findall(text)), False


def score_prediction(gold: list[str], pred: list[str]) -> dict[str, Any]:
    gold_set = set(gold)
    pred_set = set(pred)
    hits = gold_set & pred_set
    precision = len(hits) / len(pred_set) if pred_set else 0.0
    recall = len(hits) / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "exact_match": bool(gold_set) and pred_set == gold_set,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit@1": bool(gold_set & set(pred[:1])),
        "hit@3": bool(gold_set & set(pred[:3])),
        "hit@5": bool(gold_set & set(pred[:5])),
    }


class MockModel:
    def generate(self, prompt: str) -> str:
        paths = normalize_paths(PATH_PATTERN.findall(prompt))
        return json.dumps({"source_files": paths[:3]}, ensure_ascii=False)


class HFModel:
    def __init__(
        self,
        model_path: str,
        adapter_path: str | None,
        device: str,
        max_new_tokens: int,
        device_map: str | None,
        generation_max_time: float | None,
        max_input_tokens: int,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model_kwargs = {"torch_dtype": dtype, "trust_remote_code": True, "low_cpu_mem_usage": True}
        if device_map:
            model_kwargs["device_map"] = device_map
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        if not device_map:
            self.model.to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.generation_max_time = generation_max_time
        self.max_input_tokens = max_input_tokens

    def input_device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return self.device

    def generate(self, prompt: str) -> str:
        import torch

        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens).to(self.input_device())
        with torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                max_time=self.generation_max_time,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, encoded["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    metric_keys = ["precision", "recall", "f1"]
    bool_keys = ["exact_match", "hit@1", "hit@3", "hit@5", "parse_ok"]
    result: dict[str, Any] = {"count": len(rows)}
    for key in metric_keys:
        result[key] = sum(float(row["metrics"][key]) for row in rows) / len(rows)
    for key in bool_keys:
        getter = (lambda row, metric=key: row["metrics"][metric]) if key != "parse_ok" else (lambda row: row[key])
        result[key] = sum(1 for row in rows if getter(row)) / len(rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal agentless SWE-bench Lite file-localization evaluator.")
    parser.add_argument("--input", type=Path, help="Local SWE-bench Lite JSONL. If omitted, uses datasets.load_dataset.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", help="Optional PEFT adapter path for repair LoRA evaluation.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/agentless_swe_lite_fileloc"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=1, help="1-based index in the selected usable records to start from.")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--generation-max-time", type=float, help="Optional per-sample generation time cap in seconds.")
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--max-candidate-files", type=int, default=800)
    parser.add_argument("--max-issue-chars", type=int, default=6000)
    parser.add_argument("--max-repo-chars", type=int, default=12000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", help='Optional transformers device_map, e.g. "auto" for multi-GPU inference.')
    parser.add_argument("--mock", action="store_true", help="Use a path-extraction baseline instead of loading a model.")
    parser.add_argument("--prompt-style", choices=["default", "compact"], default="default")
    parser.add_argument("--dry-run", action="store_true", help="Print one prompt/gold pair and exit.")
    args = parser.parse_args()

    records = load_swe_records(args.input, args.split)
    records = records[: args.limit] if args.limit else records
    usable = [(record, gold_source_files(record)) for record in records]
    usable = [(record, gold) for record, gold in usable if gold]
    if not usable:
        raise SystemExit("No usable records with gold patch files.")

    if args.dry_run:
        record, gold = usable[0]
        prompt = make_compact_prompt(record, args.max_candidate_files, args.max_issue_chars) if args.prompt_style == "compact" else make_prompt(record)
        print(prompt)
        print("GOLD:", json.dumps(gold, ensure_ascii=False))
        return

    model = MockModel() if args.mock else HFModel(
        args.model,
        args.adapter,
        args.device,
        args.max_new_tokens,
        args.device_map,
        args.generation_max_time,
        args.max_input_tokens,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.output_dir / "predictions.jsonl"
    metrics_path = args.output_dir / "metrics.json"
    rows: list[dict[str, Any]] = read_jsonl(pred_path) if pred_path.exists() else []
    done = {str(row.get("instance_id")) for row in rows}
    for index, (record, gold) in enumerate(usable, 1):
        if index < args.start_index:
            continue
        instance_id = str(record.get("instance_id") or record.get("id"))
        if instance_id in done:
            continue
        prompt = (
            make_compact_prompt(record, args.max_candidate_files, args.max_issue_chars)
            if args.prompt_style == "compact"
            else make_prompt(record, args.max_candidate_files, args.max_issue_chars, args.max_repo_chars)
        )
        raw = model.generate(prompt)
        pred, parse_ok = parse_predicted_files(raw)
        metrics = score_prediction(gold, pred)
        row = {
            "index": index,
            "instance_id": instance_id,
            "repo": record.get("repo"),
            "gold_source_files": gold,
            "pred_source_files": pred,
            "parse_ok": parse_ok,
            "raw_output": raw,
            "metrics": metrics,
        }
        rows.append(row)
        append_jsonl(pred_path, row)
        done.add(instance_id)
        print(
            json.dumps(
                {
                    "index": index,
                    "instance_id": row["instance_id"],
                    "gold": gold,
                    "pred": pred,
                    "hit@5": metrics["hit@5"],
                    "recall": round(metrics["recall"], 3),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    rows = read_jsonl(pred_path)
    metrics = aggregate(rows)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"predictions": str(pred_path), "metrics": str(metrics_path), **metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
