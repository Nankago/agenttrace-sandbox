from __future__ import annotations

import argparse
import ast
import base64
import json
import pickle
import re
import subprocess
import textwrap
import time
import zlib
from pathlib import Path
from typing import Any

import torch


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


def parse_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if not isinstance(value, str):
        return value
    if not value.strip():
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        pass
    try:
        decoded = pickle.loads(zlib.decompress(base64.b64decode(value)))
        if isinstance(decoded, str):
            return json.loads(decoded)
        return decoded
    except Exception:  # noqa: BLE001
        return default


def load_lcb(files: list[Path], version_limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in files:
        rows.extend(read_jsonl(path))
    return rows[:version_limit] if version_limit else rows


def load_model(model_path: str, adapter_path: str | None, device: torch.device, device_map: str | None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if device_map:
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    if not device_map:
        model.to(device)
    model.eval()
    return model, tokenizer


def model_input_device(model, fallback: torch.device) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def chat_prompt(tokenizer, row: dict[str, Any]) -> str:
    starter = str(row.get("starter_code") or "").strip()
    content = (
        "Solve this programming problem. Return only complete executable Python code, with no explanation.\n\n"
        f"Title: {row.get('question_title', '')}\n\n"
        f"{row.get('question_content', '')}\n"
    )
    if starter:
        content += f"\nStarter code:\n```python\n{starter}\n```\n"
    messages = [
        {"role": "system", "content": "You are an expert competitive programmer. Output code only."},
        {"role": "user", "content": content},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def raw_prompt(row: dict[str, Any]) -> str:
    starter = str(row.get("starter_code") or "").strip()
    prompt = (
        "Solve this programming problem in Python. Return only complete executable Python code.\n\n"
        f"Title: {row.get('question_title', '')}\n\n"
        f"{row.get('question_content', '')}\n"
    )
    if starter:
        prompt += f"\nStarter code:\n{starter}\n"
    prompt += "\nPython code:\n"
    return prompt


def generate_completion(model, tokenizer, prompt: str, device: torch.device, max_new_tokens: int) -> str:
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192, add_special_tokens=False)
    encoded = encoded.to(model_input_device(model, device))
    prompt_length = encoded["input_ids"].shape[1]
    with torch.no_grad():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True)


def extract_code(text: str) -> str:
    if "```" in text:
        parts = text.split("```")
        for part in parts[1:]:
            stripped = part.lstrip()
            if stripped.startswith("python"):
                return textwrap.dedent(stripped[len("python") :]).strip()
        return textwrap.dedent(parts[1]).strip()
    code = text.replace("\r\n", "\n")
    match = re.search(r"(?m)^\s*(from\s+\S+\s+import|import\s+\S+|def\s+\w+|class\s+\w+)", code)
    if match:
        code = code[match.start() :]
    for marker in ("\n# Explanation", "\nExplanation:", "\nThe solution"):
        index = code.find(marker)
        if index > 0:
            code = code[:index]
    return textwrap.dedent(code).strip()


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value)[:120] or "lcb_task"


def normalize_output(value: str) -> str:
    return "\n".join(line.rstrip() for line in value.strip().splitlines()).strip()


def run_stdin_case(code: str, case: dict[str, Any], timeout: int, tmp_dir: Path, name: str) -> tuple[bool, str]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / f"{safe_name(name)}.py"
    path.write_text(code, encoding="utf-8")
    try:
        completed = subprocess.run(
            ["python3", str(path)],
            input=str(case.get("input", "")),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    stdout = normalize_output(completed.stdout)
    expected = normalize_output(str(case.get("output", "")))
    if completed.returncode != 0:
        return False, completed.stderr[-2000:]
    return stdout == expected, f"expected={expected[:500]!r} got={stdout[:500]!r}"


def parse_literal(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(stripped)
        except Exception:  # noqa: BLE001
            pass
    return stripped


def parse_args_from_case(case_input: Any) -> list[Any]:
    parsed = parse_literal(case_input)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, tuple):
        return list(parsed)
    if isinstance(case_input, str):
        lines = [line for line in case_input.strip().splitlines() if line.strip()]
        parsed_lines = [parse_literal(line) for line in lines]
        if len(parsed_lines) > 1:
            return parsed_lines
        if len(parsed_lines) == 1:
            one = parsed_lines[0]
            return one if isinstance(one, list) else [one]
    return [parsed]


def values_equal(actual: Any, expected: Any) -> bool:
    if actual == expected:
        return True
    return str(actual).strip() == str(expected).strip()


def run_function_cases(code: str, func_name: str, cases: list[dict[str, Any]], timeout: int, tmp_dir: Path, name: str) -> tuple[bool, str]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    module_path = tmp_dir / f"{safe_name(name)}_solution.py"
    runner_path = tmp_dir / f"{safe_name(name)}_runner.py"
    module_path.write_text(code, encoding="utf-8")
    normalized_cases = [{"args": parse_args_from_case(case.get("input", "")), "expected": parse_literal(case.get("output", ""))} for case in cases]
    runner = f"""
import importlib.util
import json
import pathlib
import sys

module_path = pathlib.Path({str(module_path)!r})
spec = importlib.util.spec_from_file_location("lcb_solution", module_path)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)
cases = json.loads({json.dumps(json.dumps(normalized_cases, ensure_ascii=False))!r})
func_name = {func_name!r}
target = None
if hasattr(module, func_name):
    target = getattr(module, func_name)
elif hasattr(module, "Solution"):
    target = getattr(module.Solution(), func_name)
if target is None:
    raise AttributeError(func_name)
for idx, case in enumerate(cases):
    args = case["args"]
    expected = case["expected"]
    actual = target(*args)
    if actual != expected and str(actual).strip() != str(expected).strip():
        raise AssertionError(f"case {{idx}} expected={{expected!r}} got={{actual!r}}")
"""
    runner_path.write_text(textwrap.dedent(runner), encoding="utf-8")
    try:
        completed = subprocess.run(["python3", str(runner_path)], text=True, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return completed.returncode == 0, (completed.stdout + completed.stderr)[-2000:]


def evaluate_code(code: str, row: dict[str, Any], timeout: int, tmp_dir: Path) -> tuple[bool, str, int]:
    public_cases = parse_json_field(row.get("public_test_cases"), [])
    private_cases = parse_json_field(row.get("private_test_cases"), [])
    cases = [case for case in public_cases + private_cases if isinstance(case, dict)]
    metadata = parse_json_field(row.get("metadata"), {})
    func_name = metadata.get("func_name") if isinstance(metadata, dict) else None
    if not cases:
        return False, "no test cases", 0
    task_name = str(row.get("question_id") or row.get("question_title") or "lcb")
    if func_name:
        ok, detail = run_function_cases(code, str(func_name), cases, timeout, tmp_dir, task_name)
        return ok, detail, len(cases)
    for index, case in enumerate(cases):
        ok, detail = run_stdin_case(code, case, timeout, tmp_dir, f"{task_name}_{index}")
        if not ok:
            return False, f"case {index}: {detail}", len(cases)
    return True, "passed", len(cases)


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row.get("question_id", "")) for row in read_jsonl(path)}


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def eval_one_model(name: str, model_path: str, adapter_path: str | None, rows: list[dict[str, Any]], args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    started = time.time()
    model, tokenizer = load_model(model_path, adapter_path, device, args.device_map)
    model_dir = args.output / name
    output = model_dir / "lcb_results.jsonl"
    tmp_dir = model_dir / "tmp_lcb"
    done = completed_ids(output)
    selected = rows[: args.limit] if args.limit else rows
    for index, row in enumerate(selected, 1):
        question_id = str(row.get("question_id") or f"row_{index}")
        if question_id in done:
            continue
        prompt = chat_prompt(tokenizer, row) if args.prompt_style == "chat" else raw_prompt(row)
        completion = generate_completion(model, tokenizer, prompt, device, args.max_new_tokens)
        code = extract_code(completion)
        ok, detail, num_tests = evaluate_code(code, row, args.timeout, tmp_dir)
        append_jsonl(
            output,
            {
                "question_id": question_id,
                "question_title": row.get("question_title"),
                "platform": row.get("platform"),
                "difficulty": row.get("difficulty"),
                "ok": ok,
                "num_tests": num_tests,
                "detail": detail,
                "completion": completion[:4000],
                "code": code[:4000],
            },
        )
        print(json.dumps({"bench": "lcb", "model": name, "index": index, "question_id": question_id, "ok": ok}, ensure_ascii=False), flush=True)
    records = read_jsonl(output)
    total = len(records)
    passed = sum(1 for row in records if row.get("ok"))
    summary = {"model": name, "total": total, "passed": passed, "pass_at_1": passed / total if total else 0.0, "elapsed_sec": round(time.time() - started, 2)}
    (model_dir / "lcb_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LiveCodeBench code generation lite evaluator for Qwen base/LoRA ablations.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--files", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=int, default=12)
    parser.add_argument("--prompt-style", choices=["raw", "chat"], default="chat")
    parser.add_argument("--only-model", choices=["base", "repair_lora"])
    parser.add_argument("--device-map", help='Optional transformers device_map, e.g. "auto" for multi-GPU inference.')
    args = parser.parse_args()

    rows = load_lcb(args.files, None)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.only_model == "base":
        summaries = [eval_one_model("base", args.model, None, rows, args, device)]
    elif args.only_model == "repair_lora":
        summaries = [eval_one_model("repair_lora", args.model, args.adapter, rows, args, device)]
    else:
        summaries = [
            eval_one_model("base", args.model, None, rows, args, device),
            eval_one_model("repair_lora", args.model, args.adapter, rows, args, device),
        ]
    (args.output / "lcb_ab_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
