#!/usr/bin/env python3
"""Offline GEPA prompt-optimization CLI for Mockery Tier 1 prompts (dev-only; never mutates prompts.py)."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.metrics import (  # noqa: E402
    TARGET_TO_PROMPT_NAME, build_user_prompt_for_example, load_jsonl_dataset, render_system_prompt_for_example,
    score_example, split_dataset, validate_candidate_prompt, validate_dataset,
)
from mockery.llm import CLI_BACKEND_MAP, InterviewCopilotLLM, LLMRuntimeConfig, _fast_extra_body, _is_reasoning_model  # noqa: E402
from mockery.models import LLM_PRESETS  # noqa: E402
from mockery.prompts import get_prompt_spec  # noqa: E402

DEFAULT_DATASETS: dict[str, Path] = {t: REPO_ROOT / "evals" / "datasets" / f"{t}.jsonl" for t in TARGET_TO_PROMPT_NAME}
TARGET_OBJECTIVES: dict[str, str] = {
    "triage_window": (
        "Optimize the system prompt for fast, high-precision interview turn triage. Maximize strict raw-JSON output, "
        "accurate single-mic speaker diarization and rapid-handoff splitting, verbatim word preservation (fixing only "
        "clear STT proper-noun typos), accurate card boundary detection without over-splitting follow-ups, and "
        "calibrated confidence. MUST keep the `{diarize_rules}` placeholder verbatim."
    ),
    "practice_interviewer": (
        "Optimize the system prompt for a live supportive AI mock interviewer. Maximize strict raw-JSON output, "
        "natural concise spoken replies (1-3 sentences) grounded in the candidate's answer and workspace context, "
        "accurate `should_advance` timing, accurate and strictly monotonic `carl_signals`, supportive encouraging "
        "coaching tone, zero thanks or praise for an answer that said nothing (re-ask it kindly instead), and zero "
        "code/algorithm spoilers. MUST keep `{interview_type_label}`, `{role_title}`, `{target_level}`, "
        "`{tone_instruction}`, `{signal_schema}`, `{signal_definitions}`, `{carry_forward_note}`, and "
        "`{nudge_examples}` verbatim: the last four carry the session's answer framework (CARL, STAR, or a "
        "general-question rubric)."
    ),
    "suggest_probes": (
        "Optimize the system prompt for Live Copilot real-time follow-up probes ('Dive Deeper'). Maximize strict "
        "raw-JSON output, 1 crisp `quick_read` sentence, exactly 3 distinct grounded probes (1-4 word `angle`, "
        "natural spoken `question` under 24 words ending in `?`, concise 3-16 word `why`), zero repetition of "
        "already-asked or prior-suggested questions, and zero pronoun-policing or forced arithmetic pedantry. "
        "MUST keep the `{probe_guidance}` placeholder verbatim."
    ),
    "practice_retry_eval": (
        "Optimize the system prompt for evaluating a candidate's 45-second Retry Weak Part drill. Maximize strict "
        "raw-JSON output, honest evidence-based `carl_after` grading with zero sycophantic inflation when a dimension "
        "is still missing or vague, concrete before-vs-after diff grounding in `what_improved` and "
        "`one_more_polish`, concise 1-2 sentence fields, and warm encouraging tone."
    ),
    "practice_hint": (
        "Optimize the system prompt for a warm, non-spoiler 1-2 sentence whisper hint during live practice. Maximize "
        "plain conversational text only (zero JSON, markdown headers, bullets, or code fences), strictly 1-2 crisp "
        "sentences (12-55 words), strong grounding in the candidate's current attempt/workspace, warm "
        "confidence-building tone, and ZERO leaks of the target algorithm, data structure, library, or code fix."
    ),
    "practice_debrief": (
        "Optimize the system prompt for the end-of-practice supportive CARL coaching debrief. Maximize strict "
        "raw-JSON output, verbatim `question_id` preservation for every answered question, honest evidence-based "
        "CARL grading (zero sycophantic inflation of missing Results or Learnings), zero invented strengths when an "
        "answer said nothing (`top_strengths: []`, empty `strength`), accurate selection of the weakest question for "
        "`retry_drill.question_id`, concrete transcript/workspace grounding, UI-scannable conciseness (2-3 sentence "
        "hero, 1-2 sentence strength/tip, 2-3 sentence CARL reframe), and warm tone."
    ),
}
TARGET_TEMPERATURES: dict[str, float] = {
    "triage_window": 0.0, "practice_interviewer": 0.4, "suggest_probes": 0.35,
    "practice_retry_eval": 0.35, "practice_hint": 0.4, "practice_debrief": 0.35,
}
_FIXED_MAX_TOKENS = {"practice_interviewer": 480, "suggest_probes": 420, "practice_retry_eval": 380, "practice_hint": 160, "practice_debrief": 1600}
SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9_\-]{8,}|(?:api[_-]?key|token|authorization)\s*[=:]\s*['\"]?[A-Za-z0-9._\-]{6,}['\"]?)", re.I,
)
CLI_BIN_TO_PROVIDER: dict[str, str] = {v: k for k, v in CLI_BACKEND_MAP.items()}


def compute_max_tokens(target: str, example: dict[str, Any]) -> int:
    if target == "triage_window":
        return max(450, 220 * max(1, len(example.get("incoming_utterances") or [])))
    if target in _FIXED_MAX_TOKENS:
        return _FIXED_MAX_TOKENS[target]
    raise ValueError(f"Unsupported eval target: {target!r}")


def _sanitize_error_message(exc: BaseException) -> str:
    return SECRET_TOKEN_RE.sub("[REDACTED]", re.sub(r"[\r\n]+", " ", f"{exc.__class__.__name__}: {exc}").strip())[:220]


def _is_loopback_url(url: str) -> bool:
    try:
        return (urlparse(url).hostname or "").lower() in ("localhost", "127.0.0.1", "::1")
    except ValueError:
        return False


def resolve_task_endpoint_and_key(cli_base_url: str | None, cli_api_key: str | None, env: dict[str, str] | None = None) -> tuple[str, str]:
    """Resolve task endpoint URL and API key without forwarding unrelated env keys on host override."""
    environ = env if env is not None else dict(os.environ)
    gepa_url, llm_url, default_omlx = (environ.get("GEPA_TASK_BASE_URL") or "").strip(), (environ.get("LLM_BASE_URL") or "").strip(), "http://localhost:8000/v1"
    omlx_key = (environ.get("OMLX_API_KEY") or "").strip()

    if cli_base_url and cli_base_url.strip():
        base_url, src = cli_base_url.strip(), "cli"
    elif gepa_url:
        base_url, src = gepa_url, "gepa_env"
    elif llm_url:
        base_url, src = llm_url, "llm_env"
    else:
        base_url, src = default_omlx, "default_omlx"

    if cli_api_key and cli_api_key.strip():
        return base_url, cli_api_key.strip()
    if src in ("gepa_env", "llm_env"):
        key = (environ.get("GEPA_TASK_API_KEY" if src == "gepa_env" else "LLM_API_KEY") or "").strip()
        return base_url, (key or (omlx_key if _is_loopback_url(base_url) else "")) or "local-no-key"
    if src == "default_omlx":
        return base_url, omlx_key or "local-no-key"

    norm = base_url.rstrip("/")
    for cand_url, env_var, need_lb in ((gepa_url, "GEPA_TASK_API_KEY", False), (llm_url, "LLM_API_KEY", False), (default_omlx, "OMLX_API_KEY", True)):
        if cand_url and norm == cand_url.rstrip("/") and (not need_lb or _is_loopback_url(base_url)):
            if (key := (environ.get(env_var) or "").strip()):
                return base_url, key
    return base_url, "local-no-key"


def parse_cli_transport(spec: str) -> tuple[str, str] | None:
    """Parse `cli://<bin>[/<model>]` into `(cli_bin, model_override)` or None."""
    raw = (spec or "").strip()
    if not raw.startswith("cli://"):
        return None
    if not (rest := raw[len("cli://") :].strip().strip("/")):
        raise ValueError(f"Empty CLI transport spec: {spec!r}")
    cli_bin, _, model_override = rest.partition("/")
    cli_bin, model_override = cli_bin.strip(), model_override.strip()
    if cli_bin not in CLI_BIN_TO_PROVIDER:
        raise ValueError(f"Unsupported CLI backend {cli_bin!r} in {spec!r}. Supported: {', '.join(sorted(CLI_BIN_TO_PROVIDER))}")
    return cli_bin, model_override


def _build_cli_llm(cli_bin: str, model: str) -> tuple[InterviewCopilotLLM, str]:
    provider = CLI_BIN_TO_PROVIDER[cli_bin]
    effective = (model or "").strip() or str(LLM_PRESETS.get(provider, {}).get("fast_model") or "")
    cfg = LLMRuntimeConfig(Path(tempfile.gettempdir()))
    cfg.provider, cfg.base_url, cfg.fast_model, cfg.calibration_model = provider, f"cli://{cli_bin}", effective, effective
    return InterviewCopilotLLM(cfg), effective


def _require_cli_transport(spec: str, role: str) -> tuple[str, str]:
    if (parsed := parse_cli_transport(spec)) is None:
        raise ValueError(f"Expected cli:// {role} spec, got {spec!r}")
    if shutil.which(parsed[0]) is None:
        raise RuntimeError(f"{role.capitalize()} CLI backend `{parsed[0]}` not found on PATH for {spec!r}.")
    return parsed


def preflight_gepa_dependencies(reflection_model: Any) -> None:
    """Verify optional GEPA + reflection dependencies before issuing any task LM requests."""
    missing: list[str] = []
    if importlib.util.find_spec("gepa") is None:
        missing.append("gepa")
    else:
        try:
            from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything  # noqa: F401
        except Exception as exc:
            raise RuntimeError(f"Installed `gepa` package is missing `gepa.optimize_anything` ({_sanitize_error_message(exc)}). Upgrade with: uv sync --extra gepa") from exc

    cli_parsed = parse_cli_transport(reflection_model) if isinstance(reflection_model, str) else None
    if cli_parsed is not None:
        if shutil.which(cli_parsed[0]) is None:
            raise RuntimeError(f"Reflection CLI backend `{cli_parsed[0]}` not found on PATH for {reflection_model!r}.")
    elif isinstance(reflection_model, str) and importlib.util.find_spec("litellm") is None:
        missing.append("litellm")
    if missing:
        raise RuntimeError(f"Missing optional GEPA reflection dependencies: {', '.join(missing)}. Install them in your dev environment with: uv sync --extra gepa")


def make_cli_task_runner(*, target: str, model: str, base_url: str, temperature: float, timeout: float = 60.0) -> Callable[[str, str, dict[str, Any]], str]:
    cli_bin, url_model = _require_cli_transport(base_url, "task")
    llm, resolved_model = _build_cli_llm(cli_bin, (model or "").strip() or url_model)
    expect_json = get_prompt_spec(TARGET_TO_PROMPT_NAME[target]).output_format == "json"
    return lambda sys_p, usr_p, ex: asyncio.run(llm._complete_text(
        model=resolved_model, system=sys_p, user=usr_p, temperature=temperature,
        max_tokens=compute_max_tokens(target, ex), timeout=timeout, expect_json=expect_json,
    ))


def make_cli_reflection_lm(reflection_spec: str, *, timeout: float = 120.0) -> Callable[[str | list[dict[str, Any]]], str]:
    cli_bin, model_override = _require_cli_transport(reflection_spec, "reflection")
    llm, resolved_model = _build_cli_llm(cli_bin, model_override or str(LLM_PRESETS.get(CLI_BIN_TO_PROVIDER[cli_bin], {}).get("calibration_model") or ""))
    default_sys = (
        "You are an expert prompt engineer optimizing a system prompt for a production interview copilot. "
        "Analyze all evaluation traces carefully, avoid overfitting to individual examples, preserve every "
        "required runtime `{placeholder}` verbatim, and return the proposed prompt inside a fenced ``` block."
    )

    def _reflect(prompt: str | list[dict[str, Any]]) -> str:
        if isinstance(prompt, list):
            sys_parts = [str(m.get("content") or "") for m in prompt if isinstance(m, dict) and str(m.get("role") or "").lower() == "system"]
            user_parts = [str(m.get("content") or "") if isinstance(m, dict) else str(m) for m in prompt if not (isinstance(m, dict) and str(m.get("role") or "").lower() == "system")]
            sys_t, usr_t = "\n\n".join(p for p in sys_parts if p.strip()) or default_sys, "\n\n".join(p for p in user_parts if p.strip())
        else:
            sys_t, usr_t = default_sys, str(prompt)
        return asyncio.run(llm._complete_text(model=resolved_model, system=sys_t, user=usr_t, temperature=0.4, max_tokens=2400, timeout=timeout, expect_json=False))
    return _reflect


def make_openai_compatible_task_runner(*, target: str, model: str, base_url: str, api_key: str, temperature: float, timeout: float = 45.0) -> Callable[[str, str, dict[str, Any]], str]:
    from openai import OpenAI

    client, is_reasoning, extra = OpenAI(api_key=api_key or "local-no-key", base_url=base_url, timeout=timeout), _is_reasoning_model(model), _fast_extra_body(model)

    def _run(system_prompt: str, user_prompt: str, example: dict[str, Any]) -> str:
        kwargs: dict[str, Any] = {
            "model": model, "max_tokens": compute_max_tokens(target, example),
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            **({} if is_reasoning else {"temperature": temperature}), **({"extra_body": extra} if extra else {}),
        }
        return (client.chat.completions.create(**kwargs).choices[0].message.content or "").strip()
    return _run


def make_dry_run_runner(mock_responses: dict[str, str] | None = None) -> Callable[[str, str, dict[str, Any]], str]:
    overrides = mock_responses or {}
    return lambda _sys, _usr, ex: overrides.get(str(ex.get("id") or ""), str(ex.get("reference_response") or "{}"))


def evaluate_candidate_on_examples(
    *, target: str, candidate_text: str, examples: list[dict[str, Any]], runner: Callable[[str, str, dict[str, Any]], str]
) -> dict[str, Any]:
    ok, errors = validate_candidate_prompt(target, candidate_text)
    if not ok:
        return {
            "mean_score": 0.0, "usable_count": 0, "invocation_error_count": 0, "backend_failed": False, "valid_prompt": False, "prompt_errors": errors,
            "results": [{"example_id": ex.get("id"), "score": 0.0, "invocation_error": False,
                         "side_info": {"example_id": ex.get("id"), "subscores": {}, "failures": list(errors), "suggestions": ["Restore all required prompt placeholders verbatim."]}} for ex in examples],
        }
    results, usable_scores, err_count = [], [], 0
    for ex in examples:
        try:
            raw = runner(render_system_prompt_for_example(target, ex, override_text=candidate_text), build_user_prompt_for_example(target, ex), ex)
        except Exception as exc:
            err_count += 1
            safe = _sanitize_error_message(exc)
            results.append({"example_id": ex.get("id"), "score": None, "invocation_error": True, "error": safe,
                            "side_info": {"example_id": ex.get("id"), "subscores": {}, "failures": [f"Task backend invocation failed ({safe})"],
                                          "suggestions": ["Check task model endpoint connectivity, auth, and model ID."]}})
        else:
            score, side_info = score_example(target, raw, ex)
            usable_scores.append(score)
            results.append({"example_id": ex.get("id"), "score": score, "invocation_error": False, "side_info": side_info})
    usable = len(usable_scores)
    return {
        "mean_score": round(sum(usable_scores) / usable, 4) if usable else 0.0, "usable_count": usable,
        "invocation_error_count": err_count, "backend_failed": bool(examples) and usable == 0 and err_count == len(examples),
        "valid_prompt": True, "prompt_errors": [], "results": results,
    }


def _extract_candidate_text(candidate: Any) -> str:
    if isinstance(candidate, str):
        return candidate
    if isinstance(candidate, dict):
        if "system_prompt" in candidate:
            return str(candidate["system_prompt"])
        if len(candidate) == 1:
            return str(next(iter(candidate.values())))
    return str(candidate)


def _extract_best_val_score(result: Any) -> float | None:
    scores, best_idx = getattr(result, "val_aggregate_scores", None), getattr(result, "best_idx", None)
    if isinstance(scores, (list, tuple)) and isinstance(best_idx, int) and 0 <= best_idx < len(scores):
        if isinstance((val := scores[best_idx]), (int, float)) and not isinstance(val, bool):
            return float(val)
    best = getattr(result, "best_score", None)
    return float(best) if isinstance(best, (int, float)) and not isinstance(best, bool) else None


def _ensure_trailing_newline(text: str) -> str:
    return text if (not text or text.endswith("\n")) else (text + "\n")


def build_prompt_diff(prompt_name: str, baseline_text: str, candidate_text: str) -> str:
    if baseline_text == candidate_text:
        return ""
    return "".join(difflib.unified_diff(
        _ensure_trailing_newline(baseline_text).splitlines(keepends=True),
        _ensure_trailing_newline(candidate_text).splitlines(keepends=True),
        fromfile=f"src/mockery/prompts.py::{prompt_name} (baseline)", tofile=f"src/mockery/prompts.py::{prompt_name} (gepa_candidate)",
    ))


def write_run_artifacts(*, output_dir: Path, prompt_name: str, baseline_text: str, candidate_text: str, report: dict[str, Any]) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "baseline_prompt": (output_dir / "baseline_prompt.txt", baseline_text),
        "candidate_prompt": (output_dir / "candidate_prompt.txt", candidate_text),
        "prompt_diff": (output_dir / "prompt.diff", build_prompt_diff(prompt_name, baseline_text, candidate_text)),
        "report": (output_dir / "report.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n"),
    }
    for path, content in files.values():
        path.write_text(content, encoding="utf-8")
    return {k: p for k, (p, _) in files.items()}


def run_gepa_optimization(
    *, target: str, seed_prompt: str, trainset: list[dict[str, Any]], valset: list[dict[str, Any]],
    runner: Callable[[str, str, dict[str, Any]], str], reflection_model: Any, max_metric_calls: int,
) -> tuple[str, dict[str, Any]]:
    """Run live GEPA optimization via `gepa.optimize_anything` (lazy-imported)."""
    preflight_gepa_dependencies(reflection_model)
    from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

    consecutive_errs = 0

    def evaluator(candidate: Any, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        nonlocal consecutive_errs
        cand_text = _extract_candidate_text(candidate)
        ok, errors = validate_candidate_prompt(target, cand_text)
        if not ok:
            return 0.0, {"example_id": example.get("id"), "failures": errors,
                         "suggestions": ["Preserve all required runtime `{placeholders}` verbatim without extra braces or unknown keys."]}
        try:
            raw = runner(render_system_prompt_for_example(target, example, override_text=cand_text), build_user_prompt_for_example(target, example), example)
        except Exception as exc:
            consecutive_errs += 1
            safe = _sanitize_error_message(exc)
            if consecutive_errs >= 3:
                raise RuntimeError(f"Aborting GEPA run after {consecutive_errs} consecutive task backend errors: {safe}") from exc
            return 0.0, {"example_id": example.get("id"), "invocation_error": True, "failures": [f"Transient task backend error ({safe})"],
                         "suggestions": ["Transient infrastructure error; do not change prompt structure for this failure."]}
        consecutive_errs = 0
        return score_example(target, raw, example)

    spec = get_prompt_spec(TARGET_TO_PROMPT_NAME[target])
    background = (
        f"Prompt name: {spec.name}\nDescription: {spec.description}\n"
        f"Required placeholders (must stay verbatim): {', '.join(f'{{{k}}}' for k in spec.input_keys)}\n"
        f"Expected output format: {spec.output_format}\nTarget runtime executes on fast local Apple Silicon (oMLX) or low-latency cloud models."
    )
    refl = make_cli_reflection_lm(reflection_model) if isinstance(reflection_model, str) and reflection_model.strip().startswith("cli://") else reflection_model
    result = optimize_anything(
        seed_candidate={"system_prompt": seed_prompt}, evaluator=evaluator, dataset=trainset, valset=valset,
        objective=TARGET_OBJECTIVES[target], background=background,
        config=GEPAConfig(engine=EngineConfig(max_metric_calls=max_metric_calls), reflection=ReflectionConfig(reflection_lm=refl)),
    )
    best_raw = getattr(result, "best_candidate", None)
    return (_extract_candidate_text(best_raw) if best_raw is not None else seed_prompt), {
        "best_val_score": _extract_best_val_score(result), "total_metric_calls": getattr(result, "total_metric_calls", None),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline GEPA prompt evaluation and optimization harness for Mockery.")
    p.add_argument("--target", required=True, choices=sorted(TARGET_TO_PROMPT_NAME), help="Tier 1 prompt target to evaluate or optimize.")
    p.add_argument("--dry-run", action="store_true", help="Offline deterministic check using dataset reference/mock outputs (zero network calls, no gepa required).")
    p.add_argument("--eval-only", action="store_true", help="Evaluate baseline prompt against --task-model without running GEPA optimization.")
    p.add_argument("--mock-responses", type=Path, default=None, help="Optional JSON file mapping example_id -> raw model response for --dry-run.")
    p.add_argument("--dataset", type=Path, default=None, help="Optional path to JSONL dataset (defaults to evals/datasets/<target>.jsonl).")
    p.add_argument("--task-model", default=os.getenv("GEPA_TASK_MODEL") or os.getenv("LLM_FAST_MODEL") or "mlx-community/Qwen2.5-7B-Instruct-4bit")
    p.add_argument("--task-base-url", default=None, help="OpenAI-compatible base URL for task model.")
    p.add_argument("--task-api-key", default=None, help="API key for the task model endpoint.")
    p.add_argument("--reflection-model", default=os.getenv("GEPA_REFLECTION_MODEL") or "openai/gpt-5.1", help="Frontier reflection LLM identifier.")
    p.add_argument("--max-metric-calls", type=int, default=40, help="GEPA evaluation budget (EngineConfig.max_metric_calls).")
    p.add_argument("--output-dir", type=Path, default=None, help="Directory to write baseline_prompt.txt, candidate_prompt.txt, prompt.diff, and report.json.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args, t0 = parse_args(argv), time.perf_counter()
    target, prompt_name = args.target, TARGET_TO_PROMPT_NAME[args.target]
    baseline_text = get_prompt_spec(prompt_name).default_text

    dataset_path = args.dataset or DEFAULT_DATASETS[target]
    rows = load_jsonl_dataset(dataset_path)
    validate_dataset(target, rows)
    trainset, valset = split_dataset(rows)
    output_dir = args.output_dir or (REPO_ROOT / "evals" / "runs" / f"{target}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")

    resolved_base_url: str | None = None
    if args.dry_run:
        mock_map: dict[str, str] | None = None
        if args.mock_responses is not None:
            raw_mock = json.loads(args.mock_responses.read_text(encoding="utf-8"))
            if not isinstance(raw_mock, dict):
                raise ValueError("--mock-responses must be a JSON object mapping example_id -> response string.")
            mock_map = {str(k): str(v) for k, v in raw_mock.items()}
        runner, mode = make_dry_run_runner(mock_map), "dry_run"
    else:
        mode = "eval_only" if args.eval_only else "gepa_optimize"
        if mode == "gepa_optimize":
            preflight_gepa_dependencies(args.reflection_model)
        resolved_base_url, resolved_api_key = resolve_task_endpoint_and_key(args.task_base_url, args.task_api_key)
        if resolved_base_url.strip().startswith("cli://"):
            runner = make_cli_task_runner(target=target, model=args.task_model, base_url=resolved_base_url, temperature=TARGET_TEMPERATURES[target])
        else:
            runner = make_openai_compatible_task_runner(target=target, model=args.task_model, base_url=resolved_base_url, api_key=resolved_api_key, temperature=TARGET_TEMPERATURES[target])

    base_train = evaluate_candidate_on_examples(target=target, candidate_text=baseline_text, examples=trainset, runner=runner)
    base_val = evaluate_candidate_on_examples(target=target, candidate_text=baseline_text, examples=valset, runner=runner)

    def _report(status: str, cand: dict[str, Any] | None, gepa_meta: dict[str, Any], elapsed_s: float) -> dict[str, Any]:
        return {
            "status": status, "target": target, "prompt_name": prompt_name, "mode": mode, "dataset": str(dataset_path),
            "counts": {"total": len(rows), "train": len(trainset), "val": len(valset)},
            "config": {"task_model": "dry-run-reference" if args.dry_run else args.task_model, "task_base_url": resolved_base_url,
                       "reflection_model": args.reflection_model if mode == "gepa_optimize" else None,
                       "max_metric_calls": args.max_metric_calls if mode == "gepa_optimize" else None},
            "baseline": {"train_mean_score": base_train["mean_score"], "val_mean_score": base_val["mean_score"], "train": base_train, "val": base_val},
            "candidate": cand, "gepa": gepa_meta, "elapsed_seconds": elapsed_s,
        }

    if base_train["backend_failed"] or base_val["backend_failed"]:
        elapsed_s = round(time.perf_counter() - t0, 3)
        artifacts = write_run_artifacts(output_dir=output_dir, prompt_name=prompt_name, baseline_text=baseline_text, candidate_text=baseline_text, report=_report("backend_error", None, {}, elapsed_s))
        print(json.dumps({"status": "backend_error", "mode": mode, "target": target, "error": "Task backend produced zero usable evaluations on baseline split.",
                          "output_dir": str(output_dir), "artifacts": {k: str(v) for k, v in artifacts.items()}, "elapsed_seconds": elapsed_s}, indent=2), file=sys.stderr)
        return 1

    cand_text, cand_train, cand_val, gepa_meta, rejected, val_errors = baseline_text, base_train, base_val, {}, False, []
    if mode == "gepa_optimize":
        proposed, gepa_meta = run_gepa_optimization(target=target, seed_prompt=baseline_text, trainset=trainset, valset=valset, runner=runner, reflection_model=args.reflection_model, max_metric_calls=args.max_metric_calls)
        cand_ok, cand_errors = validate_candidate_prompt(target, proposed)
        if not cand_ok:
            rejected, val_errors = True, cand_errors
        else:
            cand_text = proposed
            cand_train = evaluate_candidate_on_examples(target=target, candidate_text=cand_text, examples=trainset, runner=runner)
            cand_val = evaluate_candidate_on_examples(target=target, candidate_text=cand_text, examples=valset, runner=runner)

    elapsed_s = round(time.perf_counter() - t0, 3)
    cand_block = {"train_mean_score": cand_train["mean_score"], "val_mean_score": cand_val["mean_score"], "changed": cand_text != baseline_text,
                  "rejected_invalid_candidate": rejected, "validation_errors": val_errors, "train": cand_train, "val": cand_val}
    artifacts = write_run_artifacts(output_dir=output_dir, prompt_name=prompt_name, baseline_text=baseline_text, candidate_text=cand_text, report=_report("ok", cand_block, gepa_meta, elapsed_s))
    print(json.dumps({
        "status": "ok", "mode": mode, "target": target, "baseline_train_score": base_train["mean_score"], "baseline_val_score": base_val["mean_score"],
        "candidate_train_score": cand_train["mean_score"], "candidate_val_score": cand_val["mean_score"], "rejected_invalid_candidate": rejected,
        "output_dir": str(output_dir), "artifacts": {k: str(v) for k, v in artifacts.items()}, "elapsed_seconds": elapsed_s,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
