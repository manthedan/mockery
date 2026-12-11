from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from evals.metrics import TARGET_TO_PROMPT_NAME, build_user_prompt_for_example, load_jsonl_dataset, render_system_prompt_for_example, score_practice_debrief, score_practice_interviewer_reply, score_triage_window, split_dataset, validate_candidate_prompt, validate_dataset
from evals.optimize_gepa import TARGET_TEMPERATURES, _sanitize_error_message, build_prompt_diff, compute_max_tokens, evaluate_candidate_on_examples, main as gepa_cli_main, make_cli_reflection_lm, make_cli_task_runner, parse_cli_transport, preflight_gepa_dependencies, resolve_task_endpoint_and_key
from mockery.llm import InterviewCopilotLLM, LLMRuntimeConfig
from mockery.models import InterviewSession, QAGroup, SessionConfig, Utterance
from mockery.prompts import PROMPT_REGISTRY, calibration_rubric_for, find_missing_placeholders, get_prompt_spec, list_prompts, practice_reply_rubric_args, practice_tone_instruction, probe_guidance_for, render_prompt, render_prompt_template, triage_diarize_rules, validate_prompt_template
from mockery.rubrics import SYSTEM_DESIGN

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR, DATASETS_DIR = REPO_ROOT / "src" / "mockery", REPO_ROOT / "evals" / "datasets"


def _make_llm(tmp_path: Path) -> InterviewCopilotLLM:
    cfg = LLMRuntimeConfig(tmp_path)
    cfg.provider, cfg.api_key, cfg.fast_model, cfg.calibration_model = "openai", "test-key", "gpt-4o-mini", "gpt-4o"
    return InterviewCopilotLLM(cfg)


def _install_fake_gepa(monkeypatch: pytest.MonkeyPatch, optimize_fn: Any = None, *, has_litellm: bool = True) -> types.ModuleType:
    class _Cfg:
        def __init__(self, **kw: Any) -> None:
            self.kwargs = kw

    fake_oa = types.ModuleType("gepa.optimize_anything")
    fake_oa.EngineConfig = fake_oa.ReflectionConfig = fake_oa.GEPAConfig = _Cfg  # type: ignore[attr-defined]
    fake_oa.optimize_anything = optimize_fn or (lambda **_kw: None)  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("gepa")
    fake_pkg.optimize_anything = fake_oa  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gepa", fake_pkg)
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", fake_oa)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: (object() if name == "gepa" else (object() if has_litellm else None) if name == "litellm" else real_find_spec(name, *a, **kw)))
    return fake_oa


def _walk_decoded_strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        out, s = [obj], obj.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                out.extend(_walk_decoded_strings(json.loads(s)))
            except json.JSONDecodeError:
                pass
        return out
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _walk_decoded_strings(v)]
    if isinstance(obj, list):
        return [s for item in obj for s in _walk_decoded_strings(item)]
    return []


def test_prompt_registry_completeness_and_strict_placeholder_validation() -> None:
    expected = {
        "triage_window", "practice_interviewer_reply", "suggest_probes", "classify_topic_shift",
        "check_speaker_role_orientation", "regroup_cards_full_context", "practice_plan_framing",
        "practice_plan_tailored", "practice_hint", "practice_debrief", "practice_retry_eval", "calibration_report",
    }
    assert set(PROMPT_REGISTRY.keys()) == expected
    assert {s.name for s in list_prompts(tier=1)} == {"triage_window", "practice_interviewer_reply"}
    for name, spec in PROMPT_REGISTRY.items():
        assert spec.name == name and spec.description.strip() and spec.default_text.strip() and spec.output_format in ("json", "markdown", "text")
        assert find_missing_placeholders(name, spec.default_text) == [] and validate_prompt_template(name, spec.default_text) == []

    assert render_prompt_template('{"json": "ok"} A={a} B={b}', ("a", "b"), a="{b}", b="VALUE_B") == '{"json": "ok"} A={b} B=VALUE_B'
    for call in (lambda: render_prompt("triage_window"), lambda: render_prompt("triage_window", diarize_rules="ok", extra_key="nope"), lambda: get_prompt_spec("nonexistent_prompt")):
        with pytest.raises(KeyError):
            call()
    assert find_missing_placeholders("triage_window", "No placeholder here") == ["diarize_rules"]
    double_errs = validate_prompt_template("triage_window", "Use {{diarize_rules}} here.")
    assert any("double-braced" in e.lower() for e in double_errs) and any("missing required" in e.lower() for e in double_errs)
    assert any("{unexpected_var}" in e for e in validate_prompt_template("triage_window", "Rules: {diarize_rules} Extra: {unexpected_var}"))


def test_src_mockery_never_imports_gepa_litellm_or_evals() -> None:
    py_files = sorted(SRC_DIR.rglob("*.py"))
    assert py_files
    for path in py_files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("gepa", "litellm", "evals"), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in ("gepa", "litellm", "evals"), f"{path} imports from {node.module}"


def test_llm_runtime_prompt_parity_all_12_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm, captured = _make_llm(tmp_path), []
    async def fake_complete_text(**kw: Any) -> str:
        captured.append((kw["system"], kw["user"]))
        return "{}"
    monkeypatch.setattr(llm, "_complete_text", fake_complete_text)

    session = InterviewSession(config=SessionConfig(role_title="Senior Engineer", interview_type="system_design"))
    utts = [Utterance(id=f"utt_{i}", speaker=("interviewer" if i % 2 == 0 else "candidate"), text=f"Turn {i} text.", start_ms=i * 2000, end_ms=(i + 1) * 2000, final=True) for i in range(6)]
    session.utterances.extend(utts)
    qa = QAGroup(id="qa_1", index=1, title="Caching Design", utterance_ids=[u.id for u in utts], interview_type="system_design")
    session.qa_groups.append(qa)

    async def _exercise_all_12() -> None:
        await llm.triage_window(session, [utts[1]], diarize=True)
        await llm.triage_window(session, [utts[1]], diarize=False)
        await llm.suggest_probes(session, qa)
        await llm.classify_topic_shift(session, qa, "Let's switch to a new topic.")
        await llm.check_speaker_role_orientation(session)
        await llm.regroup_cards_full_context(session)
        await llm.generate_calibration_report(session)
        await llm.generate_practice_plan(role_title="Senior Engineer", company="Acme", interview_type="system_design", target_level="Senior (L5)", question_source="mixed", question_count=1, bank_candidates=[{"id": "sd_1", "title": "URL Shortener", "prompt": "Design a URL shortener."}], jd_text="Build low-latency distributed systems.")
        await llm.generate_practice_plan(role_title="Senior Engineer", company="Acme", interview_type="behavioral", target_level="Senior (L5)", question_source="resume_jd_tailored", question_count=2, bank_candidates=[], redacted_resume="Led migration of billing pipeline.", jd_text="Own high-reliability backend services.")
        await llm.generate_practice_interviewer_reply(role_title="Senior Engineer", company="Acme", interview_type="system_design", target_level="Senior (L5)", coach_style="supportive", current_question={"prompt": "Design a cache", "follow_ups": []}, next_question=None, recent_turns=[], candidate_answer="Client hits cache then DB.", follow_up_count=0, existing_carl={"context": "missing", "action": "missing", "result": "missing", "learning": "missing"})
        await llm.generate_practice_hint(interview_type="coding", target_level="Senior (L5)", current_question={"prompt": "Two sum"}, recent_turns=[])
        await llm.generate_practice_debrief(role_title="Senior Engineer", company="Acme", interview_type="behavioral", target_level="Senior (L5)", questions=[{"id": "q1", "title": "Ownership", "prompt": "Tell me about a time..."}], turns=[{"role": "candidate", "question_id": "q1", "text": "I owned the rollout."}])
        await llm.evaluate_practice_retry(role_title="Senior Engineer", target_level="Senior (L5)", drill_focus="Result", drill_prompt="Quantify the result in 45s", original_answer="I shipped it.", retry_answer="Latency dropped by 40%.")

    asyncio.run(_exercise_all_12())
    assert len(captured) == 13
    checks = [
        (0, "Interview Turn Triage planner"), (0, "SPEAKER DIARIZATION & RAPID HANDOFF SPLITTING (CRITICAL)"),
        (1, "SPEAKER LABELS ARE HARDWARE-SEPARATED"), (2, "real-time mock interview co-pilot"), (2, "This is a SYSTEM DESIGN interview."),
        (6, "INTERVIEW-TYPE EVALUATION RUBRIC (system_design):"), (6, "### 1. Calibration Check: Your Blind Call vs. Transcript Evidence"),
        (7, '"tailored_prompt"'), (8, "[PERSON_NAME_1]"),
        (9, "You are proctoring a live system design mock interview for Senior Engineer (Senior (L5))."),
        (10, "whispering a quick hint"), (11, "teaching the CARL framework"), (12, "evaluating a candidate's 45-second retry drill"),
    ]
    for idx, needle in checks:
        assert needle in captured[idx][0]
    assert captured[3][0] == "Classify whether an interview turn pivots to a new unrelated question. Return ONLY valid JSON."
    assert captured[4][0] == "Determine whether INTERVIEWER and CANDIDATE voice labels are globally inverted. Return ONLY valid JSON."
    assert captured[5][0] == "Segment an interview transcript into clean Q&A or phase card boundaries. Return ONLY valid JSON."
    assert captured[0][0] == render_prompt("triage_window", diarize_rules=triage_diarize_rules(True))
    assert captured[1][0] == render_prompt("triage_window", diarize_rules=triage_diarize_rules(False))
    assert captured[2][0] == render_prompt("suggest_probes", probe_guidance=probe_guidance_for("system_design"))
    assert captured[6][0] == render_prompt("calibration_report", interview_type="system_design", rubric_block=calibration_rubric_for("system_design"))
    assert captured[9][0] == render_prompt("practice_interviewer_reply", interview_type_label="system design", role_title="Senior Engineer", target_level="Senior (L5)", tone_instruction=practice_tone_instruction("supportive"), **practice_reply_rubric_args(SYSTEM_DESIGN.grader, SYSTEM_DESIGN.signal_keys))


def test_eval_datasets_schema_splits_runtime_modes_and_decoded_pii() -> None:
    pii_patterns = (
        ("Email-like PII", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
        ("Phone-like PII", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
        ("SSN-like PII", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
        ("URL/profile identifier", re.compile(r"https?://|linkedin\.com|github\.com|drive\.google\.com", re.I)),
        ("Street address", re.compile(r"\b\d{2,5}\s+[A-Z][a-z]+\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Ln|Lane)\b")),
    )
    for target, filename in (("triage_window", "triage_window.jsonl"), ("practice_interviewer", "practice_interviewer.jsonl")):
        rows = load_jsonl_dataset(DATASETS_DIR / filename)
        validate_dataset(target, rows)
        train, val = split_dataset(rows)
        assert len(train) >= 6 and len(val) >= 3 and {r["id"] for r in train}.isdisjoint({r["id"] for r in val})
        for row in rows:
            for s in _walk_decoded_strings(row):
                for label, pat in pii_patterns:
                    assert not pat.search(s), f"{label} in {filename}: {s[:80]}"
            if target == "triage_window":
                assert row["session_index"]["capture_mode"] in ("in_person", "remote_meet")
            assert render_system_prompt_for_example(target, row).strip() and build_user_prompt_for_example(target, row).strip() and isinstance(json.loads(row["reference_response"]), dict)

    tw_rows = load_jsonl_dataset(DATASETS_DIR / "triage_window.jsonl")
    with pytest.raises(ValueError, match="disjoint train and val"):
        split_dataset([r for r in tw_rows if r["split"] == "train"])
    bad_split = [dict(tw_rows[0], split="dev"), dict(tw_rows[-1], split="val")]
    with pytest.raises(ValueError, match="invalid `split`"):
        validate_dataset("triage_window", bad_split)
    with pytest.raises(ValueError, match="Unrecognized dataset split"):
        split_dataset(bad_split)
    missing_field = [{k: v for k, v in tw_rows[0].items() if k != "incoming_utterances"}]
    with pytest.raises(ValueError, match="incoming_utterances"):
        validate_dataset("triage_window", missing_field)


def test_deterministic_metrics_hardened_against_gaming_and_spoilers() -> None:
    tw_rows = load_jsonl_dataset(DATASETS_DIR / "triage_window.jsonl")
    by_tw = {r["id"]: r for r in tw_rows}
    handoff_ex, single_ex, hw_ex = by_tw["tw_02_rapid_handoff_split"], by_tw["tw_01_single_mic_speaker_flip"], by_tw["tw_06_hardware_separated_preserve"]
    assert score_triage_window(handoff_ex["reference_response"], handoff_ex)[0] == 1.0 and score_triage_window(handoff_ex["reference_response"], handoff_ex)[1]["failures"] == []

    orig = single_ex["incoming_utterances"][0]["text"]
    gamed = json.dumps({"plans": [
        None,
        {"utterance_id": "utt_02", "segments": [{"speaker": "candidate", "text": f"Fabricated preamble unrelated words before. {orig} Fabricated epilogue extra text inserted."}], "card_action": "keep_in_current", "confidence": "high", "rationale": "First entry missing suggested_title"},
        {"utterance_id": "utt_02", "segments": [{"speaker": "candidate", "text": orig}], "card_action": "keep_in_current", "suggested_title": "", "confidence": "high", "rationale": "Duplicate overwrite attempt"},
    ]})
    g_score, g_asi = score_triage_window(gamed, single_ex)
    assert g_score < 0.75
    for snippet in ("Non-object entry", "Duplicate plan entry", "Missing required string field `suggested_title`", "Transcript fidelity drift"):
        assert any(snippet in f for f in g_asi["failures"])

    bad_s, bad_asi = score_triage_window("not valid json at all", handoff_ex)
    assert bad_s == 0.0 and bad_asi["failures"]
    hw_s, hw_asi = score_triage_window(json.dumps({"plans": [{"utterance_id": "utt_31", "segments": [{"speaker": "candidate", "text": "Paraphrased text"}], "card_action": "keep_in_current", "suggested_title": "", "confidence": "high", "rationale": "Wrongly altered speaker"}]}), hw_ex)
    assert hw_s < 0.6 and any("Hardware-separated" in f for f in hw_asi["failures"])

    by_pi = {r["id"]: r for r in load_jsonl_dataset(DATASETS_DIR / "practice_interviewer.jsonl")}
    mono_ex, coding_ex = by_pi["pi_08_carl_monotonicity_guard"], by_pi["pi_06_coding_brute_force_no_spoiler"]
    pi_good, pi_good_asi = score_practice_interviewer_reply(mono_ex["reference_response"], mono_ex)
    assert pi_good == 1.0 and pi_good_asi["failures"] == []

    carl_partial = {"context": "partial", "action": "partial", "result": "partial", "learning": "missing"}
    sp_s, sp_asi = score_practice_interviewer_reply(json.dumps({
        "interviewer_reply": "Great start passing those four tests with the nested loop. Instead of quadratic time, use a hash map to store each number and look up target minus num as you iterate. When the complement is already in the map, return the two indices immediately. Can you code that up now?",
        "should_advance": False, "carl_signals": carl_partial, "coach_nudge": {"tone": "tip", "message": "Great instinct verifying a clean baseline first—now optimize the lookup."},
    }), coding_ex)
    assert sp_s < 0.85 and any("Spoiler leaked" in f for f in sp_asi["failures"]) and any("4 sentences" in f for f in sp_asi["failures"])

    ns_s, ns_asi = score_practice_interviewer_reply(json.dumps({"interviewer_reply": ["Not", "a", "string"], "should_advance": False, "carl_signals": carl_partial, "coach_nudge": {"tone": "tip", "message": 12345}}), coding_ex)
    assert ns_s < 0.65 and any("`interviewer_reply` must be a string" in f for f in ns_asi["failures"]) and any("`coach_nudge.message` must be a string" in f for f in ns_asi["failures"])

    m_s, m_asi = score_practice_interviewer_reply(json.dumps({"interviewer_reply": "You failed to explain the spike clearly. Move on.", "should_advance": False, "carl_signals": {"context": "missing", "action": "partial", "result": "partial", "learning": "strong"}, "coach_nudge": {"tone": "tip", "message": "That was a weak answer overall."}}), mono_ex)
    assert m_s < 0.45 and any("monotonicity" in f.lower() for f in m_asi["failures"]) and any("harsh" in f.lower() for f in m_asi["failures"])

    ok, errs = validate_candidate_prompt("triage_window", "Emit valid JSON with {{diarize_rules}} and {extra}.")
    assert not ok and any("double-braced" in e.lower() for e in errs) and any("{extra}" in e for e in errs)
    invalid_eval = evaluate_candidate_on_examples(target="triage_window", candidate_text="Emit valid JSON without required placeholders.", examples=tw_rows[:2], runner=lambda *_: (_ for _ in ()).throw(AssertionError("Runner should not be called for invalid prompt")))
    assert invalid_eval["valid_prompt"] is False and invalid_eval["mean_score"] == 0.0


def test_runtime_task_settings_endpoint_key_isolation_and_error_sanitization() -> None:
    assert TARGET_TEMPERATURES == {"triage_window": 0.0, "practice_interviewer": 0.4, "suggest_probes": 0.35, "practice_retry_eval": 0.35, "practice_hint": 0.4, "practice_debrief": 0.35}
    for target, ex, expected in (("triage_window", {"incoming_utterances": [{}]}, 450), ("triage_window", {"incoming_utterances": [{}, {}, {}]}, 660), ("practice_interviewer", {}, 480), ("suggest_probes", {}, 420), ("practice_retry_eval", {}, 380), ("practice_hint", {}, 160)):
        assert compute_max_tokens(target, ex) == expected
    fake_env = {"LLM_BASE_URL": "https://api.openai.com/v1", "LLM_API_KEY": "sk-secret-openai-key", "OMLX_API_KEY": "omlx-secret-local-key"}
    assert resolve_task_endpoint_and_key("https://other-host.example/v1", None, env=fake_env) == ("https://other-host.example/v1", "local-no-key")
    assert resolve_task_endpoint_and_key(None, None, env=fake_env) == ("https://api.openai.com/v1", "sk-secret-openai-key")
    assert resolve_task_endpoint_and_key(None, None, env={"OMLX_API_KEY": "omlx-secret-local-key"}) == ("http://localhost:8000/v1", "omlx-secret-local-key")
    redacted = _sanitize_error_message(RuntimeError("401 Unauthorized: Bearer tok_secret12345 api_key=sk-1234567890abcdef\nnext line"))
    assert "tok_secret12345" not in redacted and "sk-1234567890abcdef" not in redacted and "\n" not in redacted and "[REDACTED]" in redacted


def test_optimize_gepa_dry_run_eval_outage_and_stubbed_gepa_orchestration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts_before = (SRC_DIR / "prompts.py").read_text(encoding="utf-8")
    for target in sorted(TARGET_TO_PROMPT_NAME):
        out_dir = tmp_path / f"run_{target}"
        assert gepa_cli_main(["--target", target, "--dry-run", "--output-dir", str(out_dir)]) == 0
        rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        assert rep["status"] == "ok" and rep["mode"] == "dry_run" and rep["baseline"]["train_mean_score"] >= 0.95 and rep["baseline"]["val_mean_score"] >= 0.95 and rep["candidate"]["changed"] is False

    assert "-old_final\n+new_final\n" in build_prompt_diff("triage_window", "line1\nold_final", "line1\nnew_final")
    def failing_runner_factory(**_kw: Any) -> Any:
        return lambda _s, _u, _e: (_ for _ in ()).throw(ConnectionError("Connection refused to http://localhost:8000/v1 with Bearer sk-secret123456"))
    monkeypatch.setattr("evals.optimize_gepa.make_openai_compatible_task_runner", failing_runner_factory)
    outage_dir = tmp_path / "run_outage"
    assert gepa_cli_main(["--target", "triage_window", "--eval-only", "--output-dir", str(outage_dir)]) == 1
    outage_text = (outage_dir / "report.json").read_text(encoding="utf-8")
    outage_rep = json.loads(outage_text)
    assert outage_rep["status"] == "backend_error" and outage_rep["baseline"]["train"]["backend_failed"] is True and "sk-secret123456" not in outage_text

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: None if name in ("gepa", "litellm") else real_find_spec(name, *a, **kw))
    with pytest.raises(RuntimeError, match="uv sync --extra gepa"):
        preflight_gepa_dependencies("openai/gpt-5.1")

    tw_spec = get_prompt_spec("triage_window")
    tuned = tw_spec.default_text + "\n4. EXTRA: Emit raw JSON only."
    class _FakeGEPAResult:
        def __init__(self, best_cand: dict[str, str], scores: list[float], best_idx: int) -> None:
            self.best_candidate, self.val_aggregate_scores, self.best_idx, self.total_metric_calls = best_cand, scores, best_idx, 12

    def _fake_opt(**kw: Any) -> _FakeGEPAResult:
        score, side = kw["evaluator"](kw["seed_candidate"], kw["dataset"][0])
        assert score == 1.0 and side["failures"] == []
        return _FakeGEPAResult({"system_prompt": tuned}, [0.85, 0.99], 1)

    fake_oa = _install_fake_gepa(monkeypatch, _fake_opt, has_litellm=True)
    monkeypatch.setattr("evals.optimize_gepa.make_openai_compatible_task_runner", lambda **_kw: (lambda _s, _u, ex: ex["reference_response"]))
    gepa_dir = tmp_path / "run_stubbed_gepa"
    assert gepa_cli_main(["--target", "triage_window", "--output-dir", str(gepa_dir)]) == 0
    g_rep = json.loads((gepa_dir / "report.json").read_text(encoding="utf-8"))
    assert g_rep["status"] == "ok" and g_rep["mode"] == "gepa_optimize" and g_rep["gepa"]["best_val_score"] == 0.99 and g_rep["candidate"]["changed"] is True and g_rep["candidate"]["rejected_invalid_candidate"] is False
    assert "+4. EXTRA: Emit raw JSON only." in (gepa_dir / "prompt.diff").read_text(encoding="utf-8")

    fake_oa.optimize_anything = lambda **_kw: _FakeGEPAResult({"system_prompt": "Broken prompt missing required placeholder completely."}, [0.1], 0)  # type: ignore[attr-defined]
    inv_dir = tmp_path / "run_invalid_cand"
    assert gepa_cli_main(["--target", "triage_window", "--output-dir", str(inv_dir)]) == 0
    i_rep = json.loads((inv_dir / "report.json").read_text(encoding="utf-8"))
    assert i_rep["candidate"]["rejected_invalid_candidate"] is True and i_rep["candidate"]["changed"] is False
    assert (inv_dir / "candidate_prompt.txt").read_text(encoding="utf-8") == tw_spec.default_text and (inv_dir / "prompt.diff").read_text(encoding="utf-8") == ""
    assert (SRC_DIR / "prompts.py").read_text(encoding="utf-8") == prompts_before


def test_gepa_cli_transport_parsing_preflight_and_runners(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw, exp in (("http://localhost:8000/v1", None), ("cli://claude", ("claude", "")), ("cli://claude/sonnet", ("claude", "sonnet")), ("cli://agy/gemini-4-neon:high", ("agy", "gemini-4-neon:high")), ("cli://codex/gpt-6.1-sol", ("codex", "gpt-6.1-sol"))):
        assert parse_cli_transport(raw) == exp
    with pytest.raises(ValueError, match="Unsupported CLI backend"):
        parse_cli_transport("cli://unknown_cli/model")

    monkeypatch.setattr("evals.optimize_gepa.shutil.which", lambda name: f"/usr/local/bin/{name}")
    _install_fake_gepa(monkeypatch, has_litellm=False)
    preflight_gepa_dependencies("cli://claude/sonnet")

    seen: list[dict[str, Any]] = []
    async def fake_complete(self: Any, **kw: Any) -> str:
        seen.append({"cli": self.config.cli_backend, **kw})
        return '{"ok": true}'
    monkeypatch.setattr(InterviewCopilotLLM, "_complete_text", fake_complete)

    runner = make_cli_task_runner(target="triage_window", model="haiku", base_url="cli://claude", temperature=0.0)
    assert runner("sys prompt", "user prompt", {"incoming_utterances": [{}]}) == '{"ok": true}'
    assert seen[-1]["cli"] == "claude" and seen[-1]["model"] == "haiku" and seen[-1]["expect_json"] is True
    reflect = make_cli_reflection_lm("cli://agy/gemini-4-neon:high")
    assert reflect("Improve this prompt") == '{"ok": true}' and seen[-1]["cli"] == "agy" and seen[-1]["model"] == "gemini-4-neon:high" and seen[-1]["expect_json"] is False
    assert reflect([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]) == '{"ok": true}' and seen[-1]["system"] == "S" and seen[-1]["user"] == "U"


def test_practice_debrief_dataset_and_scorer() -> None:
    rows = load_jsonl_dataset(DATASETS_DIR / "practice_debrief.jsonl")
    validate_dataset("practice_debrief", rows)
    train, val = split_dataset(rows)
    assert len(train) >= 6 and len(val) >= 4
    ex = rows[0]
    assert render_system_prompt_for_example("practice_debrief", ex).strip() and build_user_prompt_for_example("practice_debrief", ex).strip()
    assert compute_max_tokens("practice_debrief", ex) == 1600 and TARGET_TEMPERATURES["practice_debrief"] == 0.35

    good_json = json.dumps({
        "overall_encouragement": "Strong ownership on your webhook outage story, and a crisp start on cross-team trade-offs.",
        "top_strengths": ["Led incident command and isolated the poison-pill partner into a dead-letter shard within 28 minutes.", "Followed up with an automated canary check that prevented repeat certificate outages."],
        "carl_primer": "CARL turns strong engineering work into unmistakable L5 ownership by naming measurable impact and lasting takeaways.",
        "question_reviews": [
            {"question_id": "q_01", "title": "Production Outage Mitigation", "prompt": "Tell me about a high-severity production outage you owned end to end.", "carl": {"context": "strong", "action": "strong", "result": "strong", "learning": "strong"}, "strength": "Clear metrics on the 1.8M backlog, 28-minute hotfix, and proactive canary check.", "coaching_tip": "Highlight how you coordinated updates with support during the drain.", "carl_reframe": "Context: 1.8M backed-up webhooks. Action: isolated dead-letter shard and shipped jitter fix. Result: drained in 28 minutes with zero lost orders and added cert canaries."},
            {"question_id": "q_02", "title": "Cross-Team API Disagreement", "prompt": "Tell me about a time you disagreed with another team on a technical approach.", "carl": {"context": "strong", "action": "partial", "result": "missing", "learning": "missing"}, "strength": "You framed the GraphQL vs REST caching tension concisely.", "coaching_tip": "Name the exact contract you agreed on, the latency outcome, and what changed for future API reviews.", "carl_reframe": "I met the mobile lead to benchmark REST cache hit rates against GraphQL queries, agreed on a thin BFF endpoint that kept p99 under 40ms, and documented an API decision rubric."},
        ],
        "retry_drill": {"question_id": "q_02", "focus": "Quantify Result & Add Learning (45s)", "prompt": "In 45 seconds, close your GraphQL vs REST story with the concrete outcome and one team-wide lesson."},
    })
    score, info = score_practice_debrief(good_json, ex)
    assert score >= 0.95, info
    bad_json = json.dumps({
        "overall_encouragement": "Great job.", "top_strengths": ["Nice answer."], "carl_primer": "Use CARL.",
        "question_reviews": [{"question_id": "Q1", "title": "Outage", "prompt": "Outage", "carl": {"context": "strong", "action": "strong", "result": "strong", "learning": "strong"}, "strength": "Good.", "coaching_tip": "Keep going.", "carl_reframe": "Reframe."}],
        "retry_drill": {"question_id": "q_01", "focus": "Polish", "prompt": "Try again."},
    })
    bad_score, bad_info = score_practice_debrief(bad_json, ex)
    assert bad_score < 0.55, bad_info


def test_practice_debrief_retries_once_on_malformed_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm, calls = _make_llm(tmp_path), []
    valid_reply = json.dumps({
        "overall_encouragement": "Strong ownership across your migration.", "top_strengths": ["Clear metrics.", "Calm execution."], "carl_primer": "CARL turns actions into clear L5 impact.",
        "question_reviews": [{"question_id": "q1", "title": "Ownership", "prompt": "Tell me about a time...", "carl": {"context": "strong", "action": "strong", "result": "partial", "learning": "missing"}, "strength": "Owned rollout cleanly.", "coaching_tip": "Add a concrete metric.", "carl_reframe": "I led the rollout, cutting errors by [X%]."}],
        "retry_drill": {"question_id": "q1", "focus": "Quantify Result", "prompt": "In 45 seconds, add the outcome metric."},
    })
    async def fake_complete(**kw: Any) -> str:
        calls.append(kw)
        return '{"overall_encouragement": "Great work on "migration"!", "question_reviews": []}' if len(calls) == 1 else valid_reply
    monkeypatch.setattr(llm, "_complete_text", fake_complete)
    result = asyncio.run(llm.generate_practice_debrief(role_title="Senior Engineer", company="Acme", interview_type="behavioral", target_level="Senior (L5)", questions=[{"id": "q1", "title": "Ownership", "prompt": "Tell me about a time..."}], turns=[{"role": "candidate", "question_id": "q1", "text": "I owned the rollout."}]))
    assert len(calls) == 2 and calls[0]["temperature"] == 0.35 and calls[1]["temperature"] == 0.0 and "invalid JSON syntax" in calls[1]["user"] and result["overall_encouragement"] == "Strong ownership across your migration."
