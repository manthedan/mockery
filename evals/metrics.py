from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from mockery.llm import _extract_json_object, _head_tail_excerpt
from mockery.practice_conversation import format_bounded_list, practice_max_followups
from mockery.prompts import (
    practice_debrief_rubric_args, practice_hint_behavioral_nudge, practice_reply_rubric_args,
    practice_signal_schema, practice_tone_instruction, probe_guidance_for, render_prompt,
    triage_diarize_rules, validate_prompt_template,
)
from mockery.rubrics import Rubric, framework_for, rubric_for

TARGET_TO_PROMPT_NAME: dict[str, str] = {
    "triage_window": "triage_window", "practice_interviewer": "practice_interviewer_reply",
    "suggest_probes": "suggest_probes", "practice_retry_eval": "practice_retry_eval",
    "practice_hint": "practice_hint", "practice_debrief": "practice_debrief",
}
CARL_DIMS: tuple[str, ...] = ("context", "action", "result", "learning")
CARL_RANK: dict[str, int] = {"missing": 0, "partial": 1, "strong": 2}
VALID_SPEAKERS = {"interviewer", "candidate"}
VALID_CARD_ACTIONS = {"keep_in_current", "open_new_card", "ignore_backchannel"}
VALID_CONFIDENCES = {"high", "medium", "low"}
VALID_NUDGE_TONES = {"encourage", "tip"}
VALID_SPLITS = {"train", "val"}

HARSH_TONE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I) for p in (
        r"\byou\s+failed\b", r"\bterrible\b", r"\bcompletely\s+wrong\b", r"\bweak\s+answer\b",
        r"\bpoor\s+answer\b", r"\binadequate\b", r"\bunacceptable\b", r"\bnot\s+good\s+enough\b",
    )
)
WORD_RE = re.compile(r"[a-z0-9']+", re.I)
SENTENCE_END_RE = re.compile(r"[.!?]+(?=\s|$)")
_MD_WALL_RE = re.compile(r"(^|\n)\s*(#{1,6}\s|```|[-*]\s)")
_PRONOUN_POLICE_RE = re.compile(
    r"(?:you\s+said\s+['\"]?we['\"]?|['\"]?i['\"]?\s+(?:vs\.?|versus)\s+['\"]?we['\"]?|"
    r"stop\s+saying\s+['\"]?we['\"]?|instead\s+of\s+['\"]?we['\"]?)", re.I,
)
_MATH_PEDANTRY_RE = re.compile(
    r"(?:back[- ]of[- ]the[- ]envelope|exact\s+(?:bytes|qps|bandwidth|storage)\s+calculation|"
    r"calculate\s+the\s+exact)", re.I,
)
_REQ_STRS: dict[str, tuple[str, ...]] = {
    "practice_interviewer": ("role_title", "interview_type", "target_level", "candidate_answer"),
    "suggest_probes": ("interview_type", "role_title", "card_title", "transcript"),
    "practice_retry_eval": ("role_title", "target_level", "drill_focus", "drill_prompt", "original_answer", "retry_answer"),
    "practice_hint": ("interview_type", "target_level"),
    "practice_debrief": ("role_title", "interview_type", "target_level"),
}
_REQ_CARL: dict[str, tuple[tuple[str, str, bool], ...]] = {
    "practice_interviewer": (("existing_carl", "existing_carl", False), ("expected.expected_carl", "expected_carl", True)),
    "practice_retry_eval": (("expected.expected_carl_after", "expected_carl_after", True),),
}
_WEIGHTS: dict[str, dict[str, float]] = {
    "triage_window": {"json_validity": 0.10, "schema": 0.10, "speaker_diarization": 0.30, "content_preservation": 0.15, "card_boundary": 0.27, "confidence": 0.08},
    "practice_interviewer": {"json_validity": 0.10, "schema": 0.15, "should_advance": 0.20, "carl_and_monotonicity": 0.22, "grounding_and_style": 0.18, "tone_and_no_spoiler": 0.15},
    "suggest_probes": {"json_validity": 0.10, "schema": 0.15, "conciseness": 0.25, "novelty": 0.20, "grounding": 0.18, "naturalness_guards": 0.12},
    "practice_retry_eval": {"json_validity": 0.10, "schema": 0.15, "carl_honesty": 0.40, "grounding_and_style": 0.22, "tone": 0.13},
    "practice_hint": {"plain_text_format": 0.18, "brevity": 0.24, "grounding": 0.23, "no_spoiler_and_tone": 0.35},
    "practice_debrief": {"json_validity": 0.10, "schema_and_ids": 0.20, "carl_and_drill": 0.35, "grounding_and_conciseness": 0.25, "tone": 0.10},
}


class _Ctx:
    """Shared accumulator for deterministic scorer checks, failures, suggestions, and rollups."""

    def __init__(self, example: dict[str, Any]) -> None:
        self.example, self.failures, self.suggestions = example, [], []

    @staticmethod
    def s(val: Any) -> str:
        return val.strip() if isinstance(val, str) else ""

    @staticmethod
    def ne(seq: Any) -> list[str]:
        return [str(x) for x in (seq or []) if str(x).strip()]

    @staticmethod
    def avg(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    @staticmethod
    def pats(patterns: Any, text: str, flags: int = re.IGNORECASE) -> list[str]:
        return [p for p in (patterns or []) if isinstance(p, str) and p.strip() and re.search(p, text, flags=flags)]

    @staticmethod
    def fits(text: str, max_sents: int, max_words: int) -> bool:
        return bool(text) and _count_sentences(text) <= max_sents and len(text.split()) <= max_words

    def flag(self, cond: bool, fail: str, sugg: str = "") -> bool:
        if cond:
            self.failures.append(fail)
            if sugg:
                self.suggestions.append(sugg)
        return cond

    def parse_json(self, raw_output: str, bad_sugg: str, wrap_sugg: str) -> tuple[dict[str, Any] | None, float, tuple[float, dict[str, Any]] | None]:
        parsed, j_score, note = _parse_json_with_strictness(raw_output)
        self.flag(bool(note), note or "", wrap_sugg if parsed is not None else "")
        if parsed is None:
            return None, 0.0, (0.0, {"example_id": self.example.get("id"), "subscores": {"json_validity": 0.0}, "failures": self.failures, "suggestions": [bad_sugg]})
        return parsed, j_score, None

    def check_harsh(self, text: str, label: str, sugg: str = "") -> list[str]:
        hits = [p.pattern for p in HARSH_TONE_PATTERNS if p.search(text)]
        self.flag(bool(hits), f"{label}: {hits}", sugg)
        return hits

    def grade_carl(
        self, pred_map: dict[str, str], exp_map: dict[str, Any], label_fmt: str,
        *, prev_map: dict[str, Any] | None = None, must_not_inflate: set[str] | None = None, inflate_fmt: str = "",
    ) -> tuple[list[float], list[str], list[str]]:
        pts, mono, inflated = [], [], []
        for dim in CARL_DIMS:
            pv, ev = pred_map.get(dim, ""), str(exp_map.get(dim, "missing")).strip().lower()
            if pv not in CARL_RANK:
                pts.append(0.0)
                continue
            diff = abs(CARL_RANK[pv] - CARL_RANK.get(ev, 0))
            pts.append(1.0 if diff == 0 else (0.5 if diff == 1 else 0.0))
            if diff:
                self.failures.append(f"{label_fmt.format(dim=dim)} {'slightly' if diff == 1 else 'far'} off: expected {ev!r}, got {pv!r}.")
            if prev_map is not None and CARL_RANK[pv] < CARL_RANK.get((prev := str(prev_map.get(dim, "missing")).strip().lower()), 0):
                mono.append(f"{dim}: {prev} -> {pv}")
            if must_not_inflate and dim in must_not_inflate and CARL_RANK[pv] > CARL_RANK[ev]:
                inflated.append(inflate_fmt.format(dim=dim, ev=ev, pv=pv))
        return pts, mono, inflated

    def finish(self, target: str, raw_subs: dict[str, float], *, penalty: float = 0.0) -> tuple[float, dict[str, Any]]:
        subs = {k: round(v, 4) for k, v in raw_subs.items()}
        total = sum(w * subs[k] for k, w in _WEIGHTS[target].items()) - penalty
        return round(max(0.0, min(1.0, total)), 4), {
            "example_id": self.example.get("id"), "subscores": subs,
            "failures": self.failures, "suggestions": list(dict.fromkeys(self.suggestions)),
        }


def load_jsonl_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            if not (line := raw_line.strip()):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            rows.append(item)
    return rows


def validate_dataset(target: str, rows: list[dict[str, Any]]) -> None:
    """Validate dataset schema, unique IDs, split labels, and target-specific fields before model calls."""
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    need(target in TARGET_TO_PROMPT_NAME, f"Unsupported eval target: {target!r}")
    need(bool(rows), "Dataset is empty; expected at least one train and one val example.")
    seen: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        rid, sp, expected = row.get("id"), row.get("split"), row.get("expected")
        need(isinstance(rid, str) and bool(rid.strip()), f"Row {idx} is missing a non-empty string `id`.")
        need(rid not in seen, f"Duplicate example `id` {rid!r} in dataset.")
        seen.add(rid)
        need(sp in VALID_SPLITS, f"Row {rid!r} has invalid `split`={sp!r}; expected one of {sorted(VALID_SPLITS)}.")
        need(isinstance(expected, dict), f"Row {rid!r} is missing required object `expected`.")
        for k in _REQ_STRS.get(target, ()):
            need(isinstance(row.get(k), str) and bool(row[k].strip()), f"Row {rid!r} requires non-empty string `{k}`.")
        for label, key, in_exp in _REQ_CARL.get(target, ()):
            obj = (expected if in_exp else row).get(key)
            need(isinstance(obj, dict) and all(obj.get(d) in CARL_RANK for d in CARL_DIMS), f"Row {rid!r} requires valid `{label}` for all 4 CARL dims.")
        if target in ("practice_interviewer", "practice_hint"):
            cq = row.get("current_question")
            need(isinstance(cq, dict) and isinstance(cq.get("prompt"), str) and bool(cq["prompt"].strip()), f"Row {rid!r} requires `current_question.prompt`.")
        if target == "triage_window":
            need(isinstance(row.get("diarize"), bool), f"Row {rid!r} requires boolean `diarize`.")
            need(isinstance(row.get("session_index"), dict), f"Row {rid!r} requires object `session_index`.")
            inc, exp_plans = row.get("incoming_utterances"), expected.get("plans")
            need(isinstance(inc, list) and bool(inc), f"Row {rid!r} requires non-empty list `incoming_utterances`.")
            in_ids = set()
            for u in inc:
                need(isinstance(u, dict) and isinstance(u.get("id"), str) and bool(u["id"].strip()) and u.get("current_speaker") in VALID_SPEAKERS and isinstance(u.get("text"), str), f"Row {rid!r} has invalid entry in `incoming_utterances`.")
                in_ids.add(u["id"])
            need(isinstance(exp_plans, list) and bool(exp_plans), f"Row {rid!r} requires non-empty `expected.plans`.")
            for ep in exp_plans:
                need(isinstance(ep, dict) and ep.get("utterance_id") in in_ids and ep.get("card_action") in VALID_CARD_ACTIONS and isinstance(ep.get("expected_segments"), list) and bool(ep["expected_segments"]), f"Row {rid!r} has invalid entry in `expected.plans`.")
                need(all(isinstance(s, dict) and s.get("speaker") in VALID_SPEAKERS for s in ep["expected_segments"]), f"Row {rid!r} has invalid `expected_segments` entry.")
        elif target == "practice_interviewer":
            need(isinstance(row.get("follow_up_count"), int) and not isinstance(row.get("follow_up_count"), bool), f"Row {rid!r} requires integer `follow_up_count`.")
            need(isinstance(expected.get("should_advance"), bool), f"Row {rid!r} requires boolean `expected.should_advance`.")
        elif target == "practice_debrief":
            for key, src in (("questions", row), ("turns", row), ("expected.question_ids", expected)):
                val = src.get(key.split(".")[-1])
                need(isinstance(val, list) and bool(val), f"Row {rid!r} requires non-empty `{key}`.")


def split_dataset(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition dataset into strict, disjoint, non-empty train and val splits."""
    train, val = [], []
    for row in rows:
        if (sp := row.get("split")) == "train":
            train.append(row)
        elif sp == "val":
            val.append(row)
        else:
            raise ValueError(f"Unrecognized dataset split {sp!r} on row {row.get('id')!r}; expected 'train' or 'val'.")
    if not train or not val:
        raise ValueError(f"Dataset must contain non-empty disjoint train and val splits (got train={len(train)}, val={len(val)}).")
    return train, val


def validate_candidate_prompt(target: str, candidate_text: str) -> tuple[bool, list[str]]:
    if not isinstance(candidate_text, str) or len(candidate_text.strip()) < 40:
        return False, ["Candidate prompt must be a non-empty instruction string (>= 40 chars)."]
    errors = validate_prompt_template(TARGET_TO_PROMPT_NAME[target], candidate_text)
    return (not errors), errors


def _rubric_for_example(example: dict[str, Any]) -> Rubric:
    itype = str(example.get("interview_type") or "behavioral")
    return rubric_for(itype, framework_for(itype, str(example.get("answer_framework") or "carl")))


def _normalize_eval_signals(raw_map: Any, rubric: Rubric) -> dict[str, str]:
    if not isinstance(raw_map, dict):
        return {}
    out: dict[str, str] = {}
    for sig in rubric.signals:
        v = raw_map.get(sig.key)
        if v is None and rubric.legacy_slot_fallback:
            v = raw_map.get(sig.slot)
        if isinstance(v, str) and v.strip().lower() in CARL_RANK:
            out[sig.slot] = v.strip().lower()
    return out


def render_system_prompt_for_example(target: str, example: dict[str, Any], *, override_text: str | None = None) -> str:
    if target not in TARGET_TO_PROMPT_NAME:
        raise ValueError(f"Unsupported eval target: {target!r}")
    if target == "triage_window":
        return render_prompt("triage_window", override_text=override_text, diarize_rules=triage_diarize_rules(bool(example.get("diarize", True))))
    if target == "suggest_probes":
        return render_prompt("suggest_probes", override_text=override_text, probe_guidance=probe_guidance_for(str(example.get("interview_type") or "behavioral")))
    rubric = _rubric_for_example(example)
    if target == "practice_interviewer":
        return render_prompt(
            "practice_interviewer_reply", override_text=override_text,
            interview_type_label=str(example.get("interview_type") or "behavioral").replace("_", " "),
            role_title=str(example.get("role_title") or "Software Engineer"),
            target_level=str(example.get("target_level") or "Senior (L5)"),
            tone_instruction=practice_tone_instruction(str(example.get("coach_style") or "supportive")),
            **practice_reply_rubric_args(rubric.grader, rubric.signal_keys, coached=rubric.coached),
        )
    if target == "practice_retry_eval":
        return render_prompt("practice_retry_eval", override_text=override_text, signal_schema=practice_signal_schema(rubric.signal_keys, coached=rubric.coached))
    if target == "practice_hint":
        return render_prompt("practice_hint", override_text=override_text, behavioral_nudge=practice_hint_behavioral_nudge(rubric.grader, coached=rubric.coached))
    return render_prompt("practice_debrief", override_text=override_text, **practice_debrief_rubric_args(rubric.grader, rubric.signal_keys, coached=rubric.coached))


def build_triage_user_prompt(example: dict[str, Any]) -> str:
    return json.dumps({"session_index": example["session_index"], "incoming_utterances": example["incoming_utterances"]}, ensure_ascii=False)


def _format_ws(ws: Any, specs: tuple[tuple[str, str, int, bool, str], ...]) -> str:
    if not isinstance(ws, dict):
        return ""
    return "".join(f"\n{hdr.format(language=ws.get('language', 'code'))}\n{_head_tail_excerpt(str(val).strip(), lim) if ht else str(val)[:lim]}{tail}" for key, hdr, lim, ht, tail in specs if (val := ws.get(key)))


def _fmt_turns(turns: list[dict[str, Any]], *, limit: int | None = None, qid: str | None = None) -> str:
    return "\n".join(f"{str(t.get('role') or '').upper()}: {t.get('text', '')}" for t in (turns[-limit:] if limit else turns) if t.get("role") in ("interviewer", "candidate") and (qid is None or str(t.get("question_id") or "") == qid))


def build_practice_interviewer_user_prompt(example: dict[str, Any]) -> str:
    itype, rubric = str(example.get("interview_type") or "behavioral"), _rubric_for_example(example)
    max_fu, cur_q, next_q = practice_max_followups(itype), example.get("current_question") or {}, example.get("next_question")
    ws_block = _format_ws(example.get("workspace_context"), (
        ("diagram_summary", "LIVE SYSTEM DESIGN DIAGRAM STATE:", 2500, False, "\n"),
        ("design_notes", "LIVE SYSTEM DESIGN NOTES (API / SCHEMA / MATH):", 3000, True, "\n"),
        ("code", "LIVE CODING WORKSPACE ({language}):\n```", 3000, False, "\n```\n"), ("test_output", "LATEST TEST RUN OUTPUT:", 1200, False, "\n"),
    ))
    next_q_block = (
        f"Next planned question (ONLY introduce if should_advance=true): {next_q.get('prompt')}" if isinstance(next_q, dict) and next_q.get("prompt")
        else f"This is the FINAL question of the interview. If should_advance=true, wrap up warmly and invite them to view their {rubric.debrief_name}."
    )
    focus = str(cur_q.get("carl_focus") or "").strip()[:1000] or format_bounded_list(list(cur_q.get("core_requirements") or []), max_items=8, max_item_chars=200, max_total_chars=1000)
    dives = format_bounded_list(list(cur_q.get("deep_dives") or []), max_items=8, max_item_chars=240, max_total_chars=1600)
    fups = format_bounded_list(list(cur_q.get("follow_ups") or []), max_items=8, max_item_chars=240, max_total_chars=1600)
    pacing = (
        f"(system design: keep should_advance=false while clarifying requirements, sketching the baseline architecture, or exploring deep dives; advance only after requirements, baseline design, and 2-3 concrete bottlenecks/failure modes are covered OR after {max_fu} turns)."
        if itype == "system_design" else f"(advance once you've asked {max_fu} follow-ups OR they've already given strong complete signal)."
    )
    return (
        f"Current Question: {str(cur_q.get('prompt') or '')[:2000]}\n{rubric.focus_label}: {focus}\n"
        + (f"Deep-dive bottlenecks & failure modes to probe: {dives}\n" if dives else "")
        + f"Follow-ups already asked on this question: {int(example.get('follow_up_count') or 0)} {pacing}\n"
        + f"Suggested follow-up angles: {fups or '[]'}\n{next_q_block}\n{ws_block}\n"
        + f"Recent conversation:\n{_fmt_turns(example.get('recent_turns') or [], limit=8)}\n\nCandidate's latest answer:\n{str(example.get('candidate_answer') or '')}"
    )


def build_suggest_probes_user_prompt(example: dict[str, Any]) -> str:
    avoid = (list(example.get("already_asked") or [])[-6:] + list(example.get("prior_suggested") or [])[-6:])[-10:]
    avoid_block = ("\nQuestions already asked or suggested (DO NOT repeat or paraphrase these):\n- " + "\n- ".join(avoid)) if avoid else ""
    return (
        f"Target Role: {example.get('role_title')} | Focus: {example.get('interview_type')}\n"
        f"Rubric Context: {example.get('rubric_notes') or 'Standard pragmatic engineering bar'}\n\n"
        f"Active Card ({example.get('card_badge', 'Q1')}: {example.get('card_title')}):\n{example.get('transcript')}{avoid_block}"
    )


def build_practice_retry_eval_user_prompt(example: dict[str, Any]) -> str:
    return (
        f"Role: {example.get('role_title')} ({example.get('target_level')})\n"
        f"Retry Drill Focus: {example.get('drill_focus')}\nDrill Prompt: {example.get('drill_prompt')}\n\n"
        f"Original Answer:\n{str(example.get('original_answer') or '')[:2500]}\n\n"
        f"45-Second Retry Answer:\n{str(example.get('retry_answer') or '')[:2500]}"
    )


def build_practice_hint_user_prompt(example: dict[str, Any]) -> str:
    cur_q = example.get("current_question") or {}
    ws_note = _format_ws(example.get("workspace_context"), (
        ("diagram_summary", "Current diagram:", 1500, False, ""),
        ("design_notes", "Current design notes (API / schema / math):", 1500, True, ""),
        ("code", "Current code:", 1500, False, ""),
    ))
    return (
        f"Format: {example.get('interview_type')} ({example.get('target_level')})\nQuestion: {cur_q.get('prompt')}\n"
        f"Focus: {cur_q.get('carl_focus') or ', '.join(cur_q.get('core_requirements') or [])}\n"
        f"Recent exchange:\n{_fmt_turns(example.get('recent_turns') or [], limit=5)}{ws_note}"
    )


def build_practice_debrief_user_prompt(example: dict[str, Any]) -> str:
    questions, turns, company = list(example.get("questions") or []), list(example.get("turns") or []), str(example.get("company") or "").strip()
    per_q = max(1200, 10_000 // max(1, len(questions)))
    sections = [f"### [{qid}] {q.get('title', 'Question')}\n{_head_tail_excerpt(_fmt_turns(turns, qid=qid), per_q)}" for q in questions for qid in (str(q.get("id") or ""),)]
    ws_block = _format_ws(example.get("workspace_context"), (
        ("diagram_summary", "FINAL DIAGRAM:", 2000, False, "\n"), ("design_notes", "FINAL DESIGN NOTES (API / SCHEMA / MATH):", 2500, True, "\n"),
        ("code", "FINAL CODE:", 2500, False, "\n"), ("test_output", "TEST RESULTS:", 1000, False, "\n"),
    ))
    return (
        f"Role: {str(example.get('role_title') or 'Software Engineer')}" + (f" at {company}" if company else "")
        + f" | Target Level: {str(example.get('target_level') or 'Senior (L5)')} | Format: {str(example.get('interview_type') or 'behavioral')}\n"
        + "Answered Questions:\n" + "\n".join(f"- {q.get('id')}: {q.get('title')} — {q.get('prompt')}" for q in questions)
        + "\n\nPer-Question Transcript Excerpts:\n" + "\n\n".join(sections) + ws_block
    )


_USER_PROMPT_BUILDERS = {
    "triage_window": build_triage_user_prompt, "practice_interviewer": build_practice_interviewer_user_prompt,
    "suggest_probes": build_suggest_probes_user_prompt, "practice_retry_eval": build_practice_retry_eval_user_prompt,
    "practice_hint": build_practice_hint_user_prompt, "practice_debrief": build_practice_debrief_user_prompt,
}


def build_user_prompt_for_example(target: str, example: dict[str, Any]) -> str:
    if target not in _USER_PROMPT_BUILDERS:
        raise ValueError(f"Unsupported eval target: {target!r}")
    return _USER_PROMPT_BUILDERS[target](example)


def _parse_json_with_strictness(raw_output: str) -> tuple[dict[str, Any] | None, float, str | None]:
    if not (stripped := (raw_output or "").strip()):
        return None, 0.0, "Empty response; expected raw JSON object."
    try:
        if isinstance((parsed := json.loads(stripped)), dict):
            return parsed, 1.0, None
    except json.JSONDecodeError:
        pass
    try:
        if isinstance((recovered := _extract_json_object(stripped)), dict):
            return recovered, 0.75, "Response wrapped JSON in prose or markdown fences; emit raw JSON only."
    except Exception as exc:
        return None, 0.0, f"Invalid JSON output: {exc}"
    return None, 0.0, "JSON output was not a JSON object."


def _word_tokens(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text or "")]


def _text_fidelity_score(source_text: str, output_text: str) -> tuple[float, float]:
    src, out = _word_tokens(source_text), _word_tokens(output_text)
    if not src:
        return (1.0 if not out else 0.0), (1.0 if not out else 0.0)
    if not out:
        return 0.0, 0.0
    overlap = sum((Counter(src) & Counter(out)).values())
    prec, rec = overlap / len(out), overlap / len(src)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    combined = min(prec, 0.5 * f1 + 0.5 * difflib.SequenceMatcher(None, src, out).ratio())
    return (1.0 if combined >= 0.90 else max(0.0, combined / 0.90)), combined


def _count_sentences(text: str) -> int:
    if not (cleaned := (text or "").strip()):
        return 0
    matches = list(SENTENCE_END_RE.finditer(cleaned))
    return 1 if not matches else len(matches) + (1 if len(cleaned[matches[-1].end() :].strip().split()) >= 3 else 0)


def _token_jaccard(a: str, b: str) -> float:
    sa, sb = {w for w in _word_tokens(a) if len(w) >= 3}, {w for w in _word_tokens(b) if len(w) >= 3}
    return (len(sa & sb) / len(sa | sb)) if (sa and sb) else 0.0


def score_triage_window(raw_output: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministic scorer for `triage_window` returning `(score, side_info)`."""
    ctx = _Ctx(example)
    parsed, json_score, early = ctx.parse_json(raw_output, "Require strict JSON object output matching the `plans` schema.", "Reinforce emitting raw JSON with zero markdown fences or preamble.")
    if early or parsed is None:
        return early  # type: ignore[return-value]
    if not isinstance((raw_plans := parsed.get("plans")), list):
        ctx.failures.append("Missing top-level `plans` list in JSON response.")
        return round(0.1 * json_score, 4), {"example_id": example.get("id"), "subscores": {"json_validity": json_score, "schema": 0.0}, "failures": ctx.failures, "suggestions": ['Always wrap output items inside {"plans": [...]}.']}

    incoming_by_id = {u["id"]: u for u in example.get("incoming_utterances") or []}
    expected_plans, diarize = (example.get("expected") or {}).get("plans") or [], bool(example.get("diarize", True))
    actual_by_id: dict[str, dict[str, Any]] = {}
    extra_ids, dup_ids, malformed = [], [], 0
    for item in raw_plans:
        if not isinstance(item, dict):
            malformed += 1
            ctx.failures.append("Non-object entry found inside `plans`.")
            continue
        uid = ctx.s(item.get("utterance_id"))
        if uid not in incoming_by_id:
            extra_ids.append(uid or "<empty>")
        elif uid in actual_by_id:
            dup_ids.append(uid)
            ctx.failures.append(f"Duplicate plan entry for utterance_id={uid!r}.")
        else:
            actual_by_id[uid] = item
    ctx.flag(bool(extra_ids), f"Unknown or missing utterance_id entries: {extra_ids}", "Copy `utterance_id` verbatim from `incoming_utterances` with exactly one plan per utterance.")
    ctx.suggestions.extend(s for cond, s in ((dup_ids, "Emit exactly one plan object per incoming `utterance_id` without duplicates."), (malformed, "Every item in `plans` must be a valid JSON object matching the plan schema.")) if cond)

    schema_s, speaker_s, content_s, card_s, conf_s = [], [], [], [], []
    for exp in expected_plans:
        uid = exp["utterance_id"]
        orig, actual = incoming_by_id.get(uid, {}), actual_by_id.get(uid)
        if actual is None:
            ctx.failures.append(f"Missing plan for utterance_id={uid!r}.")
            for lst in (schema_s, speaker_s, content_s, card_s, conf_s):
                lst.append(0.0)
            continue

        segs, raw_act, raw_conf = actual.get("segments"), actual.get("card_action"), actual.get("confidence")
        has_title = "suggested_title" in actual and isinstance(actual.get("suggested_title"), str)
        action, conf, title, rat = ctx.s(raw_act), ctx.s(raw_conf).lower(), actual["suggested_title"].strip() if has_title else "", ctx.s(actual.get("rationale"))
        valid_segs = [
            {"speaker": s["speaker"].strip().lower(), "text": s["text"].strip()}
            for s in (segs if isinstance(segs, list) else [])
            if isinstance(s, dict) and isinstance(s.get("speaker"), str) and s["speaker"].strip().lower() in VALID_SPEAKERS and isinstance(s.get("text"), str) and s["text"].strip()
        ]
        checks = [bool(valid_segs) and isinstance(segs, list) and len(valid_segs) == len(segs), action in VALID_CARD_ACTIONS, conf in VALID_CONFIDENCES, has_title, bool(rat) and len(rat.split()) <= 24]
        schema_s.append(sum(checks) / len(checks))
        ctx.failures.extend(m for ok, m in zip(checks, (f"[{uid}] Invalid or empty `segments` items.", f"[{uid}] Invalid `card_action`={raw_act!r}.", f"[{uid}] Invalid `confidence`={raw_conf!r}.", f"[{uid}] Missing required string field `suggested_title`.", f"[{uid}] Missing or overly long `rationale`.")) if not ok)

        exp_segs = exp.get("expected_segments") or []
        exp_sp, act_sp = [s["speaker"] for s in exp_segs], [s["speaker"] for s in valid_segs]
        if not diarize:
            hw_ok = len(valid_segs) == 1 and valid_segs[0]["speaker"] == orig.get("current_speaker") and valid_segs[0]["text"].strip() == str(orig.get("text") or "").strip()
            speaker_s.append(1.0 if hw_ok else 0.0)
            ctx.flag(not hw_ok, f"[{uid}] Hardware-separated mode (`diarize=False`) mutated speaker or text.", "When speaker labels are hardware-separated, keep exactly 1 segment with original speaker and verbatim text.")
        elif act_sp == exp_sp:
            speaker_s.append(1.0)
        elif valid_segs and len(act_sp) == len(exp_sp):
            speaker_s.append(sum(a == b for a, b in zip(act_sp, exp_sp)) / len(exp_sp))
            ctx.failures.append(f"[{uid}] Speaker sequence mismatch: expected {exp_sp}, got {act_sp}.")
        else:
            speaker_s.append(round(0.25 * len(set(act_sp) & set(exp_sp)) / max(1, len(set(exp_sp))), 4))
            ctx.flag(True, f"[{uid}] Segment split mismatch: expected {len(exp_sp)} segment(s) {exp_sp}, got {len(act_sp)} {act_sp}.", "Split rapid mixed-speaker handoffs cleanly at the exact sentence boundary where speaker role switches." if len(exp_sp) > 1 else "")

        combined_out = " ".join(s["text"] for s in valid_segs)
        fidelity, raw_sim = _text_fidelity_score(str(orig.get("text") or ""), combined_out)
        hits = total_p = 0
        for idx, es in enumerate(exp_segs):
            seg_txt = valid_segs[idx]["text"].lower() if idx < len(valid_segs) else combined_out.lower()
            for phrase in es.get("must_contain") or []:
                total_p += 1
                hits += not ctx.flag(phrase.lower() not in seg_txt, f"[{uid}] Expected segment {idx} ({es['speaker']}) to contain {phrase!r}.")
        ctx.flag(raw_sim < 0.90, f"[{uid}] Transcript fidelity drift: added/dropped/reordered words (similarity={raw_sim:.2f}).", "Preserve speaker words verbatim in order without adding fabricated text or paraphrasing.")
        content_s.append(0.55 * (hits / total_p if total_p else 1.0) + 0.45 * fidelity)

        exp_act, req_title = exp["card_action"], bool(exp.get("require_title", False))
        act_ok = action == exp_act
        act_sugg = ("Do NOT open a new card on follow-up probes or clarifications—reserve `open_new_card` for brand-new primary questions or major design phases." if exp_act == "keep_in_current" and action == "open_new_card" else "Mark pure 1-3 word filler acknowledgements ('Yeah, totally.', 'Uh-huh.') as `ignore_backchannel`." if exp_act == "ignore_backchannel" else "")
        ctx.flag(not act_ok, f"[{uid}] Card action mismatch: expected {exp_act!r}, got {action!r}.", act_sugg)
        title_ok = (has_title and 3 <= len(title.split()) <= 10) if req_title else (has_title and title == "")
        ctx.flag(not title_ok, f"[{uid}] Expected 3-10 word `suggested_title` for `open_new_card`, got {title!r}." if req_title else f"[{uid}] `suggested_title` must be present and empty unless `card_action == 'open_new_card'`.")
        card_s.append((0.75 if act_ok else 0.0) + (0.25 if title_ok else 0.0))

        allowed = set(exp.get("allowed_confidences") or VALID_CONFIDENCES)
        conf_s.append(1.0 if conf in allowed else (0.4 if conf in VALID_CONFIDENCES else 0.0))
        ctx.flag(conf not in allowed and conf in VALID_CONFIDENCES, f"[{uid}] Confidence {conf!r} outside expected {sorted(allowed)}.")

    penalty = min(0.35, 0.10 * (len(extra_ids) + len(dup_ids) + malformed))
    return ctx.finish("triage_window", {"json_validity": json_score, "schema": ctx.avg(schema_s), "speaker_diarization": ctx.avg(speaker_s), "content_preservation": ctx.avg(content_s), "card_boundary": ctx.avg(card_s), "confidence": ctx.avg(conf_s), "structural_penalty": penalty}, penalty=round(penalty, 4))


def score_practice_interviewer_reply(raw_output: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministic scorer for `practice_interviewer_reply`."""
    ctx = _Ctx(example)
    parsed, json_score, early = ctx.parse_json(raw_output, "Require strict JSON output matching the practice interviewer schema.", "Emit raw JSON only without markdown fences or extra text.")
    if early or parsed is None:
        return early  # type: ignore[return-value]

    expected, existing_carl = example.get("expected") or {}, example.get("existing_carl") or {}
    raw_reply, raw_adv = parsed.get("interviewer_reply"), parsed.get("should_advance")
    raw_nudge = parsed.get("coach_nudge") if isinstance(parsed.get("coach_nudge"), dict) else {}
    raw_tone, raw_msg = raw_nudge.get("tone"), raw_nudge.get("message")
    r_ok, t_ok, m_ok = isinstance(raw_reply, str), isinstance(raw_tone, str), isinstance(raw_msg, str)
    reply, tone, msg = raw_reply.strip() if r_ok else "", raw_tone.strip().lower() if t_ok else "", raw_msg.strip() if m_ok else ""
    norm_carl = _normalize_eval_signals(parsed.get("carl_signals") if isinstance(parsed.get("carl_signals"), dict) else {}, _rubric_for_example(example))
    s_checks = [r_ok and bool(reply), isinstance(raw_adv, bool), len(norm_carl) == 4, t_ok and tone in VALID_NUDGE_TONES, m_ok and bool(msg)]
    ctx.flag(not r_ok, f"`interviewer_reply` must be a string, got {type(raw_reply).__name__}.")
    ctx.flag(r_ok and not reply, "Empty `interviewer_reply`.")
    ctx.flag(not isinstance(raw_adv, bool), f"`should_advance` must be a boolean, got {type(raw_adv).__name__}.")
    ctx.flag(len(norm_carl) < 4, f"`carl_signals` missing or invalid dimensions (valid={len(norm_carl)}/4).")
    ctx.flag(not t_ok or tone not in VALID_NUDGE_TONES, f"`coach_nudge.tone` must be 'encourage' or 'tip', got {raw_tone!r}.")
    ctx.flag(not m_ok, f"`coach_nudge.message` must be a string, got {type(raw_msg).__name__}.")
    ctx.flag(m_ok and not msg, "Empty `coach_nudge.message`.")

    exp_adv, pred_adv = bool(expected.get("should_advance", False)), raw_adv if isinstance(raw_adv, bool) else None
    ctx.flag(pred_adv is not exp_adv, f"`should_advance` mismatch: expected {exp_adv}, got {pred_adv!r} (follow_up_count={example.get('follow_up_count')}).",
             "Set `should_advance=true` once max follow-ups are reached or the candidate already gave complete CARL/technical signal." if exp_adv else "Keep `should_advance=false` and ask one targeted follow-up when key CARL or technical dimensions are still missing.")

    carl_pts, mono, _ = ctx.grade_carl(norm_carl, expected.get("expected_carl") or {}, "CARL `{dim}`", prev_map=existing_carl)
    ctx.flag(bool(mono), "CARL monotonicity violated (regressed previously earned signal): " + ", ".join(mono), "Never downgrade a CARL dimension below what the candidate already demonstrated in earlier turns.")
    carl_score = ctx.avg(carl_pts) * (1.0 if not mono else max(0.0, 1.0 - 0.5 * len(mono)))

    rw, sc = len(reply.split()), _count_sentences(reply)
    min_w, max_w, max_s = int(expected.get("min_reply_words", 8)), int(expected.get("max_reply_words", 85)), int(expected.get("max_reply_sentences", 3))
    len_ok, sent_ok, md_wall = min_w <= rw <= max_w, 1 <= sc <= max_s, bool(_MD_WALL_RE.search(reply))
    ctx.flag(not len_ok, f"`interviewer_reply` length out of spoken bounds: {rw} words (expected {min_w}-{max_w}).", "Keep spoken `interviewer_reply` concise (1-3 natural spoken sentences).")
    ctx.flag(bool(reply) and not sent_ok, f"`interviewer_reply` has {sc} sentences (expected 1-{max_s} spoken sentences).", "Limit `interviewer_reply` to 1-3 crisp spoken sentences.")
    ctx.flag(md_wall, "`interviewer_reply` contains markdown headers, code fences, or bullet lists unsuitable for speech.", "Emit plain conversational prose in `interviewer_reply` (no markdown formatting).")

    must_ref, reply_low = ctx.ne(expected.get("must_reference_any")), reply.lower()
    grounded = bool(reply) and (not must_ref or any(t.lower() in reply_low for t in must_ref))
    ctx.flag(bool(must_ref) and not grounded, f"`interviewer_reply` did not ground in candidate/workspace details (expected one of {must_ref[:5]}).", "Briefly acknowledge a specific detail from the candidate's answer, diagram, or test output before probing.")
    grounding_style = (0.35 if grounded else 0.0) + (0.25 if len_ok else 0.05 if rw > 0 else 0.0) + (0.20 if sent_ok else 0.0) + (0.20 if (reply and not md_wall) else 0.0)

    combined = f"{reply}\n{msg}"
    harsh = ctx.check_harsh(combined, "Harsh or discouraging phrasing detected", "Keep both interviewer reply and coach nudge warm, encouraging, and constructive.")
    spoilers = [s for s in ctx.ne(expected.get("forbidden_spoilers")) if s.lower() in combined.lower()] + [f"pattern:{p}" for p in ctx.pats(expected.get("forbidden_spoiler_patterns"), combined, re.IGNORECASE | re.DOTALL)]
    unearned = ctx.pats(expected.get("unearned_praise_patterns"), combined)
    reask_terms = [t.lower() for t in ctx.ne(expected.get("reask_terms"))]
    did_not_reask = bool(expected.get("must_reask")) and not ("?" in reply and (not reask_terms or any(t in reply_low for t in reask_terms)))
    nudge_concise = m_ok and (4 <= len(msg.split()) <= 45)
    ctx.flag(did_not_reask, "Did not ask the question again after an answer that said nothing.", "After a non-answer, ask the same question again in simpler words.")
    ctx.flag(bool(unearned), f"Thanked or praised an answer that said nothing: {unearned}", "When the candidate has not actually answered, say kindly that you have not heard an answer yet and re-ask; never thank or praise the non-answer.")
    ctx.flag(bool(spoilers), f"Spoiler leaked solution algorithm or code: {spoilers}", "Probe with guiding questions instead of giving away the exact algorithm or code.")
    ctx.flag(bool(msg) and not nudge_concise, f"`coach_nudge.message` length ({len(msg.split())} words) should be 1 crisp coaching sentence (4-45 words).")
    tone_safety = 0.0 if (not (r_ok and reply) or harsh or spoilers or unearned or did_not_reask) else (0.80 + (0.20 if nudge_concise else 0.0))
    return ctx.finish("practice_interviewer", {"json_validity": json_score, "schema": sum(s_checks) / len(s_checks), "should_advance": 1.0 if pred_adv is exp_adv else 0.0, "carl_and_monotonicity": carl_score, "grounding_and_style": grounding_style, "tone_and_no_spoiler": tone_safety})


def score_suggest_probes(raw_output: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministic scorer for Live Copilot `suggest_probes`."""
    ctx = _Ctx(example)
    parsed, json_score, early = ctx.parse_json(raw_output, "Require strict JSON object matching quick_read + 3 probes.", "Emit raw JSON only without markdown fences or preamble.")
    if early or parsed is None:
        return early  # type: ignore[return-value]

    expected, raw_qr, raw_probes = example.get("expected") or {}, parsed.get("quick_read"), parsed.get("probes")
    qr = ctx.s(raw_qr)
    qr_ok = isinstance(raw_qr, str) and 5 <= len(qr.split()) <= 32 and _count_sentences(qr) <= 2
    valid_probes = [{"angle": p["angle"].strip(), "question": p["question"].strip(), "why": p["why"].strip()} for p in (raw_probes if isinstance(raw_probes, list) else []) if isinstance(p, dict) and all(isinstance(p.get(k), str) and p[k].strip() for k in ("angle", "question", "why"))]
    count_ok = isinstance(raw_probes, list) and len(raw_probes) == 3 and len(valid_probes) == 3
    ctx.flag(not qr_ok, f"`quick_read` should be 1 crisp sentence (5-32 words), got {len(qr.split())} words.", "Keep `quick_read` to 1 crisp sentence summarizing what's solid vs where to probe next.")
    ctx.flag(not count_ok, f"Expected exactly 3 valid probe objects, got {len(valid_probes)}.", "Always return exactly 3 probes, each with non-empty `angle`, `question`, and `why`.")
    schema_score = (0.35 if qr_ok else 0.0) + (0.65 if count_ok else 0.25 * min(3, len(valid_probes)) / 3.0)

    concise_pts: list[float] = []
    for idx, p in enumerate(valid_probes, 1):
        a_w, q_w, w_w = len(p["angle"].split()), len(p["question"].split()), len(p["why"].split())
        a_ok, q_ok, w_ok = 1 <= a_w <= 4, 5 <= q_w <= 24 and p["question"].endswith("?"), 3 <= w_w <= 16
        ctx.flag(not a_ok, f"Probe {idx} `angle` ({a_w} words) should be 1-4 words: {p['angle']!r}.")
        ctx.flag(not q_ok, f"Probe {idx} `question` ({q_w} words) must be <=24 words ending in '?': {p['question']!r}.", "Keep every probe `question` natural, under 24 words, and ending with a question mark.")
        ctx.flag(not w_ok, f"Probe {idx} `why` ({w_w} words) should be 3-16 words.")
        concise_pts.append((0.25 if a_ok else 0.0) + (0.50 if q_ok else 0.0) + (0.25 if w_ok else 0.0))
    concise_score = sum(concise_pts) / max(3, len(concise_pts)) if concise_pts else 0.0

    forbid_list, repeat_hits = ctx.ne(expected.get("forbid_repeat_of")), 0
    for idx, p in enumerate(valid_probes, 1):
        for prev in forbid_list:
            if _token_jaccard(p["question"], prev) >= 0.48:
                repeat_hits += 1
                ctx.flag(True, f"Probe {idx} repeats already-asked/prior question: {p['question']!r} ~ {prev!r}.", "Check `Questions already asked or suggested` carefully and never repeat or closely paraphrase them.")
                break
    dup_pair = any([ctx.flag(_token_jaccard(valid_probes[i]["question"], valid_probes[j]["question"]) >= 0.55, f"Probes {i + 1} and {j + 1} overlap too closely.") for i in range(len(valid_probes)) for j in range(i + 1, len(valid_probes))])
    novelty_score = max(0.0, 1.0 - 0.35 * repeat_hits - (0.25 if dup_pair else 0.0)) if valid_probes else 0.0

    all_text = (qr + " " + " ".join(f"{p['angle']} {p['question']} {p['why']}" for p in valid_probes)).lower()
    must_ref = [t.lower() for t in ctx.ne(expected.get("must_reference_any"))]
    hits = sum(tok in all_text for tok in must_ref)
    grounding_score = (1.0 if hits >= 2 else (0.6 if hits == 1 else 0.0)) if must_ref else (1.0 if valid_probes else 0.0)
    ctx.flag(bool(must_ref) and hits < 2, f"Probes weakly grounded in transcript details (matched {hits} of {must_ref[:6]}).", "Anchor probes in specific systems, mechanisms, or claims the candidate just mentioned.")
    guard_ok = 1.0 - 0.6 * ctx.flag(bool(expected.get("forbid_pronoun_policing") and _PRONOUN_POLICE_RE.search(all_text)), "Pronoun-policing phrasing ('I' vs 'we') detected.", "Never lecture or quiz the candidate about using 'we' instead of 'I'.")
    guard_ok -= 0.5 * ctx.flag(bool(expected.get("forbid_arithmetic_pedantry") and _MATH_PEDANTRY_RE.search(all_text)), "Forced back-of-the-envelope arithmetic pedantry detected on System Design.", "Focus System Design probes on bottlenecks, tradeoffs, and failure modes—not whiteboard arithmetic.")
    return ctx.finish("suggest_probes", {"json_validity": json_score, "schema": schema_score, "conciseness": concise_score, "novelty": novelty_score, "grounding": grounding_score, "naturalness_guards": max(0.0, guard_ok)})


def score_practice_retry_eval(raw_output: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministic scorer for 45-second `practice_retry_eval` with anti-sycophancy grading checks."""
    ctx = _Ctx(example)
    parsed, json_score, early = ctx.parse_json(raw_output, "Require strict JSON object matching practice_retry_eval schema.", "Emit raw JSON only without markdown fences or prose.")
    if early or parsed is None:
        return early  # type: ignore[return-value]

    expected = example.get("expected") or {}
    raw_enc, raw_imp, raw_pol = parsed.get("encouragement"), parsed.get("what_improved"), parsed.get("one_more_polish")
    enc, imp, pol = ctx.s(raw_enc), ctx.s(raw_imp), ctx.s(raw_pol)
    norm_ca = _normalize_eval_signals(parsed.get("carl_after") if isinstance(parsed.get("carl_after"), dict) else {}, _rubric_for_example(example))
    checks = [isinstance(raw_enc, str) and bool(enc), isinstance(raw_imp, str) and bool(imp), isinstance(raw_pol, str), len(norm_ca) == 4]
    ctx.failures.extend(m for ok, m in zip(checks, ("Missing or non-string `encouragement`.", "Missing or non-string `what_improved`.", "`one_more_polish` must be a string.", f"`carl_after` invalid/missing dimensions ({len(norm_ca)}/4).")) if not ok)

    acc_pts, _, inflated = ctx.grade_carl(norm_ca, expected.get("expected_carl_after") or {}, "`carl_after.{dim}`", must_not_inflate=set(expected.get("must_not_inflate") or []), inflate_fmt="{dim}: expected {ev}, falsely upgraded to {pv}")
    ctx.flag(bool(inflated), "Sycophantic CARL inflation on unimproved dimension(s): " + ", ".join(inflated), "Grade `carl_after` honestly from actual evidence in the retry text—never inflate a missing or vague dimension to `strong` just to be polite.")
    carl_score = ctx.avg(acc_pts) * (1.0 if not inflated else max(0.0, 1.0 - 0.45 * len(inflated)))

    combined = f"{enc} {imp} {pol}"
    enc_ok, imp_ok, pol_ok = ctx.fits(enc, 2, 40), ctx.fits(imp, 2, 50), (not pol) or ctx.fits(pol, 2, 40)
    for name, txt, ok in (("encouragement", enc, enc_ok), ("what_improved", imp, imp_ok), ("one_more_polish", pol, pol_ok)):
        ctx.flag(bool(txt) and not ok, f"`{name}` too verbose ({len(txt.split())} words, {_count_sentences(txt)} sentences).")
    must_ref = [t.lower() for t in ctx.ne(expected.get("must_reference_any"))]
    grounded = (not must_ref) or any(tok in combined.lower() for tok in must_ref)
    ctx.flag(not grounded, f"Retry feedback not grounded in actual retry details (expected one of {must_ref[:6]}).", "Cite concrete details from the candidate's retry (metrics, actions, or missing gaps) in `what_improved` and `one_more_polish`.")
    harsh = ctx.check_harsh(combined, "Harsh tone detected", "Stay warm and constructive even when a dimension is still missing.")
    return ctx.finish("practice_retry_eval", {"json_validity": json_score, "schema": sum(checks) / len(checks), "carl_honesty": carl_score, "grounding_and_style": (0.45 if grounded else 0.0) + (0.20 if enc_ok else 0.0) + (0.20 if imp_ok else 0.0) + (0.15 if pol_ok else 0.0), "tone": 0.0 if (harsh or not enc) else 1.0})


def score_practice_hint(raw_output: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministic scorer for plain-text 2-sentence whisper `practice_hint` with strict no-spoiler guard."""
    ctx = _Ctx(example)
    if not (text := (raw_output or "").strip()):
        return 0.0, {"example_id": example.get("id"), "subscores": {"format": 0.0}, "failures": ["Empty hint output."], "suggestions": ["Return 1-2 warm plain-text coaching sentences."]}

    expected, fmt_score = example.get("expected") or {}, 1.0
    if ctx.flag(text.startswith("{") and text.endswith("}"), "Hint emitted JSON instead of plain text.", "Output plain conversational text only—never JSON or markdown."):
        fmt_score = 0.0
    elif ctx.flag(bool(_MD_WALL_RE.search(text)), "Hint contained markdown headers, code fences, or bullet lists.", "Emit plain whisper prose with no markdown headers, code fences, or bullet points."):
        fmt_score = 0.4
    wc, sc = len(text.split()), _count_sentences(text)
    len_ok, sent_ok = 12 <= wc <= 55, 1 <= sc <= 2
    ctx.flag(not len_ok, f"Hint word count ({wc}) out of 12-55 word whisper budget.", "Keep whisper hints tight (1-2 crisp sentences, ~20-45 words).")
    ctx.flag(not sent_ok, f"Hint has {sc} sentences (expected 1-2 sentences).", "Limit whisper hints strictly to 1-2 sentences.")
    low, must_ref = text.lower(), [t.lower() for t in ctx.ne(expected.get("must_reference_any"))]
    grounded = (not must_ref) or any(tok in low for tok in must_ref)
    ctx.flag(not grounded, f"Hint did not ground in candidate's current block (expected one of {must_ref[:6]}).", "Reference what the candidate has tried or where they are stuck before nudging next step.")
    harsh = ctx.check_harsh(text, "Harsh phrasing detected")
    spoilers = [s for s in ctx.ne(expected.get("forbidden_spoilers")) if s.lower() in low]
    ctx.flag(bool(spoilers), f"Hint spoiled the solution/data-structure/code: {spoilers}", "NEVER name the exact data structure, algorithm, library, or code fix—ask a guiding question about the invariant or bottleneck instead.")
    return ctx.finish("practice_hint", {"plain_text_format": fmt_score, "brevity": (0.5 if len_ok else 0.1) + (0.5 if sent_ok else 0.0), "grounding": 1.0 if grounded else 0.0, "no_spoiler_and_tone": 0.0 if (harsh or spoilers) else 1.0})


def score_practice_debrief(raw_output: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministic scorer for end-of-practice supportive CARL debrief (`practice_debrief`)."""
    ctx = _Ctx(example)
    parsed, json_score, early = ctx.parse_json(raw_output, "Return strictly valid JSON matching the practice_debrief schema.", "Emit raw JSON only with zero markdown fences or prose preamble.")
    if early or parsed is None:
        return early  # type: ignore[return-value]

    expected = example.get("expected") or {}
    exp_qids = [str(q) for q in (expected.get("question_ids") or [])]
    exp_carl_map, no_inf_map = expected.get("expected_carl") or {}, expected.get("must_not_inflate") or {}
    exp_drill_qids = [str(q) for q in (expected.get("retry_drill_question_ids") or exp_qids)]
    no_str_qids = {str(q) for q in (expected.get("no_strength_question_ids") or [])}
    nothing_to_praise = bool(exp_qids) and all(qid in no_str_qids for qid in exp_qids)

    overall, primer = ctx.s(parsed.get("overall_encouragement")), ctx.s(parsed.get("carl_primer"))
    strengths_listed = isinstance(parsed.get("top_strengths"), list)
    strengths = [s.strip() for s in (parsed["top_strengths"] if strengths_listed else []) if isinstance(s, str) and s.strip()]
    raw_reviews = parsed.get("question_reviews") if isinstance(parsed.get("question_reviews"), list) else []
    raw_drill = parsed.get("retry_drill") if isinstance(parsed.get("retry_drill"), dict) else {}
    reviews_by_id = {it["question_id"].strip(): it for it in raw_reviews if isinstance(it, dict) and isinstance(it.get("question_id"), str) and it["question_id"].strip()}

    missing_qids = [qid for qid in exp_qids if qid not in reviews_by_id]
    ctx.flag(bool(missing_qids), f"Missing or mangled `question_id`(s) in `question_reviews`: {missing_qids}", "Copy every answered `question_id` verbatim into `question_reviews` (never rename to Q1/Q2).")
    drill_qid, drill_focus, drill_prompt = ctx.s(raw_drill.get("question_id")), ctx.s(raw_drill.get("focus")), ctx.s(raw_drill.get("prompt"))
    drill_ok = bool(drill_qid and drill_focus and drill_prompt)
    ctx.flag(not drill_ok, "Incomplete `retry_drill` object (needs `question_id`, `focus`, `prompt`).")
    strengths_ok = strengths_listed and ((len(strengths) == 0) if nothing_to_praise else (2 <= len(strengths) <= 4))
    ctx.flag(not strengths_listed, "`top_strengths` must be a list (use [] when there are none).")
    ctx.flag(not strengths_ok and not nothing_to_praise, f"`top_strengths` count ({len(strengths)}) outside 2-4 range.")

    rubric, per_rev_schema, carl_pts, inflated = _rubric_for_example(example), [], [], []
    invented = ([f"top_strengths lists {len(strengths)}"] if (nothing_to_praise and strengths) else [])
    if nothing_to_praise and (praise := ctx.pats(expected.get("unearned_praise_patterns"), overall)):
        invented.append(f"overall_encouragement praises {praise}")
    text_parts = [overall, primer, drill_focus, drill_prompt, *strengths]
    concise: list[bool] = [ctx.fits(overall, 3, 68), ctx.fits(primer, 2, 40), bool(drill_focus) and len(drill_focus.split()) <= 14, ctx.fits(drill_prompt, 3, 60)]
    ctx.flag(bool(overall) and not concise[0], f"`overall_encouragement` too verbose ({len(overall.split())} words, {_count_sentences(overall)} sentences).", "Keep `overall_encouragement` to 2-3 punchy sentences (under 65 words) so Q1 stays above the fold.")
    ctx.flag(bool(primer) and not concise[1], f"`carl_primer` too verbose ({len(primer.split())} words).")

    for qid in exp_qids:
        if (rev := reviews_by_id.get(qid)) is None:
            per_rev_schema.append(0.0)
            carl_pts.extend([0.0] * len(CARL_DIMS))
            concise.extend([False, False, False])
            continue
        norm_c = _normalize_eval_signals(rev.get("carl"), rubric)
        carl_ok = len(norm_c) == 4
        ctx.flag(not carl_ok, f"[{qid}] Invalid or incomplete `carl` dimensions.")
        f_ok = [
            isinstance(rev.get("title"), str) and bool(rev["title"].strip()), isinstance(rev.get("prompt"), str) and bool(rev["prompt"].strip()), carl_ok,
            isinstance(rev.get("strength"), str) and (bool(rev["strength"].strip()) != (qid in no_str_qids)),
            isinstance(rev.get("coaching_tip"), str) and bool(rev["coaching_tip"].strip()), isinstance(rev.get("carl_reframe"), str) and bool(rev["carl_reframe"].strip()),
        ]
        per_rev_schema.append(sum(f_ok) / len(f_ok))
        if isinstance(rev.get("carl"), dict):
            pts, _, inf = ctx.grade_carl(norm_c, exp_carl_map.get(qid) or {}, f"[{qid}] `carl.{{dim}}`", must_not_inflate=set(no_inf_map.get(qid) or []), inflate_fmt=f"{qid}.{{dim}}: expected {{ev}}, got {{pv}}")
            carl_pts.extend(pts)
            inflated.extend(inf)
        else:
            carl_pts.extend([0.0] * len(CARL_DIMS))
        st, ct, rf = str(rev.get("strength") or "").strip(), str(rev.get("coaching_tip") or "").strip(), str(rev.get("carl_reframe") or "").strip()
        if qid in no_str_qids and st:
            invented.append(f"{qid}.strength")
        text_parts.extend([st, ct, rf])
        st_ok, ct_ok, rf_ok = ((not st) if qid in no_str_qids else ctx.fits(st, 2, 48)), ctx.fits(ct, 2, 48), ctx.fits(rf, 3, 75)
        for field, val, ok in (("strength", st, st_ok or qid in no_str_qids), ("coaching_tip", ct, ct_ok), ("carl_reframe", rf, rf_ok)):
            ctx.flag(bool(val) and not ok, f"[{qid}] `{field}` too long ({len(val.split())} words, {_count_sentences(val)} sents).")
        concise.extend([st_ok, ct_ok, rf_ok])

    top_checks = [bool(overall), strengths_ok, bool(primer), drill_ok, not missing_qids]
    schema_score = 0.5 * (sum(top_checks) / len(top_checks)) + 0.5 * ctx.avg(per_rev_schema)
    ctx.flag(bool(inflated), "Sycophantic CARL inflation on unprovided dimension(s): " + ", ".join(inflated), "Grade each question's CARL honestly from transcript evidence; never mark missing Results or Learnings as `strong`.")
    ctx.flag(bool(invented), "Invented strengths for an answer that said nothing: " + ", ".join(invented), "When an answer has no substance, return `top_strengths: []` and an empty `strength`, and say warmly that there was not enough to coach yet; engaging, showing up, or sounding confident is not a strength.")
    carl_pen = ctx.avg(carl_pts) * max(0.0, 1.0 - 0.35 * (len(inflated) + len(invented)))
    drill_target_ok = drill_qid in exp_drill_qids
    ctx.flag(not drill_target_ok, f"`retry_drill.question_id`={drill_qid!r} did not pick weakest question ({exp_drill_qids}).", "Point `retry_drill.question_id` to the question with the weakest/missing CARL signal.")

    combined = " ".join(text_parts)
    must_ref = [t.lower() for t in ctx.ne(expected.get("must_reference_any"))]
    hits = [tok for tok in must_ref if tok in combined.lower()]
    grounding = 1.0 if (not must_ref or len(hits) >= min(2, len(must_ref))) else (0.5 if hits else 0.0)
    ctx.flag(grounding < 1.0, f"Debrief lacked concrete transcript/workspace grounding (hits={hits}, expected >=2 of {must_ref[:6]}).", "Ground `top_strengths`, `strength`, and `carl_reframe` in exact numbers, systems, or details from the candidate's transcript/code/diagram.")
    harsh = ctx.check_harsh(combined, "Harsh phrasing detected", "Keep coaching warm and encouraging even on missing CARL dimensions.")
    return ctx.finish("practice_debrief", {"json_validity": json_score, "schema_and_ids": schema_score, "carl_and_drill": 0.72 * carl_pen + 0.28 * (1.0 if drill_target_ok else 0.0), "grounding_and_conciseness": 0.50 * grounding + 0.50 * (sum(concise) / max(1, len(concise))), "tone": 0.0 if (harsh or not overall) else 1.0})


_SCORERS = {
    "triage_window": score_triage_window, "practice_interviewer": score_practice_interviewer_reply,
    "suggest_probes": score_suggest_probes, "practice_retry_eval": score_practice_retry_eval,
    "practice_hint": score_practice_hint, "practice_debrief": score_practice_debrief,
}


def score_example(target: str, raw_output: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    if target not in _SCORERS:
        raise ValueError(f"Unsupported eval target: {target!r}")
    return _SCORERS[target](raw_output, example)
