"""Pure canonical multi-turn conversation builder for Practice Studio."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, create_model

from .prompts import practice_reply_rubric_args, practice_tone_instruction, render_prompt

if TYPE_CHECKING:
    from .practice import PracticeSession

PRACTICE_CONVERSATION_VERSION = 2
MAX_PRACTICE_CONVERSATION_CHARS, MAX_DESIGN_NOTES_CHARS = 120_000, 16_000
MAX_DESIGN_NOTES_PROMPT_CHARS, MAX_QUESTION_PLAN_CHARS = 3_000, 24_000
_SEED_HISTORY_TARGET_CHARS = MAX_PRACTICE_CONVERSATION_CHARS // 2
_ROLE_NOTE_PREFIX = {
    "interviewer": "- Interviewer message shown to candidate: ",
    "coach": "- Coach hint shown to candidate: ",
    "candidate": "- Prior candidate message: ",
}
_WS_SPECS = (
    ("diagram_summary", 2500, "LIVE SYSTEM DESIGN DIAGRAM STATE"),
    ("design_notes", MAX_DESIGN_NOTES_CHARS, "LIVE SYSTEM DESIGN NOTES (API / SCHEMA / MATH)"),
    ("code", 3000, "LIVE CODING WORKSPACE"),
    ("test_output", 1200, "LATEST TEST RUN OUTPUT"),
)
_SIGNAL_GRADES_RE = re.compile(r'"carl_signals"\s*:\s*\{[^{}]*\}')
_EARNED_GRADE_RE = re.compile(r'"(?:strong|partial)"')

PracticeConversationMessage = create_model(
    "PracticeConversationMessage", __module__=__name__, role=(Literal["user", "assistant"], ...), content=(str, ...)
)
PracticeConversation = create_model(
    "PracticeConversation", __module__=__name__, version=(int, 1), system=(str, ""),
    messages=(list[PracticeConversationMessage], Field(default_factory=list)),
    last_workspace=(dict[str, str], Field(default_factory=dict)), last_synced_turn_count=(int, 0),
)

def practice_max_followups(interview_type: str) -> int:
    return {"system_design": 12, "coding": 3}.get(interview_type, 2)

def bounded_head_tail(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return "" if max_chars <= 0 else text
    marker = "\n[... middle omitted ...]\n"
    if max_chars <= len(marker) + 4:
        return text[:max_chars]
    usable = max_chars - len(marker)
    head = max(1, int(usable * 0.35))
    return text[:head].rstrip() + marker + text[-max(1, usable - head) :].lstrip()

def format_bounded_list(
    items: list[Any], *, max_items: int = 8, max_item_chars: int = 240, max_total_chars: int = 1_600
) -> str:
    cleaned, used = [], 0
    for raw in items[:max_items]:
        if not (item := " ".join(str(raw or "").split()).strip()):
            continue
        cap = max_item_chars if cleaned else min(max_item_chars, max_total_chars)
        item = item if len(item) <= cap else item[: max(1, cap - 1)].rstrip() + "…"
        if cleaned and used + len(item) + 3 > max_total_chars:
            break
        used += len(item) + (3 if cleaned else 0)
        cleaned.append(item)
    omitted = max(0, sum(bool(str(x or "").strip()) for x in items) - len(cleaned))
    return "" if not cleaned else "; ".join(cleaned) + (f" (+{omitted} more)" if omitted > 0 else "")

def _format_notes_delta(prev_notes: str, curr_notes: str, max_chars: int = MAX_DESIGN_NOTES_PROMPT_CHARS) -> str:
    if len(curr_notes) <= max_chars or not prev_notes:
        return curr_notes if len(curr_notes) <= max_chars else bounded_head_tail(curr_notes, max_chars)
    n = min(len(prev_notes), len(curr_notes))
    pre = next((i for i in range(n) if prev_notes[i] != curr_notes[i]), n)
    suf = next((i for i in range(n - pre) if prev_notes[-1 - i] != curr_notes[-1 - i]), n - pre)
    es, ee = pre, len(curr_notes) - suf
    hm, tm = "[... earlier notes omitted ...]\n", "\n[... later notes omitted ...]"
    budget = max_chars - len(hm) - len(tm)
    if (elen := max(0, ee - es)) >= budget:
        ws, we, body = es, ee, bounded_head_tail(curr_notes[es:ee], budget)
    else:
        we = min(len(curr_notes), max(0, es - (budget - elen) // 2) + budget)
        ws, body = (ws := max(0, we - budget)), curr_notes[ws:we]
    return ((hm if ws > 0 else "") + body + (tm if we < len(curr_notes) else ""))[:max_chars]

def _build_intervening_notes(session: PracticeSession, start_idx: int) -> list[str]:
    return [f"{p}{t.text}" for t in session.turns[start_idx:] if not t.is_retry and (p := _ROLE_NOTE_PREFIX.get(t.role))]

def _build_intervening_notes_budgeted(session: PracticeSession, start_idx: int, *, max_chars: int) -> list[str]:
    raw = _build_intervening_notes(session, start_idx)
    marker = "- (... earlier interview turns omitted to stay within context budget ...)"
    if not raw or max_chars <= 0 or sum(len(n) + 1 for n in raw) <= max_chars:
        return [marker] if raw and max_chars <= 0 else raw
    kept, used, budget = [], 0, max(0, max_chars - len(marker) - 2)
    for note in reversed(raw):
        clip = note[: max(80, budget)] if not kept and len(note) + 1 > budget else note
        if kept and used + len(clip) + 1 > budget:
            break
        kept.append(clip)
        used += len(clip) + 1
        if len(kept) == 1 and len(note) + 1 > budget:
            break
    return [marker, *reversed(kept)]

def build_workspace_snapshot(workspace_context: dict[str, Any] | None) -> dict[str, str]:
    if not isinstance(workspace_context, dict):
        return {}
    out = {k: v[:lim] for k, lim, _ in _WS_SPECS if (v := str(workspace_context.get(k) or "").strip())}
    if "code" in out:
        out["language"] = str(workspace_context.get("language") or "code").strip()[:40] or "code"
    return out

def _format_workspace_delta(prev: dict[str, str], curr: dict[str, str]) -> str:
    parts: list[str] = []
    for key, _, header in _WS_SPECS:
        if curr.get(key) == prev.get(key) and (key != "code" or curr.get("language") == prev.get("language")):
            continue
        if val := curr.get(key):
            if key == "design_notes":
                val = _format_notes_delta(prev.get("design_notes", ""), val)
            elif key == "code":
                header, val = f"{header} ({curr.get('language') or 'code'})", f"```\n{val}\n```"
            parts.append(f"{header}:\n{val}")
        elif prev.get(key):
            parts.append(f"{header}:\n(cleared)")
    return "\n\n".join(parts)

def build_practice_session_system_prompt(session: PracticeSession) -> str:
    rubric = session.config.rubric
    return render_prompt(
        "practice_interviewer_reply", interview_type_label=session.config.interview_type.replace("_", " "),
        role_title=session.role_title, target_level=session.config.target_level,
        tone_instruction=practice_tone_instruction(session.config.coach_style),
        **practice_reply_rubric_args(rubric.grader, rubric.signal_keys, coached=rubric.coached),
    )

def _format_question_plan(session: PracticeSession) -> str:
    lines = ["SESSION INTERVIEW PLAN (fixed for the full interview):", *([f"Company: {session.company[:160]}"] if session.company else [])]
    for idx, q in enumerate(session.questions, 1):
        focus = (q.carl_focus or format_bounded_list(q.core_requirements, max_item_chars=200, max_total_chars=1_000)).strip()[:1_000]
        lines.extend([
            f"Q{idx} [{q.id}] {(q.title or q.competency or 'Question').strip()[:160]}",
            f"  Prompt: {str(q.prompt or '').strip()[:2_000]}",
            *([f"  {session.config.rubric.focus_label}: {focus}"] if focus else []),
            *([f"  Depth expected at {session.config.target_level} level: {str(q.level_bar).strip()[:600]}"] if q.level_bar else []),
            *(f"  {lbl}: {r}" for attr, lbl in (("deep_dives", "Deep-dive bottlenecks & failure modes to probe"), ("follow_ups", "Suggested follow-up angles")) if (r := format_bounded_list(getattr(q, attr)))),
        ])
    return "\n".join(lines)[:MAX_QUESTION_PLAN_CHARS]

def build_practice_turn_messages(
    session: PracticeSession, *, current_question: dict[str, Any], next_question: dict[str, Any] | None,
    candidate_answer: str, follow_up_count: int, max_followups: int, workspace_context: dict[str, Any] | None = None,
) -> tuple[list[dict[str, str]], str, dict[str, str], str, bool]:
    curr_ws, conv = build_workspace_snapshot(workspace_context), session.llm_conversation
    expected_sys = build_practice_session_system_prompt(session)
    total = len(conv.system) + sum(len(m.content) for m in conv.messages) if conv else 0
    stale = conv is not None and conv.version < PRACTICE_CONVERSATION_VERSION and session.config.interview_type in ("system_design", "coding")
    needs_seed = conv is None or not conv.system or stale or conv.system != expected_sys or total > MAX_PRACTICE_CONVERSATION_CHARS
    next_note = (
        f"Next planned question (ONLY introduce if should_advance=true): [{next_question.get('id', 'next')}] {next_question.get('prompt')}"
        if next_question else f"This is the FINAL question of the interview. If should_advance=true, wrap up warmly and invite them to view their {session.config.rubric.debrief_name}."
    )
    pacing = (
        f"(system design: keep should_advance=false while clarifying requirements, sketching the baseline architecture, "
        f"or exploring deep dives; advance only after requirements, baseline design, and 2-3 concrete bottlenecks/failure modes are covered OR after {max_followups} turns)."
        if session.config.interview_type == "system_design"
        else f"(advance once you've asked {max_followups} follow-ups OR they've already given strong complete signal)."
    )
    q_block = (
        f"ACTIVE QUESTION: [{current_question.get('id') or 'current'}] {current_question.get('title') or ''}\n"
        f"Prompt: {current_question.get('prompt')}\nFollow-ups already asked on this question: {follow_up_count} {pacing}\n{next_note}"
    )

    def _dir(notes: list[str], delta: str) -> str:
        return "\n\n".join([
            *(["SESSION EVENTS SINCE LAST TURN:\n" + "\n".join(notes)] if notes else []),
            q_block, *([delta] if delta else []), f"Candidate's latest answer:\n{candidate_answer}",
        ])

    if not needs_seed and conv is not None:
        uc = _dir(_build_intervening_notes(session, conv.last_synced_turn_count), _format_workspace_delta(conv.last_workspace, curr_ws))
        if total + len(uc) <= MAX_PRACTICE_CONVERSATION_CHARS:
            hist = [{"role": m.role, "content": m.content} for m in conv.messages]
            return [{"role": "system", "content": conv.system}, *hist, {"role": "user", "content": uc}], uc, curr_ws, conv.system, False
    plan, delta = _format_question_plan(session), _format_workspace_delta({}, curr_ws)
    budget = max(0, _SEED_HISTORY_TARGET_CHARS - (len(expected_sys) + len(plan) + len(_dir([], delta)) + 64))
    uc = f"{plan}\n\n{_dir(_build_intervening_notes_budgeted(session, 0, max_chars=budget), delta)}"
    return [{"role": "system", "content": expected_sys}, {"role": "user", "content": uc}], uc, curr_ws, expected_sys, True

def _without_signal_grades(assistant_raw: str) -> str:
    return _SIGNAL_GRADES_RE.sub(lambda m: _EARNED_GRADE_RE.sub('"missing"', m.group(0)), assistant_raw)

def commit_practice_conversation_turn(
    session: PracticeSession, *, system_prompt: str, user_content: str, assistant_raw: str,
    workspace_snapshot: dict[str, str], synced_turn_count: int, reset_conversation: bool,
) -> None:
    raw = assistant_raw if session.config.rubric.coached else _without_signal_grades(assistant_raw)
    if reset_conversation or session.llm_conversation is None:
        session.llm_conversation = PracticeConversation(version=PRACTICE_CONVERSATION_VERSION, system=system_prompt)
    conv = session.llm_conversation
    conv.messages.extend([PracticeConversationMessage(role="user", content=user_content), PracticeConversationMessage(role="assistant", content=raw)])
    conv.last_workspace, conv.last_synced_turn_count = dict(workspace_snapshot), synced_turn_count

def messages_prefix_digest(messages: list[dict[str, str]]) -> str:
    rows = [[str(m.get("role", "")), str(m.get("content", ""))] for m in messages]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()

def render_flat_messages(messages: list[dict[str, str]], *, include_system: bool = True, format_rule: str = "") -> str:
    sys_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system" and m.get("content")]
    turns = [m for m in messages if m.get("role") in ("user", "assistant")]
    blocks = ["<INSTRUCTIONS>\n" + "\n\n".join(sys_parts).strip() + "\n</INSTRUCTIONS>"] if include_system and sys_parts else []
    if format_rule:
        blocks.append(format_rule)
    if len(turns) == 1 and turns[0].get("role") == "user":
        blocks.append(f"<INPUT>\n{turns[0].get('content', '')}\n</INPUT>")
    elif len(turns) > 1:
        hist = "\n\n".join(f"--- TURN {i} ({'USER' if m.get('role') == 'user' else 'ASSISTANT'}) ---\n{m.get('content', '')}" for i, m in enumerate(turns[:-1], 1))
        blocks.extend([f"<CONVERSATION_HISTORY>\n{hist}\n</CONVERSATION_HISTORY>", f"<CURRENT_TURN>\n{turns[-1].get('content', '')}\n</CURRENT_TURN>"])
    return "\n\n".join(blocks)
