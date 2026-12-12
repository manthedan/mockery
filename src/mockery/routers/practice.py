"""AI Mock Practice Studio HTTP router."""

from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import asynccontextmanager, suppress
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from ..addons import AddonManager
from ..levels import DEFAULT_LEVEL, normalize_level
from ..models import DEFAULT_PRACTICE_ROLE_TITLE, short_id
from ..practice import PracticeConfig, PracticeQuestionItem, PracticeSession, PracticeTurn, estimate_carl_heuristic
from ..practice_conversation import (
    MAX_DESIGN_NOTES_CHARS,
    build_practice_session_system_prompt,
    commit_practice_conversation_turn,
)
from ..profiles import StaleResumeDocumentError
from ..rubrics import framework_for
from ..state_machines import (
    AsyncJobState,
    InvalidStateTransitionError,
    PracticePhase,
    compute_allowed_practice_events,
    derive_practice_phase,
    serialize_practice_state_machines,
)

MAX_PRACTICE_TURN_CHARS = 16_000
MAX_WORKSPACE_CONTEXT_BYTES = 200_000
MAX_CUSTOM_QUESTION_CHARS = 6_000
PRACTICE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{3,80}$")


class PracticeStartRequest(BaseModel):
    resume_doc_id: str | None = None
    resume_revision: int | None = None
    role_title: str = ""
    company: str = ""
    interview_type: Literal["behavioral", "system_design", "coding", "general"] = "behavioral"
    question_source: Literal["bank_only", "resume_jd_tailored", "mixed"] = "mixed"
    target_level: str = DEFAULT_LEVEL
    coach_style: Literal["supportive", "balanced"] = "supportive"
    live_coach_nudges: bool = True
    voice_enabled: bool = True
    question_count: int = Field(default=4, ge=1, le=8)
    selected_question_id: str | None = None
    custom_question: str = Field(default="", max_length=MAX_CUSTOM_QUESTION_CHARS)
    answer_framework: Literal["carl", "star", "none"] = "carl"


class PracticeTurnRequest(BaseModel):
    text: str
    expected_workspace_revision: int = Field(default=0, ge=0)
    workspace_context: dict[str, Any] | None = None
    expected_question_id: str | None = None


class PracticeHintRequest(BaseModel):
    expected_workspace_revision: int = Field(default=0, ge=0)
    workspace_context: dict[str, Any] | None = None


class PracticeNextRequest(BaseModel):
    expected_question_id: str | None = None


class PracticeWorkspaceUpdateRequest(BaseModel):
    expected_workspace_revision: int = Field(default=0, ge=0)
    workspace_context: dict[str, Any]


class PracticeDebriefRequest(BaseModel):
    final_answer: str | None = None
    expected_question_id: str | None = None
    expected_workspace_revision: int = Field(default=0, ge=0)
    workspace_context: dict[str, Any] | None = None


class PracticeRetryRequest(BaseModel):
    answer_text: str
    question_id: str | None = None
    focus: str = ""


class _ClientDisconnectedError(Exception):
    """Raised when the HTTP client aborts before an LLM operation commits."""


async def _cancel_task(task: asyncio.Task[Any]) -> None:
    if not task.done():
        task.cancel()
        with suppress(BaseException):
            await task


async def _await_with_disconnect(request: Request, coro: Any) -> Any:
    work_task = asyncio.create_task(coro)

    async def _watch() -> bool:
        while not work_task.done():
            try:
                if await request.is_disconnected():
                    return True
            except Exception:
                return False
            await asyncio.sleep(0.1)
        return False

    watch_task = asyncio.create_task(_watch())
    try:
        done, _ = await asyncio.wait({work_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
        if watch_task in done and watch_task.result() is True and not work_task.done():
            await _cancel_task(work_task)
            raise _ClientDisconnectedError()
        result = await work_task
        try:
            disconnected = await request.is_disconnected()
        except Exception:
            disconnected = False
        if disconnected:
            raise _ClientDisconnectedError()
        return result
    finally:
        await _cancel_task(watch_task)
        await _cancel_task(work_task)


def merge_workspace_context(session: PracticeSession, patch: dict[str, Any] | None) -> None:
    if not patch:
        return
    if not isinstance(patch, dict):
        raise ValueError("workspace_context must be a JSON object.")
    if (dg := patch.get("diagram_graph")) is not None:
        if not isinstance(dg, dict):
            raise ValueError("diagram_graph must be a JSON object.")
        for key in ("nodes", "edges"):
            if key in dg and not isinstance(dg[key], list):
                raise ValueError(f"diagram_graph.{key} must be a list.")
    if (notes := patch.get("design_notes")) is not None:
        if not isinstance(notes, str):
            raise ValueError("design_notes must be a string.")
        if len(notes) > MAX_DESIGN_NOTES_CHARS:
            raise ValueError(f"design_notes exceeds maximum length ({MAX_DESIGN_NOTES_CHARS:,} characters).")
    for key in ("code_by_lang", "tests_by_lang"):
        if (m := patch.get(key)) is not None and (not isinstance(m, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in m.items())):
            raise ValueError(f"{key} must be an object mapping language names to strings.")
    merged = {**session.workspace_context, **patch}
    try:
        encoded = json.dumps(merged, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError(f"Workspace context contains invalid text or data: {exc}") from exc
    if len(encoded) > MAX_WORKSPACE_CONTEXT_BYTES:
        raise ValueError("Workspace context exceeds size limit (200 KB).")
    session.workspace_context = merged


def _merge_ws(session: PracticeSession, patch: dict[str, Any] | None, revision: int) -> None:
    previous = session.workspace_context
    try:
        merge_workspace_context(session, patch)
        if previous != session.workspace_context:
            if revision != session.workspace_revision:
                session.workspace_context = previous
                raise HTTPException(409, detail={
                    "code": "workspace_conflict", "workspace_revision": session.workspace_revision,
                    "workspace_context": previous,
                    "message": "Workspace changed elsewhere. Download both versions before reopening the saved session.",
                })
            session.workspace_revision += 1
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc


def serialize_practice_session(runtime: Any, session: PracticeSession) -> dict[str, Any]:
    sm = serialize_practice_state_machines(session, debrief_job=runtime.practice_debrief_jobs.get(session.id, AsyncJobState.IDLE))
    data = session.model_dump()
    data.pop("llm_conversation", None)
    data.update(rubric=session.config.rubric.public_dict(), phase=sm["practice"]["phase"], state_machines=sm)
    return data


async def _safe_close_worker(runtime: Any, session_id: str) -> None:
    if (close_fn := getattr(runtime.llm, "close_session_worker", None)) is not None:
        with suppress(Exception):
            await close_fn(f"practice:{session_id}")


def _conflict(state: str, event: str, allowed: list[str], remediation: str) -> HTTPException:
    return HTTPException(
        409,
        detail=InvalidStateTransitionError(
            machine="practice_phase", current_state=state, event=event, allowed_events=allowed, remediation=remediation
        ).to_dict(),
    )


async def _get_session_or_404(runtime: Any, session_id: str) -> PracticeSession:
    if not PRACTICE_SESSION_ID_RE.match(session_id or ""):
        raise HTTPException(404, detail="Practice session not found.")
    if (sess := await asyncio.to_thread(runtime.practice_store.get, session_id)) is None:
        raise HTTPException(404, detail="Practice session not found.")
    return sess


@asynccontextmanager
async def _locked_practice_event(runtime: Any, session_id: str, event: str):
    if not PRACTICE_SESSION_ID_RE.match(session_id or ""):
        raise HTTPException(404, detail="Practice session not found.")
    if runtime.practice_debrief_jobs.get(session_id) == AsyncJobState.RUNNING:
        raise _conflict(PracticePhase.DEBRIEFING.value, event, [], "Wait for the debrief to finish generating.")
    async with runtime.practice_lock(session_id):
        session = await _get_session_or_404(runtime, session_id)
        phase = derive_practice_phase(session, debrief_job=runtime.practice_debrief_jobs.get(session.id, AsyncJobState.IDLE))
        allowed, blocked = compute_allowed_practice_events(session, phase=phase)
        if event not in allowed:
            raise _conflict(phase.value, event, allowed, blocked.get(event, f"Event '{event}' is not permitted in state '{phase.value}'."))
        yield session, phase


def _validate_answer(raw: str | None, label: str) -> str:
    text = (raw or "").strip()
    if not text:
        raise HTTPException(400, detail=f"{label} cannot be empty.")
    if len(text) > MAX_PRACTICE_TURN_CHARS:
        raise HTTPException(413, detail=f"{label} exceeds maximum allowed length.")
    return text


def build_practice_router(runtime: Any) -> APIRouter:
    router = APIRouter()

    @router.get("/api/practice/sessions")
    async def list_practice_sessions() -> dict[str, Any]:
        return {"sessions": await asyncio.to_thread(runtime.practice_store.list_recent, 25)}

    @router.get("/api/practice/sessions/{session_id}")
    async def get_practice_session(session_id: str) -> dict[str, Any]:
        return {"session": serialize_practice_session(runtime, await _get_session_or_404(runtime, session_id))}

    @router.post("/api/practice/start")
    async def start_practice_session(body: PracticeStartRequest) -> dict[str, Any]:
        if not runtime.addons._modules.get("practice_mode", True):
            raise HTTPException(403, detail="AI Mock Practice is switched off in Settings → Add-Ons.")
        active_jd = runtime.profiles.active_jd()
        role_title = runtime.redactor.strip_contact_details(body.role_title.strip() or (active_jd.title if active_jd else DEFAULT_PRACTICE_ROLE_TITLE))[0]
        company = runtime.redactor.strip_contact_details(body.company.strip() or (active_jd.company if active_jd else ""))[0]
        target_level = normalize_level(body.target_level or (active_jd.target_level if active_jd else "")) or DEFAULT_LEVEL
        jd_text = f"{active_jd.title} {active_jd.company}\n{active_jd.text}" if active_jd else ""
        bank_candidates = [
            q for q in (
                runtime.banks.list_questions(category=body.interview_type, level=target_level, jd_text=jd_text or None)
                or runtime.banks.list_questions(category=body.interview_type, jd_text=jd_text or None)
            ) if not q.get("mine")
        ]
        custom_q, removed = runtime.redactor.strip_contact_details(body.custom_question.strip())
        sel_qid = None if custom_q else (body.selected_question_id.strip() if body.selected_question_id else None)
        if sel_qid:
            picked = runtime.banks.get_question(sel_qid, category=body.interview_type)
            if picked is not None and str(picked.get("category") or "").strip().lower() == body.interview_type:
                if picked.get("mine"):
                    custom_q, removed = runtime.redactor.strip_contact_details(str(picked.get("prompt") or "").strip())
                    sel_qid = None
                else:
                    bank_candidates = [picked] + [q for q in bank_candidates if q.get("id") != picked.get("id")]
            else:
                sel_qid = None
        cfg = PracticeConfig(
            interview_type=body.interview_type, question_source=body.question_source, target_level=target_level,
            coach_style=body.coach_style, live_coach_nudges=body.live_coach_nudges, voice_enabled=body.voice_enabled,
            question_count=body.question_count, selected_question_id=sel_qid,
            answer_framework=framework_for(body.interview_type, body.answer_framework),
        )
        fb_reasons: list[str] = []
        try:
            resume = "" if cfg.question_source == "bank_only" else runtime.profiles.resume_for_llm(
                preview=(body.resume_doc_id, body.resume_revision)
            )
        except StaleResumeDocumentError as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        try:
            planned_raw, opening = await runtime.llm.generate_practice_plan(
                role_title=role_title, company=company, interview_type=cfg.interview_type, target_level=cfg.target_level,
                question_source=cfg.question_source, question_count=cfg.question_count, bank_candidates=bank_candidates,
                redacted_resume=resume, jd_text=jd_text,
                selected_question_id=cfg.selected_question_id, custom_question=custom_q,
                rubric=cfg.rubric, fallback_reasons=fb_reasons,
            )
        except Exception as exc:
            raise HTTPException(503, detail=f"AI interviewer is temporarily unavailable while preparing questions: {exc}") from exc
        questions = [
            PracticeQuestionItem.model_validate({**item, "status": "active" if idx == 0 else "pending"})
            for idx, item in enumerate(planned_raw)
        ] or [
            PracticeQuestionItem(
                source="bank", category=cfg.interview_type, title="Core Experience Walkthrough", competency="Ownership & Impact",
                carl_focus=cfg.rubric.default_focus, status="active",
                prompt=f"Tell me about a challenging project you led that best prepares you for {role_title}.",
            )
        ]
        first_q = questions[0]
        intro = f"{opening.strip()}\n\n{first_q.prompt.strip()}" if opening.strip() else first_q.prompt.strip()
        opening_turn = PracticeTurn(role="interviewer", question_id=first_q.id, text=intro, fallback_reason=fb_reasons[0] if fb_reasons else "")
        session = PracticeSession(
            role_title=role_title, company=company, config=cfg, phase="active",
            questions=questions, current_question_index=0, turns=[opening_turn],
        )
        await asyncio.to_thread(runtime.practice_store.save, session)
        if (prewarm := getattr(runtime.llm, "prewarm_session_worker", None)) is not None:
            prewarm(f"practice:{session.id}", system=build_practice_session_system_prompt(session), expect_json=True)
        return {"session": serialize_practice_session(runtime, session), "opening_turn": opening_turn.model_dump(), "removed_details": removed}

    @router.post("/api/practice/{session_id}/turn")
    async def submit_practice_turn(session_id: str, body: PracticeTurnRequest, request: Request) -> dict[str, Any]:
        answer_text = _validate_answer(body.text, "Answer text")
        async with _locked_practice_event(runtime, session_id, "submit_turn") as (session, phase):
            cur_q = session.current_question()
            if cur_q is None:
                raise _conflict(phase.value, "submit_turn", [], "No active question in this practice session.")
            if body.expected_question_id and body.expected_question_id != cur_q.id:
                allowed, _ = compute_allowed_practice_events(session, phase=phase)
                raise _conflict(phase.value, "submit_turn", allowed, "Active question has already advanced; refresh and answer the current question.")
            _merge_ws(session, body.workspace_context, body.expected_workspace_revision)
            next_idx = session.current_question_index + 1
            next_q = session.questions[next_idx] if next_idx < len(session.questions) else None
            cand_turn = PracticeTurn(role="candidate", question_id=cur_q.id, text=answer_text)
            try:
                reply = await _await_with_disconnect(
                    request,
                    runtime.llm.generate_practice_interviewer_reply(
                        role_title=session.role_title, company=session.company, interview_type=session.config.interview_type,
                        target_level=session.config.target_level, coach_style=session.config.coach_style,
                        current_question=cur_q.model_dump(), next_question=next_q.model_dump() if next_q else None,
                        recent_turns=[t.model_dump() for t in session.turns[-24:]], candidate_answer=answer_text,
                        follow_up_count=cur_q.follow_up_count, existing_carl=dict(cur_q.carl_signals),
                        workspace_context=session.workspace_context or None, cache_key=f"mockery:practice:{session.id}", session=session,
                    ),
                )
            except _ClientDisconnectedError:
                await _safe_close_worker(runtime, session.id)
                raise HTTPException(499, detail="Request cancelled by client.")
            except Exception as exc:
                await _safe_close_worker(runtime, session.id)
                raise HTTPException(503, detail=f"AI interviewer could not reply right now ({type(exc).__name__}).") from exc
            conv_commit, rubric = reply.pop("_conversation_commit", None), session.config.rubric
            if rubric.coached:
                carl = dict(reply.get("carl_signals") or estimate_carl_heuristic(answer_text, cur_q.carl_signals, rubric))
                cur_q.carl_signals, cand_turn.carl_signals = carl, dict(carl)
            cur_q.follow_up_count += 1
            nudge = reply.get("coach_nudge")
            if session.config.live_coach_nudges and isinstance(nudge, dict) and nudge.get("message"):
                session.live_nudge, cand_turn.coach_tip = nudge, str(nudge["message"])
            else:
                session.live_nudge = None
            reply_text, target_qid, modified = str(reply.get("interviewer_reply") or "").strip(), cur_q.id, bool(reply.get("reply_replaced"))
            if bool(reply.get("should_advance", False)):
                cur_q.status = "completed"
                if next_q is not None:
                    session.current_question_index += 1
                    next_q.status, target_qid = "active", next_q.id
                    probe = next_q.prompt.strip()[:36].lower()
                    if probe and probe not in reply_text.lower():
                        reply_text = f"{reply_text}\n\n{next_q.prompt.strip()}" if reply_text else next_q.prompt.strip()
                        modified = True
                else:
                    session.phase = PracticePhase.AWAITING_DEBRIEF.value
            int_turn = PracticeTurn(
                role="interviewer", question_id=target_qid,
                text=reply_text or "Thanks for sharing that — let's keep going.",
                fallback_reason=str(reply.get("fallback_reason") or ""),
            )
            session.turns.extend([cand_turn, int_turn])
            if isinstance(conv_commit, dict):
                commit_practice_conversation_turn(
                    session, system_prompt=str(conv_commit["system_prompt"]), user_content=str(conv_commit["user_content"]),
                    assistant_raw=str(conv_commit["assistant_raw"]), workspace_snapshot=dict(conv_commit["workspace_snapshot"]),
                    synced_turn_count=len(session.turns) - (1 if modified else 0), reset_conversation=bool(conv_commit["reset_conversation"]),
                )
            try:
                await AddonManager._await_uninterruptible(asyncio.to_thread(runtime.practice_store.save, session))
            except Exception:
                await _safe_close_worker(runtime, session.id)
                raise
            if session.phase != PracticePhase.ACTIVE.value:
                await _safe_close_worker(runtime, session.id)
            return {"session": serialize_practice_session(runtime, session), "reply": reply, "interviewer_turn": int_turn.model_dump()}

    @router.post("/api/practice/{session_id}/hint")
    async def request_practice_hint(session_id: str, request: Request, body: PracticeHintRequest | None = None) -> dict[str, Any]:
        async with _locked_practice_event(runtime, session_id, "request_hint") as (session, phase):
            if body and body.workspace_context:
                _merge_ws(session, body.workspace_context, body.expected_workspace_revision)
            if (cur_q := session.current_question()) is None:
                raise _conflict(phase.value, "request_hint", [], "No active question in this practice session.")
            fb_reasons: list[str] = []
            try:
                hint_text = await _await_with_disconnect(
                    request,
                    runtime.llm.generate_practice_hint(
                        interview_type=session.config.interview_type, target_level=session.config.target_level,
                        current_question=cur_q.model_dump(), recent_turns=[t.model_dump() for t in session.turns[-8:]],
                        workspace_context=session.workspace_context or None, rubric=session.config.rubric, fallback_reasons=fb_reasons,
                    ),
                )
            except _ClientDisconnectedError:
                raise HTTPException(499, detail="Hint request cancelled by client.")
            except Exception as exc:
                raise HTTPException(503, detail=f"AI coach could not generate a hint right now: {exc}") from exc
            coach_turn = PracticeTurn(role="coach", question_id=cur_q.id, text=hint_text, fallback_reason=fb_reasons[0] if fb_reasons else "")
            session.turns.append(coach_turn)
            session.live_nudge = {"tone": "tip", "message": hint_text}
            await asyncio.to_thread(runtime.practice_store.save, session)
            return {"session": serialize_practice_session(runtime, session), "hint": hint_text, "coach_turn": coach_turn.model_dump()}

    @router.post("/api/practice/{session_id}/next")
    async def advance_practice_question(session_id: str, body: PracticeNextRequest | None = None) -> dict[str, Any]:
        async with _locked_practice_event(runtime, session_id, "advance_question") as (session, phase):
            cur_q = session.current_question()
            if body and body.expected_question_id and cur_q is not None and body.expected_question_id != cur_q.id:
                allowed, _ = compute_allowed_practice_events(session, phase=phase)
                raise _conflict(phase.value, "advance_question", allowed, "Active question has already advanced; refresh before advancing again.")
            if cur_q is not None:
                cur_q.status = "completed"
            session.live_nudge = None
            if session.current_question_index + 1 < len(session.questions):
                session.current_question_index += 1
                next_q = session.questions[session.current_question_index]
                next_q.status = "active"
                turn = PracticeTurn(role="interviewer", question_id=next_q.id, text=f"Great, let's move on to the next question:\n\n{next_q.prompt.strip()}")
                session.turns.append(turn)
                await asyncio.to_thread(runtime.practice_store.save, session)
                return {"session": serialize_practice_session(runtime, session), "has_more": True, "interviewer_turn": turn.model_dump()}
            session.phase = PracticePhase.AWAITING_DEBRIEF.value
            await asyncio.to_thread(runtime.practice_store.save, session)
            await _safe_close_worker(runtime, session.id)
            return {"session": serialize_practice_session(runtime, session), "has_more": False}

    @router.post("/api/practice/{session_id}/workspace")
    async def update_practice_workspace(session_id: str, body: PracticeWorkspaceUpdateRequest) -> dict[str, Any]:
        async with _locked_practice_event(runtime, session_id, "update_workspace") as (session, _):
            _merge_ws(session, body.workspace_context, body.expected_workspace_revision)
            await asyncio.to_thread(runtime.practice_store.save, session)
            return {"ok": True, "workspace_revision": session.workspace_revision, "workspace_context": session.workspace_context, "state_machines": serialize_practice_state_machines(session)}

    @router.post("/api/practice/{session_id}/debrief")
    async def generate_practice_debrief(session_id: str, body: PracticeDebriefRequest | None = None) -> dict[str, Any]:
        async with _locked_practice_event(runtime, session_id, "generate_debrief") as (session, phase):
            rubric = session.config.rubric
            if session.phase == PracticePhase.COMPLETED.value and session.debrief is not None:
                if body and body.final_answer and body.final_answer.strip():
                    allowed, _ = compute_allowed_practice_events(session, phase=phase)
                    raise _conflict(phase.value, "generate_debrief", allowed, "This practice session was already debriefed in another tab; refresh before continuing.")
                return {"session": serialize_practice_session(runtime, session), "debrief": session.debrief}
            if body and body.workspace_context:
                _merge_ws(session, body.workspace_context, body.expected_workspace_revision)
            if final_answer := ((body.final_answer or "").strip() if body and body.final_answer else ""):
                if len(final_answer) > MAX_PRACTICE_TURN_CHARS:
                    raise HTTPException(413, detail="Final answer exceeds maximum allowed length.")
                cur_q = session.current_question()
                if cur_q is None or (body.expected_question_id and body.expected_question_id != cur_q.id):
                    allowed, _ = compute_allowed_practice_events(session, phase=phase)
                    raise _conflict(phase.value, "generate_debrief", allowed, "Active question changed before your final answer was recorded; refresh and review before ending.")
                sig = estimate_carl_heuristic(final_answer, cur_q.carl_signals, rubric) if rubric.coached else None
                if sig is not None:
                    cur_q.carl_signals = dict(sig)
                session.turns.append(PracticeTurn(role="candidate", question_id=cur_q.id, text=final_answer, carl_signals=sig))
            await _safe_close_worker(runtime, session.id)
            q_snap = [{**q.model_dump(), "status": "completed" if q.status == "active" else q.status} for q in session.questions]
            runtime.practice_debrief_jobs[session.id] = AsyncJobState.RUNNING
            try:
                try:
                    debrief = await runtime.llm.generate_practice_debrief(
                        role_title=session.role_title, company=session.company, interview_type=session.config.interview_type,
                        target_level=session.config.target_level, questions=q_snap, turns=[t.model_dump() for t in session.turns],
                        workspace_context=session.workspace_context or None, rubric=rubric,
                    )
                except Exception as exc:
                    raise HTTPException(503, detail=f"Could not generate coaching debrief right now: {exc}") from exc
                answered_ids = {str(t.question_id) for t in session.turns if t.role == "candidate" and not t.is_retry and t.question_id}
                review_carl: dict[str, dict[str, str]] = {}
                for qr in debrief.get("question_reviews") or []:
                    if isinstance(qr, dict):
                        if not rubric.coached:
                            qr.pop("carl", None)
                        elif qr.get("question_id") and isinstance(qr.get("carl"), dict):
                            qid = str(qr["question_id"])
                            if qid not in review_carl and (not answered_ids or qid in answered_ids):
                                review_carl[qid] = dict(qr["carl"])
                for q in session.questions:
                    q.status = "completed" if q.status == "active" else q.status
                    if rubric.coached and q.id in review_carl:
                        q.carl_signals = review_carl[q.id]
                session.debrief, session.phase, session.live_nudge = debrief, PracticePhase.COMPLETED.value, None
                await AddonManager._await_uninterruptible(asyncio.to_thread(runtime.practice_store.save, session))
            finally:
                runtime.practice_debrief_jobs.pop(session.id, None)
            return {"session": serialize_practice_session(runtime, session), "debrief": debrief}

    @router.post("/api/practice/{session_id}/retry")
    async def submit_practice_retry(session_id: str, body: PracticeRetryRequest, request: Request) -> dict[str, Any]:
        retry_text = _validate_answer(body.answer_text, "Retry answer")
        async with _locked_practice_event(runtime, session_id, "submit_retry") as (session, _):
            rubric = session.config.rubric
            raw_drill = session.debrief.get("retry_drill") if isinstance(session.debrief, dict) else {}
            drill = raw_drill if isinstance(raw_drill, dict) else {}
            if body.question_id is not None and body.question_id.strip():
                target_q = next((q for q in session.questions if q.id == body.question_id.strip()), None)
                if target_q is None:
                    raise HTTPException(400, detail="Unknown question_id for this practice session.")
            else:
                q_id = drill.get("question_id") or (session.questions[0].id if session.questions else None)
                target_q = next((q for q in session.questions if q.id == q_id), None) or (session.questions[0] if session.questions else None)
            focus = body.focus.strip() or str(drill.get("focus") or "Strengthen clarity & impact")
            prompt = str(drill.get("prompt") or (target_q.prompt if target_q else "Re-deliver your sharpest 45-second answer."))
            orig = "\n\n".join(t.text for t in session.turns if t.role == "candidate" and not t.is_retry and (not target_q or t.question_id == target_q.id)) or "No prior answer recorded."
            try:
                feedback = await _await_with_disconnect(
                    request,
                    runtime.llm.evaluate_practice_retry(
                        role_title=session.role_title, target_level=session.config.target_level, drill_focus=focus,
                        drill_prompt=prompt, original_answer=orig, retry_answer=retry_text, rubric=rubric,
                    ),
                )
            except _ClientDisconnectedError:
                raise HTTPException(499, detail="Retry evaluation cancelled by client.")
            except Exception as exc:
                raise HTTPException(503, detail=f"Could not evaluate retry right now: {exc}") from exc
            if not rubric.coached and isinstance(feedback, dict):
                feedback.pop("carl_after", None)
            tqid = target_q.id if target_q else None
            session.turns.append(PracticeTurn(
                role="candidate", question_id=tqid, text=retry_text, is_retry=True,
                carl_signals=feedback.get("carl_after") if rubric.coached and isinstance(feedback.get("carl_after"), dict) else None,
            ))
            session.retry_history.append({
                "id": short_id("retry"), "question_id": tqid, "focus": focus, "prompt": prompt,
                "candidate_answer": retry_text, "feedback": feedback, "timestamp_ms": int(time.time() * 1000),
            })
            await asyncio.to_thread(runtime.practice_store.save, session)
            return {"session": serialize_practice_session(runtime, session), "feedback": feedback}

    @router.get("/api/practice/{session_id}/markdown")
    async def export_practice_markdown(session_id: str) -> PlainTextResponse:
        session = await _get_session_or_404(runtime, session_id)
        safe_id = re.sub(r"[^A-Za-z0-9_\-]", "_", session.id)
        return PlainTextResponse(content=session.to_markdown(), headers={"Content-Disposition": f'attachment; filename="{safe_id}_practice.md"'})

    return router
