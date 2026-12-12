from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .models import InterviewSession, QAGroup
    from .practice import PracticeSession
    from .profiles import CandidateProfileState

_Events = tuple[list[str], dict[str, str]]


class InvalidStateTransitionError(ValueError):
    """Structured state-machine rejection designed for clear UX, DX logs, and AX recovery."""

    def __init__(
        self, *, machine: str, current_state: str, event: str, allowed_events: list[str], remediation: str
    ) -> None:
        super().__init__(f"[{machine}] Cannot apply '{event}' in state '{current_state}'. {remediation}")
        self.machine, self.current_state, self.event = machine, current_state, event
        self.allowed_events, self.remediation = allowed_events, remediation

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "transition_rejected", "machine": self.machine, "state": self.current_state, "event": self.event,
            "allowed_events": self.allowed_events, "remediation": self.remediation, "message": self.remediation,
        }


def _enum(name: str, values: str) -> Any:
    return StrEnum(name, {v.upper(): v for v in values.split()}, module=__name__)

def _fsm(name: str, edges: dict[str, str]) -> tuple[Any, dict[Any, set[Any]]]:
    cls = StrEnum(name, {k.upper(): k for k in edges}, module=__name__)
    return cls, {cls(src): {cls(dst) for dst in dsts.split()} for src, dsts in edges.items()}

def _first(rules: tuple[tuple[bool, Any], ...], default: Any) -> Any:
    return next((val for cond, val in rules if cond), default)

def _partition(rules: Iterable[tuple[str, str | None]]) -> _Events:
    items = list(rules)
    return [e for e, r in items if not r], {e: r for e, r in items if r}

def _collect_ids(items: Any, violations: list[str], empty_fmt: str | None, dup_fmt: str) -> set[str]:
    seen: set[str] = set()
    for idx, item in enumerate(items):
        if empty_fmt and not item.id:
            violations.append(empty_fmt.format(idx=idx))
        elif item.id in seen:
            violations.append(dup_fmt.format(id=item.id))
        seen.add(item.id)
    return seen


VADTurnState, VAD_TURN_TRANSITIONS = _fsm("VADTurnState", {
    "silence": "onset", "onset": "speaking trailing_pause silence",
    "speaking": "trailing_pause silence", "trailing_pause": "speaking silence",
})
ASRModelState, ASR_MODEL_TRANSITIONS = _fsm("ASRModelState", {
    "idle": "loading switching", "loading": "ready error switching",
    "switching": "ready error switching", "ready": "switching", "error": "loading switching",
})
UtteranceState = _enum("UtteranceState", "draft final suppressed_echo")
AsyncJobState = _enum("AsyncJobState", "idle running error")
CardProbeState = _enum(
    "CardProbeState", "empty idle warming ready_cached stale_cached loading revealed revealed_stale"
)
SessionPhase, SESSION_PHASE_TRANSITIONS = _fsm("SessionPhase", {
    "ready": "capturing awaiting_self_rating rated calibrating",
    "capturing": "ready awaiting_self_rating rated calibrated",
    "awaiting_self_rating": "capturing rated calibrating", "rated": "capturing calibrating rated",
    "calibrating": "calibrated rated awaiting_self_rating", "calibrated": "capturing rated calibrating",
})
VALID_CARL_STATUSES: frozenset[str] = frozenset({"missing", "partial", "strong"})
PracticePhase, PRACTICE_PHASE_TRANSITIONS = _fsm("PracticePhase", {
    "active": "active awaiting_debrief debriefing", "awaiting_debrief": "debriefing",
    "debriefing": "completed awaiting_debrief active", "completed": "completed debriefing",
})
AddonPackState, ADDON_PACK_TRANSITIONS = _fsm("AddonPackState", {
    "not_installed": "installing", "installing": "installed error not_installed",
    "installed": "uninstalling", "uninstalling": "not_installed error installed",
    "error": "installing uninstalling", "coming_soon": "",
})
DiarizerEnrollmentState, DIARIZER_ENROLLMENT_TRANSITIONS = _fsm("DiarizerEnrollmentState", {
    "unloaded": "cold_start", "cold_start": "single_speaker manual_calibrated",
    "single_speaker": "two_speakers manual_calibrated cold_start",
    "two_speakers": "manual_calibrated cold_start", "manual_calibrated": "manual_calibrated cold_start",
})
ResumeRedactionState = _enum("ResumeRedactionState", "no_resume redacted_rules_only redacted_rampart")
TTSBackendState = _enum(
    "TTSBackendState",
    "kokoro_ready phonon_ready kokoro_fallback_macos phonon_fallback_macos macos_say browser_fallback",
)


def derive_card_probe_state(
    session: InterviewSession, qa: QAGroup, *, warming_ids: set[str], loading_ids: set[str]
) -> CardProbeState:
    if not (utts := session.utterances_for_card(qa, include_drafts=True)):
        return CardProbeState.EMPTY
    if qa.id in loading_ids:
        return CardProbeState.LOADING
    n, rev = len(utts), sum(u.rev for u in utts)

    def _fresh(r: Any) -> bool:
        return r.based_on_utt_count == n and (r.based_on_rev_sum <= 0 or r.based_on_rev_sum == rev)

    return _first((
        (qa.speculative_cache is not None and _fresh(qa.speculative_cache), CardProbeState.READY_CACHED),
        (qa.id in warming_ids, CardProbeState.WARMING),
        (qa.speculative_cache is not None, CardProbeState.STALE_CACHED),
        (bool(qa.dive_deeper_history) and _fresh(qa.dive_deeper_history[-1]), CardProbeState.REVEALED),
        (bool(qa.dive_deeper_history), CardProbeState.REVEALED_STALE),
    ), CardProbeState.IDLE)

def derive_session_phase(
    session: InterviewSession, *, is_capturing: bool, calibration_job: AsyncJobState
) -> SessionPhase:
    return _first((
        (is_capturing, SessionPhase.CAPTURING), (calibration_job == AsyncJobState.RUNNING, SessionPhase.CALIBRATING),
        (session.calibration_current, SessionPhase.CALIBRATED),
        (session.self_rating is not None, SessionPhase.RATED),
        (bool(session.utterances or session.ended_epoch_ms is not None), SessionPhase.AWAITING_SELF_RATING),
    ), SessionPhase.READY)

def compute_allowed_session_events(
    session: InterviewSession, *, phase: SessionPhase, regroup_job: AsyncJobState
) -> _Events:
    busy = regroup_job == AsyncJobState.RUNNING or phase == SessionPhase.CALIBRATING
    lock_msg = "Card boundaries are locked while regrouping/calibration is running." if busy else None
    cap, cal = phase == SessionPhase.CAPTURING, phase == SessionPhase.CALIBRATING
    start_err = (
        "Live capture is already active." if cap
        else ("Wait for calibration to finish before starting capture." if cal else None)
    )
    load_err = (
        "Stop live capture before opening a saved session." if cap
        else ("Wait for calibration to finish before opening a saved session." if cal else None)
    )
    cal_err = (
        "End recording before generating calibration." if cap else "Calibration is already running." if cal
        else (None if session.utterances else "Record or inject at least one utterance before calibrating.")
    )
    dive_err = None if any(qa.utterance_ids for qa in session.qa_groups) else "No active card with utterances yet."
    card_rules = (
        [("split_card", lock_msg), ("merge_card", lock_msg), ("regroup_cards", "Regrouping is already running.")]
        if busy else [
            *([("merge_card", None)] if len(session.qa_groups) >= 2 else []),
            *([("split_card", None)] if any(len(qa.utterance_ids) >= 2 for qa in session.qa_groups) else []),
            ("regroup_cards", None if len(session.utterances) >= 3 else "Need at least 3 utterances to regroup cards."),
        ]
    )
    return _partition([
        ("configure_session", None), ("new_session", None), ("inject_utterance", None),
        *([("flush_and_end", None), ("set_manual_speaker", None)] if cap else []),
        ("load_historical_session", load_err), ("start_capture", start_err), ("force_new_card", lock_msg),
        *card_rules, ("dive_deeper", dive_err), ("submit_self_rating", None), ("generate_calibration", cal_err),
    ])

def validate_session_invariants(session: InterviewSession) -> list[str]:
    violations = [f"Utterance {u.id} has invalid rev={u.rev} (< 1)" for u in session.utterances if u.rev < 1]
    seen = _collect_ids(session.utterances, violations, None, "Duplicate utterance ID in canonical log: {id}")
    violations += [
        f"Card {qa.id} has non-contiguous index {qa.index} (expected {i})"
        for i, qa in enumerate(session.qa_groups, 1) if qa.index != i
    ]
    assigned: set[str] = set()
    for uid in [*session.warmup_utterance_ids, *(u for qa in session.qa_groups for u in qa.utterance_ids)]:
        if uid not in seen:
            violations.append(f"Dangling utterance reference '{uid}' not present in canonical log")
        if uid in assigned:
            violations.append(f"Utterance '{uid}' is owned by multiple cards/warmup")
        assigned.add(uid)
    if orphaned := seen - assigned:
        violations.append(f"Orphaned utterances missing from both warmup and cards: {sorted(orphaned)}")
    return violations

def derive_practice_phase(
    session: PracticeSession, *, debrief_job: AsyncJobState = AsyncJobState.IDLE
) -> PracticePhase:
    done_qs = (
        session.phase == PracticePhase.AWAITING_DEBRIEF.value or not session.questions
        or session.current_question_index >= len(session.questions)
        or all(q.status == "completed" for q in session.questions)
    )
    return _first((
        (debrief_job == AsyncJobState.RUNNING, PracticePhase.DEBRIEFING),
        (session.debrief is not None or session.phase == PracticePhase.COMPLETED.value, PracticePhase.COMPLETED),
        (done_qs, PracticePhase.AWAITING_DEBRIEF),
    ), PracticePhase.ACTIVE)

def compute_allowed_practice_events(session: PracticeSession, *, phase: PracticePhase) -> _Events:
    evs = ("submit_turn", "request_hint", "advance_question", "update_workspace", "generate_debrief", "submit_retry")
    if phase == PracticePhase.DEBRIEFING:
        return [], dict.fromkeys(evs, "Wait for the debrief to finish generating.")
    retry = "Complete the debrief before submitting a retry drill."
    no_rem, hint = "No remaining active questions in this session.", "Hints are only available while a question is active."
    if phase == PracticePhase.ACTIVE:
        no_q = None if session.current_question() is not None else "No active question in this practice session."
        vals = (no_q, no_q, None if no_q is None else no_rem, None, None, retry)
    elif phase == PracticePhase.AWAITING_DEBRIEF:
        vals = ("All questions are complete — generate your debrief to continue.", hint, no_rem, None, None, retry)
    else:
        vals = (
            "This practice session is already completed.", hint, no_rem,
            "Cannot edit workspace after the practice session is completed.", None,
            None if session.debrief is not None else retry,
        )
    return _partition(zip(evs, vals))

def validate_practice_invariants(
    session: PracticeSession, *, debrief_job: AsyncJobState = AsyncJobState.IDLE
) -> list[str]:
    violations: list[str] = []
    phase, qs = derive_practice_phase(session, debrief_job=debrief_job), session.questions
    q_ids = _collect_ids(
        qs, violations, "Question at index {idx} has empty id", "Duplicate question ID in practice session: {id}"
    )
    active_q = [i for i, q in enumerate(qs) if q.status == "active"]
    violations += [
        f"Question {q.id} has invalid CARL status '{v}' for '{d}'"
        for q in qs for d, v in (q.carl_signals or {}).items() if v not in VALID_CARL_STATUSES
    ]
    _collect_ids(session.turns, violations, "Practice turn has empty id", "Duplicate turn ID in practice session: {id}")
    violations += [
        f"Turn {t.id} references unknown question_id '{t.question_id}'"
        for t in session.turns if t.question_id is not None and t.question_id not in q_ids
    ]
    n_q, cur = len(qs), session.current_question_index
    if n_q and not (0 <= cur < n_q):
        violations.append(f"current_question_index={cur} out of bounds for {n_q} questions")
    if len(active_q) > 1:
        violations.append(f"Multiple questions marked active simultaneously: {active_q}")
    if phase == PracticePhase.ACTIVE and n_q and 0 <= cur < n_q and (st := qs[cur].status) != "active":
        violations.append(f"Active session question[{cur}] has status '{st}' (expected 'active')")
    elif phase in (PracticePhase.AWAITING_DEBRIEF, PracticePhase.COMPLETED) and active_q:
        violations.append(f"Session in phase '{phase.value}' still has active question(s): {active_q}")
    if phase == PracticePhase.COMPLETED and session.debrief is None:
        violations.append("Session in phase 'completed' is missing debrief payload")
    return violations

def serialize_practice_state_machines(
    session: PracticeSession, *, debrief_job: AsyncJobState = AsyncJobState.IDLE
) -> dict[str, Any]:
    phase = derive_practice_phase(session, debrief_job=debrief_job)
    allowed, blocked = compute_allowed_practice_events(session, phase=phase)
    violations = validate_practice_invariants(session, debrief_job=debrief_job)
    return {
        "practice": {
            "phase": phase.value, "allowed_events": allowed, "blocked_reasons": blocked,
            "current_question_index": session.current_question_index, "question_count": len(session.questions),
        },
        "jobs": {"debrief": debrief_job.value}, "invariants_ok": not violations, "invariant_violations": violations,
    }

def derive_addon_pack_state(
    *, installed: bool, available: bool, installing: bool = False, uninstalling: bool = False, error: str | None = None
) -> AddonPackState:
    return _first((
        (installing, AddonPackState.INSTALLING), (uninstalling, AddonPackState.UNINSTALLING),
        (not available and not installed, AddonPackState.COMING_SOON),
        (bool(error), AddonPackState.ERROR), (installed, AddonPackState.INSTALLED),
    ), AddonPackState.NOT_INSTALLED)

_ADDON_BLOCKS: dict[AddonPackState, tuple[str | None, str | None]] = {
    AddonPackState.NOT_INSTALLED: (None, "Pack is not installed."),
    AddonPackState.INSTALLED: ("Pack is already installed.", None),
    AddonPackState.INSTALLING: (
        "Installation is already in progress.", "Wait for installation to finish before removing.",
    ),
    AddonPackState.UNINSTALLING: ("Wait for removal to finish before installing.", "Removal is already in progress."),
    AddonPackState.COMING_SOON: ("Not enabled in this build.", "Pack is not installed."),
}

def compute_allowed_addon_pack_events(state: AddonPackState, *, installed: bool, available: bool = True) -> _Events:
    inst, uninst = _ADDON_BLOCKS.get(
        state, (None if available else "Not enabled in this build.", None if installed else "Pack is not installed.")
    )
    return _partition([("install", inst), ("uninstall", uninst)])

def derive_diarizer_enrollment_state(
    *, embedder_ready: bool, enrolled_count: int, manual_override: bool
) -> DiarizerEnrollmentState:
    return _first((
        (not embedder_ready, DiarizerEnrollmentState.UNLOADED),
        (manual_override and enrolled_count > 0, DiarizerEnrollmentState.MANUAL_CALIBRATED),
        (enrolled_count >= 2, DiarizerEnrollmentState.TWO_SPEAKERS),
        (enrolled_count == 1, DiarizerEnrollmentState.SINGLE_SPEAKER),
    ), DiarizerEnrollmentState.COLD_START)

def compute_allowed_diarizer_events(state: DiarizerEnrollmentState, *, has_utterance_history: bool = False) -> _Events:
    reason = (
        "Speaker diarizer model is not loaded yet." if state == DiarizerEnrollmentState.UNLOADED
        else (None if has_utterance_history else "No voiced utterance embeddings recorded yet for acoustic adaptation.")
    )
    return _partition([("reset", None), ("swap_roles", None), ("manual_correction", reason)])

def derive_resume_redaction_state(*, has_resume: bool, engine: str = "") -> ResumeRedactionState:
    if not has_resume:
        return ResumeRedactionState.NO_RESUME
    is_r = "rampart" in (engine or "").lower()
    return ResumeRedactionState.REDACTED_RAMPART if is_r else ResumeRedactionState.REDACTED_RULES_ONLY

def validate_profile_invariants(profile_state: CandidateProfileState) -> list[str]:
    violations: list[str] = []
    jds, active_id, r = profile_state.job_listings, profile_state.active_jd_id, profile_state.resume
    jd_ids = _collect_ids(jds, violations, "Job listing has empty id", "Duplicate job listing ID: {id}")
    if active_id is not None and active_id not in jd_ids:
        violations.append(f"active_jd_id '{active_id}' does not match any stored job listing")
    if r and r.raw_text.strip() and not r.redacted_text.strip():
        violations.append("Stored resume has raw_text but empty redacted_text")
    return violations

def derive_tts_backend_state(
    *, kokoro_installed: bool, kokoro_runtime: bool, kokoro_error: str | None, macos_say_available: bool,
    phonon_installed: bool = False, phonon_runtime: bool = False, phonon_error: str | None = None,
    preferred_engine: str | None = None,
) -> TTSBackendState:
    k_ok, p_ok = kokoro_installed and kokoro_runtime, phonon_installed and phonon_runtime
    return _first((
        (preferred_engine == "phonon" and p_ok and not phonon_error, TTSBackendState.PHONON_READY),
        (k_ok and not kokoro_error, TTSBackendState.KOKORO_READY),
        (p_ok and not phonon_error, TTSBackendState.PHONON_READY),
        (bool(k_ok and kokoro_error and macos_say_available), TTSBackendState.KOKORO_FALLBACK_MACOS),
        (bool(p_ok and phonon_error and macos_say_available), TTSBackendState.PHONON_FALLBACK_MACOS),
        (macos_say_available, TTSBackendState.MACOS_SAY),
    ), TTSBackendState.BROWSER_FALLBACK)

def _spec(enum_cls: Any, transitions: dict[Any, set[Any]] | None = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"states": [s.value for s in enum_cls]}
    if transitions is not None:
        out["transitions"] = {k.value: sorted(v.value for v in vs) for k, vs in transitions.items()}
    return {**out, **extra}

def _m(*edges: str) -> str:
    return "\n  ".join(("stateDiagram-v2", *edges))

def export_machine_specs() -> dict[str, Any]:
    """Machine-readable & Mermaid specification of all state machines for DX and AX introspection."""
    return {"machines": {
        "session_phase": _spec(SessionPhase, SESSION_PHASE_TRANSITIONS, mermaid=_m(
            "[*] --> ready", "ready --> capturing : start_capture",
            "capturing --> awaiting_self_rating : flush_and_end",
            "awaiting_self_rating --> capturing : start_capture (resume)",
            "awaiting_self_rating --> rated : submit_self_rating", "rated --> calibrating : generate_calibration",
            "calibrating --> calibrated : calibration_ready", "calibrated --> capturing : start_capture (resume)",
        )),
        "card_probe": _spec(
            CardProbeState, description="Per-card Dive Deeper probe lifecycle distinguishing"
            " instant fresh cache vs stale cache vs active loading.",
        ),
        "vad_turn": _spec(VADTurnState, VAD_TURN_TRANSITIONS), "asr_model": _spec(ASRModelState, ASR_MODEL_TRANSITIONS),
        "utterance": _spec(UtteranceState, invariants=[
            "Monotonic revision (`rev >= 1`) per `Utterance.id`.",
            "Strict partition: every stored utterance belongs to warmup OR exactly one QAGroup.",
        ]),
        "practice_phase": _spec(PracticePhase, PRACTICE_PHASE_TRANSITIONS, invariants=[
            "Unique question and turn IDs; every turn.question_id references an existing question.",
            "At most one question has status='active'; zero active questions in awaiting_debrief/completed.",
            "Completed practice sessions must have a debrief payload.",
        ], mermaid=_m(
            "[*] --> active : start_practice", "active --> active : submit_turn / advance_question (has_more)",
            "active --> awaiting_debrief : advance_question (last)", "active --> debriefing : generate_debrief (early)",
            "awaiting_debrief --> debriefing : generate_debrief", "debriefing --> completed : debrief_ready",
            "debriefing --> active : debrief_error (early)", "debriefing --> awaiting_debrief : debrief_error",
            "completed --> debriefing : recover_debrief", "completed --> completed : submit_retry",
        )),
        "addon_pack": _spec(AddonPackState, ADDON_PACK_TRANSITIONS, mermaid=_m(
            "[*] --> not_installed", "not_installed --> installing : install", "installing --> installed : ok",
            "installing --> error : failed", "error --> installing : retry_install",
            "installed --> uninstalling : uninstall", "uninstalling --> not_installed : ok",
            "uninstalling --> error : failed",
        )),
        "diarizer_enrollment": _spec(DiarizerEnrollmentState, DIARIZER_ENROLLMENT_TRANSITIONS),
        "resume_redaction": _spec(ResumeRedactionState, invariants=[
            "Actively redacted resume PII spans are masked over HTTP and stripped before LLM prompts;"
            " only spans explicitly unhidden by the user are restored.",
            "active_jd_id is either None or references an existing job listing.",
        ]),
        "tts_backend": _spec(
            TTSBackendState, description="Local-first TTS engine cascade:"
            " Kokoro-82M neural voice -> macOS native say -> browser speech fallback.",
        ),
    }}
