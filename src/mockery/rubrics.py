"""Coaching signals a Practice answer is graded on, per interview format and answer framework."""

from __future__ import annotations

from dataclasses import dataclass, make_dataclass
from typing import Any, Literal

AnswerFramework = Literal["carl", "star", "general", "none"]
SIGNAL_SLOTS: tuple[str, ...] = ("context", "action", "result", "learning")
SIGNAL_LEVELS: tuple[str, ...] = ("missing", "partial", "strong")
_DEFAULT_DRILL: tuple[str, ...] = ("result", "learning", "action", "context")
Signal = make_dataclass(
    "Signal",
    [("slot", str), ("key", str), ("letter", str), ("label", str), ("nudge", str, ""),
     ("earned_praise", str, ""), ("nudge_tone", Literal["tip", "encourage"], "tip")],
    frozen=True,
)


@dataclass(frozen=True)
class Rubric:
    id: str
    name: str
    meter_title: str
    summary: str
    signals: tuple[Signal, Signal, Signal, Signal]
    all_landed: str
    nothing_yet: str
    ready_tip: str
    reframe_tip: str
    primer: str
    default_focus: str
    grader: Literal["carl", "star", "general", "system_design", "coding"] = "carl"
    nudge_order: tuple[str, ...] = ()
    drill_order: tuple[str, ...] = _DEFAULT_DRILL
    focus_label: str = "Answer Focus"
    debrief_name: str = "Coaching Debrief"
    offline_hint: str = ""
    coached: bool = True
    named_framework: bool = False
    legacy_slot_fallback: bool = False

    def signal(self, slot: str) -> Signal:
        return next(s for s in self.signals if s.slot == slot)
    @property
    def signal_keys(self) -> tuple[str, ...]:
        return tuple(s.key for s in self.signals)
    def public_dict(self) -> dict[str, Any]:
        return {
            "coached": self.coached, "id": self.id, "name": self.name, "meter_title": self.meter_title,
            "summary": self.summary, "ready_tip": self.ready_tip,
            "signals": [{"slot": s.slot, "letter": s.letter, "label": s.label} for s in self.signals],
        }
    def signals_from_grader(self, raw: Any) -> dict[str, str]:
        if not isinstance(raw, dict):
            return {}
        return {
            s.slot: lvl for s in self.signals
            for val in (raw.get(s.key) if raw.get(s.key) is not None or not self.legacy_slot_fallback else raw.get(s.slot),)
            if (lvl := str("" if val is None else val).strip().lower()) in SIGNAL_LEVELS
        }
    def preceding(self, slot: str) -> Signal | None:
        return self.signals[idx - 1] if (idx := SIGNAL_SLOTS.index(slot)) > 0 else None
    def drill_slot(self, signals: dict[str, str]) -> str:
        return next((slot for slot in self.drill_order if signals.get(slot) != "strong"), self.drill_order[0])


def _sigs(*specs: tuple[Any, ...]) -> tuple[Signal, Signal, Signal, Signal]:
    return tuple(Signal(slot, *sp) for slot, sp in zip(SIGNAL_SLOTS, specs, strict=True))  # type: ignore[return-value]


CARL = Rubric(
    "carl", "CARL", "Live CARL Meter", "Context → Action (what you drove) → Result (metric or outcome) → Learning.",
    _sigs(
        ("context", "C", "Context"),
        ("action", "A", "Action", "Now zoom into what YOU specifically decided and built.", "Good setup on the context!"),
        ("result", "R", "Result", "Next, anchor it with a concrete result or number (time saved, revenue, adoption, quality).", "Strong ownership on the actions."),
        ("learning", "L", "Learning", "Adding a 1-sentence Learning ('what I'd do differently or kept doing since') makes strong answers shine.", "Solid C-A-R foundation!", "encourage"),
    ),
    "Great CARL structure — clear context, personal ownership, measurable impact, and genuine reflection!",
    "There isn't an answer to coach yet. Pick one real example and start with where you were and what was at stake.",
    "Think out loud. Set the context, show what you drove, and close with a measurable result and what you learned.",
    "Try closing with: 'As a result, [measurable outcome], and what I carried forward to future projects was [1-sentence learning].'",
    "CARL = Context (brief setup) → Action (what YOU decided & drove) → Result (measurable outcome) → Learning (what changed afterward).",
    "Clear Context, your personal Actions, measurable Result, and Learning.",
    nudge_order=("action", "result", "learning"), focus_label="CARL / Rubric Focus", debrief_name="CARL Coaching Debrief",
    offline_hint="Start with a 2-sentence Context, then walk through 2 specific Actions YOU drove (focus on: {focus}).", named_framework=True,
)
STAR = Rubric(
    "star", "STAR", "Live STAR Meter", "Situation → Task (what was yours to do) → Action (what you did) → Result (metric or outcome).",
    _sigs(
        ("situation", "S", "Situation"),
        ("task", "T", "Task", "Now say what was yours to do — the goal or responsibility you personally owned.", "Good scene-setting!"),
        ("action", "A", "Action", "Now walk through what YOU specifically did, step by step.", "The task is clear."),
        ("result", "R", "Result", "Close with a concrete result or number (time saved, revenue, adoption, quality).", "Strong ownership on the actions."),
    ),
    "Great STAR structure — a clear situation, the task you owned, your own actions, and a measurable result!",
    "There isn't an answer to coach yet. Pick one real example and start with the situation and what was at stake.",
    "Think out loud. Set the situation, name the task that was yours, walk through what you did, and close with the result.",
    "Try this shape: 'My job was to [task]. So I [two specific actions]. As a result, [measurable outcome].'",
    "STAR = Situation (brief setup) → Task (what was yours to do) → Action (what YOU did) → Result (measurable outcome).",
    "A clear Situation, the Task that was yours, your own Actions, and a measurable Result.",
    grader="star", nudge_order=("action", "result", "learning"), drill_order=("learning", "result", "action", "context"),
    focus_label="STAR / Rubric Focus", debrief_name="STAR Coaching Debrief", named_framework=True,
    offline_hint="Set the Situation in two sentences, say what was yours to do, then walk through 2 specific Actions YOU took (focus on: {focus}).",
)
GENERAL = Rubric(
    "general", "General", "Live Answer Signals",
    "Direct (answer the question first) → Specific (a concrete reason or example) → Fit (tie it to this role) → Concise (stop when you have answered).",
    _sigs(
        ("direct", "D", "Direct", "Lead with your answer in one sentence, then explain it."),
        ("specific", "S", "Specific", "Now back it with one concrete reason or a short example.", "Good, clear answer."),
        ("fit", "F", "Fit", "Tie it to this role or team so it is clearly about them, not any job.", "Nice and specific."),
        ("concise", "C", "Concise", "You have made the point — a shorter version would land harder."),
    ),
    "That was direct, specific, clearly about this role, and tight. Exactly what these questions call for.",
    "There isn't an answer to coach yet. Say your answer in one plain sentence, then give one reason for it.",
    "Answer the question in your first sentence, give one concrete reason, and tie it to this role.",
    "Try this shape: '[Your answer in one sentence]. For example, [one concrete detail]. That matters here because [link to the role].'",
    "Answer the question first, back it with one concrete reason or example, and tie it to this role.",
    "A direct answer, one concrete reason or example, and a clear link to this role.",
    grader="general", nudge_order=SIGNAL_SLOTS, drill_order=SIGNAL_SLOTS, legacy_slot_fallback=True,
    offline_hint="Answer in one sentence first, then give one concrete reason (focus on: {focus}).",
)
SYSTEM_DESIGN = Rubric(
    "system_design", "Design", "Live Design Signals",
    "Requirements (scope & constraints) → Architecture (components & data flow) → Scale (bottlenecks & numbers) → Tradeoffs (what you chose and why).",
    _sigs(("requirements", "R", "Requirements"), ("architecture", "A", "Architecture"), ("scale", "S", "Scale"), ("tradeoffs", "T", "Tradeoffs")),
    "Requirements, architecture, scale and tradeoffs all came through clearly.",
    "There isn't much to go on yet. Start by saying the requirements and the scale you are designing for.",
    "Think out loud. Pin down requirements first, then sketch the architecture and name your tradeoffs.",
    "Try closing with: 'The main tradeoff I accepted was [X] in exchange for [Y], because [constraint].'",
    "Requirements → Architecture → Scale → Tradeoffs: scope it, sketch it, stress it, then defend your choices.",
    "Clear requirements, a sound architecture, scaling limits, and the tradeoffs you chose.",
    grader="system_design", focus_label="Design Focus", debrief_name="System Design Coaching Debrief", legacy_slot_fallback=True,
)
CODING = Rubric(
    "coding", "Coding", "Live Coding Signals",
    "Approach (plan before code) → Correctness (working solution) → Complexity (time & space) → Edge cases (tested boundaries).",
    _sigs(("approach", "A", "Approach"), ("correctness", "C", "Correctness"), ("complexity", "O", "Complexity"), ("edge_cases", "E", "Edge cases")),
    "Approach, correctness, complexity and edge cases all came through clearly.",
    "There isn't much to go on yet. Say your approach out loud before you write any code.",
    "Think out loud. State your approach and its complexity before you write the first line.",
    "Try closing with: 'This runs in [time] and [space], and the edge case I checked was [X].'",
    "Approach → Correctness → Complexity → Edge cases: plan it, make it work, size it, then try to break it.",
    "A clear approach, a working solution, its complexity, and the edge cases you tested.",
    grader="coding", focus_label="Coding Focus", debrief_name="Coding Coaching Debrief", legacy_slot_fallback=True,
)
NO_STRUCTURE = Rubric(
    "none", "", "", "", CARL.signals,
    "Good — keep going, and add one concrete detail to whatever you say next.",
    "There isn't an answer to coach yet. Take a moment, then say the most concrete thing you can about it.",
    "Think out loud, and answer the way you would in the room.",
    "Try saying the same point again in two sentences, with one concrete detail.",
    "Clear, specific answers in your own words are what land.",
    "A clear, specific answer in your own words.",
    offline_hint="Say the most concrete version of your answer first (focus on: {focus}).", coached=False,
)
_BY_FRAMEWORK: dict[str, Rubric] = {"carl": CARL, "star": STAR, "general": GENERAL, "none": NO_STRUCTURE}

def framework_for(interview_type: str, requested: str) -> AnswerFramework:
    if interview_type == "behavioral":
        return "star" if requested == "star" else "none" if requested == "none" else "carl"
    return "general" if interview_type == "general" else "carl"

def rubric_for(interview_type: str, answer_framework: str) -> Rubric:
    if interview_type in ("system_design", "coding"):
        return SYSTEM_DESIGN if interview_type == "system_design" else CODING
    return _BY_FRAMEWORK.get(answer_framework, CARL)
