"""Answer frameworks: a Practice session is graded and coached in the rubric it was started with."""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mockery.practice import PracticeConfig, PracticeSession, build_heuristic_nudge, estimate_carl_heuristic
from mockery.prompts import practice_debrief_rubric_args, practice_reply_rubric_args, practice_tone_instruction, render_prompt
from mockery.rubrics import CARL, CODING, GENERAL, NO_STRUCTURE, SIGNAL_SLOTS, STAR, SYSTEM_DESIGN, framework_for, rubric_for
from mockery.server import create_app

STAR_ANSWER = (
    "When I joined, our team's checkout failed during an outage every quarter. "
    "My job was to get the error rate down before the holiday deadline. "
    "I led the migration, I wrote the retry logic, and I convinced two other teams to adopt idempotency keys. "
    "We reduced duplicate charges by 96% in six weeks."
)
ALL_STRONG = dict.fromkeys(SIGNAL_SLOTS, "strong")


def _session(tmp_path: Path, **body: object) -> tuple[TestClient, dict]:
    app = create_app(project_root=tmp_path, preload_asr=False)
    app.state.runtime.llm_config.provider, app.state.runtime.llm_config.api_key = "none", ""
    client = TestClient(app)
    res = client.post("/api/practice/start", json=body)
    assert res.status_code == 200, res.text
    return client, res.json()["session"]


def _turn(client: TestClient, sid: str, text: str) -> dict:
    return client.post(f"/api/practice/{sid}/turn", json={"text": text}).json()["session"]


def _debrief_md(client: TestClient, sid: str) -> str:
    client.post(f"/api/practice/{sid}/debrief", json={})
    return client.get(f"/api/practice/{sid}/markdown").text


def _render_reply(interview_type_label: str, role_title: str, **rubric_args: str) -> str:
    return render_prompt(
        "practice_interviewer_reply", interview_type_label=interview_type_label, role_title=role_title,
        target_level="Senior", tone_instruction=practice_tone_instruction("supportive"), **rubric_args,
    )


@pytest.mark.parametrize("rubric", [CARL, STAR, GENERAL, SYSTEM_DESIGN, CODING, NO_STRUCTURE])
def test_every_rubric_fills_the_four_slots_in_order(rubric) -> None:
    assert tuple(s.slot for s in rubric.signals) == SIGNAL_SLOTS and len(set(rubric.signal_keys)) == 4
    assert set(rubric.drill_order) == set(SIGNAL_SLOTS) and all(rubric.signal(slot).nudge for slot in rubric.nudge_order)


@pytest.mark.parametrize("rubric", [CARL, STAR, GENERAL, SYSTEM_DESIGN, CODING])
def test_the_grader_is_told_what_each_signal_means(rubric) -> None:
    args = practice_reply_rubric_args(rubric.grader, rubric.signal_keys)
    assert all(f'"{s.key}": "strong|partial|missing"' in args["signal_schema"] and f"{s.label} = " in args["signal_definitions"] for s in rubric.signals)


@pytest.mark.parametrize("rubric", [SYSTEM_DESIGN, CODING])
def test_system_design_and_coding_rubrics_avoid_carl_bleedthrough(rubric) -> None:
    assert "CARL" not in rubric.focus_label and "CARL" not in rubric.debrief_name
    reply = _render_reply(rubric.id.replace("_", " "), "Senior Engineer", **practice_reply_rubric_args(rubric.grader, rubric.signal_keys))
    debrief = render_prompt("practice_debrief", **practice_debrief_rubric_args(rubric.grader, rubric.signal_keys))
    assert "teaching the CARL framework" not in debrief and "CARL format" not in debrief and "Learning = " not in reply
    assert all(f'"{s.key}": "strong|partial|missing"' in reply and f'"{s.key}": "strong|partial|missing"' in debrief and f"{s.label} = " in reply for s in rubric.signals)
    assert rubric.signals_from_grader(dict(zip((s.key for s in rubric.signals), ("strong", "partial", "strong", "missing")))) == {"context": "strong", "action": "partial", "result": "strong", "learning": "missing"}


def test_the_format_decides_which_frameworks_apply() -> None:
    assert [framework_for("behavioral", f) for f in ("star", "none", "carl")] == ["star", "none", "carl"]
    assert [framework_for("general", f) for f in ("star", "none")] == ["general", "general"]
    assert rubric_for("system_design", "star") is SYSTEM_DESIGN and rubric_for("coding", "none") is CODING


def test_sessions_saved_before_frameworks_existed_stay_carl() -> None:
    assert all(PracticeConfig.model_validate({"interview_type": t, "target_level": "L5"}).rubric is CARL for t in ("behavioral", "general"))


def test_star_session_is_scored_and_coached_in_star(tmp_path: Path) -> None:
    client, s = _session(tmp_path, interview_type="behavioral", answer_framework="star", question_source="bank_only")
    assert s["config"]["answer_framework"] == "star" and s["rubric"]["meter_title"] == "Live STAR Meter"
    assert [sig["label"] for sig in s["rubric"]["signals"]] == ["Situation", "Task", "Action", "Result"]
    assert "yours to do" in _turn(client, s["id"], "When I joined, our team's checkout failed during an outage every quarter, close to a deadline.")["live_nudge"]["message"]
    assert _turn(client, s["id"], STAR_ANSWER)["turns"][-2]["carl_signals"] == ALL_STRONG
    report = _debrief_md(client, s["id"])
    assert "## Question-by-question STAR coaching" in report and "**STAR:** Situation `strong` · Task `strong` · Action `strong` · Result `strong`" in report
    assert "CARL" not in report and "Learning" not in report


def test_the_same_answer_scores_differently_under_each_rubric() -> None:
    assert estimate_carl_heuristic(STAR_ANSWER, rubric=CARL)["learning"] == "missing" and estimate_carl_heuristic(STAR_ANSWER, rubric=STAR)["learning"] == "strong"
    scored = estimate_carl_heuristic(STAR_ANSWER.replace("My job was to get the error rate down before the holiday deadline. ", ""), rubric=STAR)
    task = STAR.signal("action")
    assert scored["action"] == "missing" and build_heuristic_nudge(scored, "behavioral", STAR)["message"] == f"{task.earned_praise} {task.nudge}"


def test_general_questions_use_their_own_signals(tmp_path: Path) -> None:
    client, s = _session(tmp_path, interview_type="general", answer_framework="none")
    assert s["config"]["answer_framework"] == "general" and [sig["label"] for sig in s["rubric"]["signals"]] == ["Direct", "Specific", "Fit", "Concise"]
    answer = "I want this role because your team builds tools nurses actually use. For example, I spent three years on a surgical unit, and this position lets me bring that to your product."
    assert _turn(client, s["id"], answer)["turns"][-2]["carl_signals"] == ALL_STRONG
    vague = estimate_carl_heuristic("It seems like a good opportunity for me at this point in time.", rubric=GENERAL)
    assert vague["action"] == "missing" and vague["result"] == "missing"


def test_no_structure_stores_no_signals_and_names_no_framework(tmp_path: Path) -> None:
    client, s = _session(tmp_path, interview_type="behavioral", answer_framework="none", question_source="bank_only")
    done = _turn(client, s["id"], STAR_ANSWER)
    assert s["rubric"]["coached"] is False and done["turns"][-2]["carl_signals"] is None and set(done["questions"][0]["carl_signals"].values()) == {"missing"}
    assert not any(w in (done["live_nudge"] or {}).get("message", "") for w in ("CARL", "STAR", "Context", "Learning"))
    report = _debrief_md(client, s["id"])
    assert all(tok not in report for tok in ("CARL", "STAR", "`strong`", "`missing`"))
    assert next(r for r in client.get("/api/practice/sessions").json()["sessions"] if r["id"] == s["id"])["score"] is None


def test_star_grades_from_the_model_land_in_the_right_slots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llm = create_app(project_root=tmp_path, preload_asr=False).state.runtime.llm
    llm.config.provider, llm.config.api_key = "openai", "test-key"
    seen: dict[str, str] = {}

    async def _fake(messages: list[dict[str, str]], **_: object) -> str:
        seen["system"], seen["user"] = messages[0]["content"], messages[-1]["content"]
        return json.dumps({
            "interviewer_reply": "Thanks. What did that change for the team?", "should_advance": False,
            "carl_signals": {"situation": "strong", "task": "partial", "action": "strong", "result": "missing"},
            "coach_nudge": {"tone": "tip", "message": "Clear actions; now close with the Result."},
        })

    monkeypatch.setattr(llm, "_complete_messages", _fake)
    reply = asyncio.run(llm.generate_practice_interviewer_reply(
        session=PracticeSession(role_title="Charge Nurse", config=PracticeConfig(target_level="Senior", answer_framework="star")),
        current_question={"prompt": "Tell me about a time you fixed a recurring problem.", "carl_focus": ""},
        next_question=None, recent_turns=[], candidate_answer=STAR_ANSWER, follow_up_count=0, existing_carl={},
    ))
    assert reply["carl_signals"] == {"context": "strong", "action": "partial", "result": "strong", "learning": "missing"}
    assert '"situation": "strong|partial|missing", "task": "strong|partial|missing"' in seen["system"]
    assert "Task = " in seen["system"] and "Learning = " not in seen["system"] and "STAR Coaching Debrief" in seen["user"]


def test_carl_prompts_read_exactly_as_before_the_frameworks_were_added() -> None:
    reply = _render_reply("behavioral", "Engineer", **practice_reply_rubric_args())
    assert '"carl_signals": {"context": "strong|partial|missing", "action": "strong|partial|missing", "result": "strong|partial|missing", "learning": "strong|partial|missing"}, "coach_nudge"' in reply
    assert "carry them forward. When the problem or context was clearly stated earlier" in reply and "(e.g., quantify the Result, add a Learning, mention complexity or tests)" in reply
    assert "interview coach teaching the CARL framework (Context, Action, Result, Learning). NEVER be harsh" in render_prompt("practice_debrief", **practice_debrief_rubric_args())
    no_fw = render_prompt("practice_debrief", **practice_debrief_rubric_args(NO_STRUCTURE.grader, NO_STRUCTURE.signal_keys, coached=False))
    assert "teaching the" not in no_fw and "never name or teach one" in no_fw
