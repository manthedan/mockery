"""With no model connected, the coach and interviewer praise only what an answer earned."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mockery.practice import build_heuristic_nudge, estimate_carl_heuristic
from mockery.rubrics import CARL, GENERAL, NO_STRUCTURE, STAR
from mockery.server import create_app

NON_ANSWERS = ["Yeah, great question, uhhh uhhh", "uh oh", "farts"]
FILLER = "Yeah, um that's the kind of thing I did, you know, just like all the time."
PRAISE_WORDS = ("Good", "Great", "Strong", "Solid", "Nice", "Thanks for walking", "clear picture", "thoughtful")
REAL_ANSWER = (
    "When I joined, our team's checkout failed during an outage every quarter. "
    "I led the migration, I wrote the retry logic, and I convinced two other teams to adopt idempotency keys. "
    "We reduced duplicate charges by 96% in six weeks."
)


def _async_reply(value: str | None = None, *, err: Exception | None = None):
    async def _fn(*_: object, **__: object) -> str:
        if err:
            raise err
        return value or ""
    return _fn


def _session(tmp_path: Path, *, complete_text=None, complete_messages=None, **start_body: object) -> tuple[TestClient, dict]:
    app = create_app(project_root=tmp_path, preload_asr=False)
    llm = app.state.runtime.llm
    llm.config.provider, llm.config.api_key = ("openai", "test-key") if (complete_text or complete_messages) else ("none", "")
    if complete_text:
        llm._complete_text = complete_text  # type: ignore[method-assign]
    if complete_messages:
        llm._complete_messages = complete_messages  # type: ignore[method-assign]
    client = TestClient(app)
    res = client.post("/api/practice/start", json={"question_source": "bank_only", "interview_type": "behavioral", **start_body})
    assert res.status_code == 200, res.text
    return client, res.json()["session"]


def _turn(client: TestClient, sid: str, text: str) -> dict:
    return client.post(f"/api/practice/{sid}/turn", json={"text": text}).json()


def _debrief(client: TestClient, sid: str) -> dict:
    return client.post(f"/api/practice/{sid}/debrief", json={}).json()["session"]["debrief"]


@pytest.mark.parametrize("framework", ["carl", "star", "none"])
def test_saying_nothing_earns_no_praise_anywhere(tmp_path: Path, framework: str) -> None:
    client, s = _session(tmp_path, answer_framework=framework)
    said: list[str] = []
    for text in NON_ANSWERS:
        t = _turn(client, s["id"], text)
        said.extend([t["interviewer_turn"]["text"], (t["session"]["live_nudge"] or {}).get("message", "")])
    assert s["questions"][0]["prompt"] in said[0] and "leave that one there" in said[4]
    assert all(not any(w in line for w in PRAISE_WORDS) for line in said)
    debrief = _debrief(client, s["id"])
    assert debrief["top_strengths"] == [] and "too short to coach" in debrief["overall_encouragement"]
    assert all(r["strength"] == "" and not any(w in r["coaching_tip"] for w in PRAISE_WORDS) for r in debrief["question_reviews"])


def test_filler_is_not_mistaken_for_setting_the_scene() -> None:
    for rubric in (CARL, STAR):
        sig = estimate_carl_heuristic(FILLER, rubric=rubric)
        nudge = build_heuristic_nudge(sig, "behavioral", rubric, FILLER)
        assert set(sig.values()) == {"missing"} and nudge["tone"] == "tip" and not any(w in nudge["message"] for w in PRAISE_WORDS)
    assert not any(w in build_heuristic_nudge(estimate_carl_heuristic(FILLER, rubric=NO_STRUCTURE), "behavioral", NO_STRUCTURE, FILLER)["message"] for w in PRAISE_WORDS)


def test_praise_follows_only_from_the_signal_that_earned_it() -> None:
    def _nudge(text: str, rubric=CARL, fmt: str = "behavioral") -> dict:
        return build_heuristic_nudge(estimate_carl_heuristic(text, rubric=rubric), fmt, rubric, text)

    assert _nudge("When I joined, our team had a legacy project with an outage every quarter and a hard deadline.")["message"].startswith("Good setup on the context!")
    assert _nudge("Honestly the main thing is that we reduced costs by 20% across the whole organisation that year.")["message"] == CARL.signal("action").nudge
    assert _nudge("Because money.", GENERAL, "general") == {"tone": "tip", "message": GENERAL.signal("result").nudge}
    assert _nudge("Um, hmm.", GENERAL, "general")["message"] == GENERAL.nothing_yet


def test_a_real_answer_is_still_thanked_and_credited(tmp_path: Path) -> None:
    client, s = _session(tmp_path)
    t = _turn(client, s["id"], REAL_ANSWER)
    assert t["interviewer_turn"]["text"].startswith("Thanks for walking through that.") and t["session"]["live_nudge"]["message"].startswith("Solid C-A-R foundation!")
    debrief = _debrief(client, s["id"])
    assert debrief["top_strengths"] and "Context, Action and Result came through clearly" in debrief["top_strengths"][0] and debrief["overall_encouragement"].startswith("Good rep.")


def test_short_remarks_are_normal_in_a_coding_round(tmp_path: Path) -> None:
    client, s = _session(tmp_path, interview_type="coding")
    assert "I'll ask again" not in _turn(client, s["id"], "Can I use a heap?")["interviewer_turn"]["text"]


def test_a_built_in_reply_says_the_connected_ai_failed_and_why(tmp_path: Path) -> None:
    fail = _async_reply(err=RuntimeError("Error code: 401 - Invalid API key"))
    client, s = _session(tmp_path, complete_text=fail, complete_messages=fail)
    t = _turn(client, s["id"], REAL_ANSWER)
    reason = t["interviewer_turn"]["fallback_reason"]
    assert reason.startswith("Your AI did not respond.") and "API key" in reason and t["session"]["turns"][-1]["fallback_reason"] == reason
    assert "API key" in _debrief(client, s["id"])["fallback_reason"]
    assert "API key" in client.post(f"/api/practice/{s['id']}/retry", json={"answer_text": REAL_ANSWER}).json()["session"]["retry_history"][-1]["feedback"]["fallback_reason"]


def test_a_garbled_model_reply_is_reported_as_unusable(tmp_path: Path) -> None:
    garble = _async_reply("Sure! Here is my feedback, but not as JSON.")
    client, s = _session(tmp_path, complete_text=garble, complete_messages=garble)
    assert "not in a form Mockery could use" in _turn(client, s["id"], REAL_ANSWER)["interviewer_turn"]["fallback_reason"]


def test_no_reason_is_given_when_no_ai_is_connected(tmp_path: Path) -> None:
    client, s = _session(tmp_path)
    assert _turn(client, s["id"], REAL_ANSWER)["interviewer_turn"]["fallback_reason"] == "" and "fallback_reason" not in _debrief(client, s["id"])


def test_the_eval_scores_invented_praise_below_an_honest_reply() -> None:
    from evals import metrics

    ds = Path(__file__).resolve().parents[1] / "evals" / "datasets"
    ex = next(r for r in metrics.load_jsonl_dataset(ds / "practice_debrief.jsonl") if r["id"] == "pd_train_07_non_answer")
    honest, _ = metrics.score_example("practice_debrief", ex["reference_response"], ex)
    flat = json.loads(ex["reference_response"])
    flat["top_strengths"], flat["question_reviews"][0]["strength"] = ["You showed up and engaged with the question.", "You sounded confident."], "You engaged with the prompt."
    inflated, info = metrics.score_example("practice_debrief", json.dumps(flat), ex)
    assert honest == 1.0 and inflated < 0.8 and any("Invented strengths" in f for f in info["failures"])

    ex = next(r for r in metrics.load_jsonl_dataset(ds / "practice_interviewer.jsonl") if r["id"] == "pi_13_behavioral_filler_non_answer")
    honest, _ = metrics.score_example("practice_interviewer", ex["reference_response"], ex)
    thank = {**json.loads(ex["reference_response"]), "interviewer_reply": "Thanks for engaging with that. Could you name one specific project?"}
    thanked, info = metrics.score_example("practice_interviewer", json.dumps(thank), ex)
    assert honest == 1.0 and thanked < honest and any("said nothing" in f for f in info["failures"])


def test_a_model_that_lists_no_strengths_is_taken_at_its_word(tmp_path: Path) -> None:
    missing = {"context": "missing", "action": "missing", "result": "missing", "learning": "missing"}
    reply = _async_reply(json.dumps({
        "interviewer_reply": "I have not heard an answer yet. Could you pick one real example?", "should_advance": False,
        "carl_signals": missing, "coach_nudge": {"tone": "tip", "message": "Pick one real example and start with the situation."},
    }))
    client, s = _session(tmp_path, complete_messages=reply)
    q = s["questions"][0]
    client.app.state.runtime.llm._complete_text = _async_reply(json.dumps({
        "overall_encouragement": "There was not enough here to coach yet. Pick one real example next time.", "top_strengths": [], "carl_primer": "CARL gives an answer its shape.",
        "question_reviews": [{"question_id": q["id"], "title": q["title"], "prompt": q["prompt"], "carl": missing, "strength": "", "coaching_tip": "Choose one real project before you start speaking.", "carl_reframe": "Nobody owned it, so I did X, and Y changed."}],
        "retry_drill": {"question_id": q["id"], "focus": "One real story", "prompt": "Tell one real story."},
    }))  # type: ignore[method-assign]
    _turn(client, s["id"], "uh oh")
    debrief = _debrief(client, s["id"])
    assert debrief["top_strengths"] == [] and debrief["question_reviews"][0]["strength"] == "" and "fallback_reason" not in debrief
