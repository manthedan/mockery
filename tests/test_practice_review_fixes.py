"""Regressions found in review of the answer-framework and honest-coaching work."""

import json
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from mockery.practice import estimate_carl_heuristic, said_too_little
from mockery.prompts import get_prompt_spec, validate_prompt_template
from mockery.rubrics import CODING, GENERAL, SYSTEM_DESIGN
from mockery.server import create_app

ROOT = Path(__file__).resolve().parents[1]
FILLER = "Yeah, um, that's the kind of thing I did, you know, just like all the time."


def _async_reply(value: str | None = None, *, err: Exception | None = None):
    async def _fn(*_: object, **__: object) -> str:
        if err:
            raise err
        return value or ""
    return _fn


def _session(tmp_path: Path, *, complete_text=None, complete_messages=None, jd: dict | None = None, **body: object) -> tuple[TestClient, dict]:
    app = create_app(project_root=tmp_path, preload_asr=False)
    llm = app.state.runtime.llm
    llm.config.provider, llm.config.api_key = ("openai", "test-key") if (complete_text or complete_messages) else ("none", "")
    if complete_text:
        llm._complete_text = complete_text  # type: ignore[method-assign]
    if complete_messages:
        llm._complete_messages = complete_messages  # type: ignore[method-assign]
    client = TestClient(app)
    if jd:
        client.post("/api/profile/jd", json=jd)
    res = client.post("/api/practice/start", json={"question_source": "bank_only", **body})
    assert res.status_code == 200, res.text
    return client, res.json()


def _turn(client: TestClient, session: dict, text: str) -> dict:
    res = client.post(f"/api/practice/{session['id']}/turn", json={"text": text})
    assert res.status_code == 200, res.text
    return res.json()


def _debrief(client: TestClient, session: dict) -> dict:
    return client.post(f"/api/practice/{session['id']}/debrief", json={}).json()["session"]


def test_studio_rounds_are_scored_on_their_own_signals_offline(tmp_path: Path) -> None:
    reflection = "I learned about the format of the interview."
    assert set(estimate_carl_heuristic(reflection, rubric=CODING).values()) == {"missing"}
    assert set(estimate_carl_heuristic(reflection, rubric=SYSTEM_DESIGN).values()) == {"missing"}
    scored = estimate_carl_heuristic("I'd use a hash map and a linked list, and I handle the empty cache and duplicate keys in O(1).", rubric=CODING)
    assert scored["context"] == "strong" and scored["result"] == "strong" and scored["learning"] == "strong"
    client, started = _session(tmp_path, interview_type="coding")
    s = started["session"]
    _turn(client, s, reflection)
    debrief = _debrief(client, s)["debrief"]
    assert "Edge cases" not in json.dumps(debrief["top_strengths"]) and "Edge cases came through" not in debrief["question_reviews"][0]["strength"]


def test_a_short_factual_answer_is_an_answer(tmp_path: Path) -> None:
    assert not said_too_little("$130k to $150k base") and not said_too_little("Yes, in 2021 at Acme")
    assert said_too_little("Um, hmm") and said_too_little("Yeah, great question, uhhh uhhh")
    assert set(estimate_carl_heuristic("Um, hmm", rubric=GENERAL).values()) == {"missing"}
    client, started = _session(tmp_path, interview_type="general")
    assert "I'll ask again" not in _turn(client, started["session"], "$130k to $150k base")["interviewer_turn"]["text"]


def test_wordy_filler_is_not_thanked_offline(tmp_path: Path) -> None:
    client, started = _session(tmp_path, interview_type="behavioral", question_count=1)
    said = [_turn(client, started["session"], FILLER)["interviewer_turn"]["text"] for _ in range(3)]
    assert all(p not in line for line in said for p in ("Thanks for walking", "thoughtful ground", "clear picture"))
    assert said[0].startswith("Let's make that concrete.") and said[-1].startswith("Let's stop there for today.")


def test_no_structure_sessions_keep_no_grades_anywhere(tmp_path: Path) -> None:
    client, started = _session(tmp_path, interview_type="behavioral", answer_framework="none")
    s = started["session"]
    _turn(client, s, "When I joined, our team had an outage every quarter and I led the migration that fixed it.")
    assert all("carl" not in r for r in _debrief(client, s)["debrief"]["question_reviews"])
    retried = client.post(f"/api/practice/{s['id']}/retry", json={"answer_text": "We reduced outages by 80% and I learned to stage rollouts."}).json()["session"]
    assert "carl_after" not in retried["retry_history"][-1]["feedback"] and retried["turns"][-1]["carl_signals"] is None


def test_the_round_does_not_ask_two_questions_when_it_moves_on(tmp_path: Path) -> None:
    reask = "I have not heard an answer yet. Could you tell me about one real project?"
    reply = _async_reply(json.dumps({
        "interviewer_reply": reask, "should_advance": False,
        "carl_signals": {"context": "missing", "action": "missing", "result": "missing", "learning": "missing"},
        "coach_nudge": {"tone": "tip", "message": "Pick one real example and start with the situation."},
    }))
    client, started = _session(tmp_path, complete_messages=reply, interview_type="behavioral")
    s = started["session"]
    replies = [_turn(client, s, "uh oh")["interviewer_turn"]["text"] for _ in range(3)]
    assert replies[:2] == [reask, reask] and reask not in replies[2]
    assert replies[2].startswith("Let's leave that one there and move on.") and s["questions"][1]["prompt"] in replies[2]


def test_hint_and_plan_failures_are_reported(tmp_path: Path) -> None:
    fail = _async_reply(err=RuntimeError("Error code: 401 - Invalid API key"))
    jd = {"title": "Charge Nurse", "company": "Example Health", "text": "Lead a 24-bed surgical unit across shifts."}
    client, started = _session(tmp_path, complete_text=fail, complete_messages=fail, jd=jd, interview_type="behavioral", question_source="mixed")
    assert "API key" in started["opening_turn"]["fallback_reason"]
    assert "API key" in client.post(f"/api/practice/{started['session']['id']}/hint", json={}).json()["coach_turn"]["fallback_reason"]


def test_a_pinned_question_from_a_mixed_case_pack_is_honoured(tmp_path: Path) -> None:
    banks = tmp_path / "banks"
    banks.mkdir()
    (banks / "mine.json").write_text(json.dumps({
        "pack_id": "mine", "title": "My pack", "category": "Behavioral", "version": "1.0",
        "questions": [{"id": "mine_01", "title": "My Own Question", "competency": "Ownership", "prompt": "Tell me about your proudest launch.", "levels": ["Senior"]}],
    }))
    _, started = _session(tmp_path, interview_type="behavioral", selected_question_id="mine_01")
    s = started["session"]
    assert s["questions"][0]["bank_question_id"] == "mine_01" and s["config"]["selected_question_id"] == "mine_01"


def test_a_placeholder_against_an_extra_brace_is_rejected() -> None:
    tpl = get_prompt_spec("practice_retry_eval").default_text
    assert validate_prompt_template("practice_retry_eval", tpl) == [] and validate_prompt_template("practice_retry_eval", tpl.replace("{signal_schema} }", "{signal_schema}}}"))


def test_code_blocks_are_never_split_into_speech() -> None:
    script = r"""
import { splitForSpeech } from "./src/mockery/static/voice_clip.js";
const fence = String.fromCharCode(96).repeat(3), body = "def solve(items):\n    return sorted(items)\n".repeat(20);
const text = "Read the problem statement carefully before you begin. ".repeat(14) + `\n${fence}python\n${body}${fence}\nNow call \`self.cache.get(key, now_ms)\` once. Then say the complexity.`;
const pieces = splitForSpeech(text, 800);
console.log(JSON.stringify({
  code: pieces.some((p) => p.includes("def solve") || p.includes("sorted(items)")),
  unbalanced: pieces.filter((p) => (p.split(String.fromCharCode(96)).length - 1) % 2 === 1).length,
  spanWhole: pieces.some((p) => p.includes("`self.cache.get(key, now_ms)`")), longest: Math.max(...pieces.map((p) => p.length)),
}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    res: dict[str, Any] = json.loads(proc.stdout)
    assert res["code"] is False and res["unbalanced"] == 0 and res["spanWhole"] is True and res["longest"] <= 800


def test_the_eval_no_longer_scores_flattery_as_perfect() -> None:
    from evals import metrics

    ds = ROOT / "evals" / "datasets"
    replies = [r for r in metrics.load_jsonl_dataset(ds / "practice_interviewer.jsonl") if "non_answer" in r["id"]]
    assert len(replies) == 3 and all(r["interview_type"] == "behavioral" for r in replies)
    for ex in replies:
        flat = {**json.loads(ex["reference_response"]), "interviewer_reply": "You sounded very confident and composed. We have some time left in the interview."}
        assert metrics.score_example("practice_interviewer", json.dumps(flat), ex)[0] < 1.0
    ex = next(r for r in metrics.load_jsonl_dataset(ds / "practice_debrief.jsonl") if r["id"] == "pd_train_07_non_answer")
    ref = json.loads(ex["reference_response"])
    assert metrics.score_example("practice_debrief", json.dumps({**ref, "overall_encouragement": "You sounded very confident and composed throughout. That is a great start."}), ex)[0] < 1.0
    assert metrics.score_example("practice_debrief", json.dumps({k: v for k, v in ref.items() if k != "top_strengths"}), ex)[0] < 1.0
