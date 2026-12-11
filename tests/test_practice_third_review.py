"""Regressions for custom questions, My questions, and thinking-model handling."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from evals import metrics
from fastapi.testclient import TestClient

from mockery.banks import QuestionBankStore
from mockery.practice import PracticeConfig, PracticeQuestionItem, PracticeSession, PracticeTurn, estimate_carl_heuristic, said_too_little
from mockery.redactor import RampartRedactor
from mockery.rubrics import CODING, GENERAL
from mockery.server import create_app

ROOT, EMAIL, PHONE = Path(__file__).resolve().parents[1], "jordan.lee@example.com", "(555) 010-0142"
INTERVIEWER_REPLY = {
    "interviewer_reply": "What did you do first?", "should_advance": False,
    "carl_signals": {"context": "strong", "action": "partial", "result": "strong", "learning": "partial"},
    "coach_nudge": {"tone": "tip", "message": "Name the first thing you did."},
}


def _client(tmp_path: Path, reply: dict[str, Any] | None = None) -> tuple[TestClient, list[str]]:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt, sent = app.state.runtime, []
    rt.llm_config.provider, rt.llm_config.api_key = ("openai", "test-key") if reply else ("none", "")
    if reply:
        async def _create(**kw: Any) -> Any:
            sent.extend(str(m.get("content", "")) for m in kw["messages"])
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(reply), model_extra={}))])
        model = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
        rt.llm._client = lambda: model  # type: ignore[attr-defined]
    return TestClient(app), sent


def _write_bank(tmp_path: Path, filename: str, data: dict[str, Any]) -> Path:
    path = tmp_path / "banks" / filename
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _start(client: TestClient, **kw: Any) -> dict[str, Any]:
    return client.post("/api/practice/start", json=kw).json()


@pytest.mark.parametrize(("text", "expected", "removed"), [
    ("Call 2025550100 or +44 20 7946 0958. Synthetic SSN 123456789. Card 4111111111111111.",
     "Call [phone number removed] or [phone number removed]. Synthetic SSN [Social Security number removed]. Card [card number removed].",
     ["phone number", "Social Security number", "card number"]),
    ("Pay with 4111 1111 1111 1111 today", "Pay with [card number removed] today", ["card number"]),
    ("What is 1000000000009 modulo 11?", None, []),
    ("Read https://example.com/releases/123.123.1234 and summarise the change.", None, []),
    ("Design for 1000000000 users with n up to 2147483647 behind 10.0.0.1 by 2026-11-23.", None, []),
    ("Sort 4 5 3 9 1 2 0 0 0 0 0 0 0 0 0 0 in place.", None, []),
])
def test_contact_detail_stripping(text: str, expected: str | None, removed: list[str]) -> None:
    assert RampartRedactor().strip_contact_details(text) == (text if expected is None else expected, removed)


def test_saved_questions_privacy_redaction_and_format_scoping(tmp_path: Path) -> None:
    c, _ = _client(tmp_path)
    c.post("/api/profile/jd", json={"title": "Harbor Clinic Scheduling Lead", "company": "Harbor Clinic", "text": "Own the Harbor Clinic scheduling rollout across twelve sites and the nurse rota migration."})
    _write_bank(tmp_path, "my_behavioral.json", {"pack_id": "interview_notes", "category": "general", "questions": [{"id": "note_1", "prompt": f"Walk me through the Harbor Clinic scheduling rollout and nurse rota migration. Ask {EMAIL} first?", "jd_tags": ["scheduling", "rollout", "rota", "migration", "harbor", "clinic"]}]})
    listed = c.get("/api/banks?category=behavioral").json()["questions"]
    assert listed[0]["id"] == "note_1" and listed[0]["mine"] is True and all(q["id"] != "note_1" for q in c.get("/api/banks?category=general").json()["questions"])
    assert all("Harbor Clinic scheduling rollout" not in q["prompt"] for q in _start(c, interview_type="behavioral", question_source="bank_only", question_count=6)["session"]["questions"])
    picked = _start(c, interview_type="behavioral", question_source="bank_only", selected_question_id="note_1")
    assert picked["session"]["questions"][0]["source"] == "custom" and EMAIL not in picked["session"]["questions"][0]["prompt"] and picked["removed_details"] == ["email address"]
    beh = _write_bank(tmp_path, "my_behavioral.json", {"questions": [{"id": "shared", "prompt": "Behavioral one?"}]})
    cod = _write_bank(tmp_path, "my_coding.json", {"questions": [{"id": "shared", "prompt": p} for p in ("Coding one?", "Coding two?")]})
    coding = _start(c, interview_type="coding", selected_question_id="shared")["session"]["questions"][0]
    assert coding["source"] == "custom" and coding["prompt"] == "Coding one?" and c.delete("/api/banks/mine/coding/shared").json() == {"ok": True}
    assert [q["prompt"] for q in json.loads(cod.read_text())["questions"]] == ["Coding two?"] and json.loads(beh.read_text())["questions"][0]["prompt"] == "Behavioral one?"
    beh.write_text("{ unfinished", encoding="utf-8")
    assert c.delete("/api/banks/mine/coding/shared").json() == {"ok": True} and beh.read_text() == "{ unfinished"


def test_an_edit_made_while_saving_is_kept(tmp_path: Path) -> None:
    store = QuestionBankStore(tmp_path)
    store.add_my_questions("behavioral", ["Tell me about a missed deadline."])
    path, edits = tmp_path / "my_behavioral.json", []
    def add_after_hand_edit(data: dict[str, Any]) -> int:
        if not edits:
            by_hand = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps({**by_hand, "questions": by_hand["questions"] + [{"id": "by_hand", "prompt": "Typed straight into the file?"}]}), encoding="utf-8")
            edits.append("done")
        data["questions"].append({"id": "by_app", "prompt": "Added through Mockery?"})
        return len(data["questions"])
    assert store._change_my_pack("behavioral", add_after_hand_edit) == 3
    assert [q["id"] for q in json.loads(path.read_text(encoding="utf-8"))["questions"]][1:] == ["by_hand", "by_app"] and not list(tmp_path.glob(".my_behavioral.*.tmp"))
    path.write_text("{ unfinished", encoding="utf-8")
    assert not store.list_questions(category="behavioral")[-1].get("mine")


def test_older_sessions_and_ungraded_sessions_model_io(tmp_path: Path) -> None:
    c, sent = _client(tmp_path, INTERVIEWER_REPLY)
    q = PracticeQuestionItem(source="custom", category="behavioral", title="Rollout", competency="Your question", prompt=f"Tell me about the rollout. Loop in {EMAIL} if needed.", status="active")
    sess = PracticeSession(role_title=f"Scheduling Lead ({PHONE})", config=PracticeConfig(interview_type="behavioral"), phase="active", questions=[q], turns=[PracticeTurn(role="interviewer", question_id=q.id, text=q.prompt)])
    c.app.state.runtime.practice_store.save(sess)  # type: ignore[attr-defined]
    for path, body in (("turn", {"text": f"I led it and my number is {PHONE}, or {EMAIL}."}), ("hint", {}), ("debrief", {})):
        assert c.post(f"/api/practice/{sess.id}/{path}", json=body).status_code == 200
    c.post(f"/api/practice/{sess.id}/retry", json={"answer_text": f"Shorter: I led it. Reach me at {EMAIL}."})
    assert len(sent) >= 6 and not [t for t in sent if EMAIL in t or PHONE in t] and any("[email address removed]" in t for t in sent)
    assert PHONE not in _start(c, interview_type="behavioral", question_source="bank_only", role_title=f"Lead, call {PHONE}")["session"]["role_title"]
    sent.clear()
    sid = _start(c, interview_type="behavioral", question_source="bank_only", answer_framework="none")["session"]["id"]
    for _ in range(2):
        assert c.post(f"/api/practice/{sid}/turn", json={"text": "When I joined, our team had an outage every quarter and I led the migration that fixed it."}).status_code == 200
    stored = c.app.state.runtime.practice_store.get(sid)  # type: ignore[attr-defined]
    replies = [m.content for m in stored.llm_conversation.messages if m.role == "assistant"]
    assert replies and all('"strong"' not in r and '"partial"' not in r for r in replies) and all(t.carl_signals is None for t in stored.turns)
    sent.clear()
    for path, body in (("debrief", {}), ("retry", {"answer_text": "We cut outages by 80% in a quarter."})):
        c.post(f"/api/practice/{sid}/{path}", json=body)
    assert sent and all("strong|partial|missing" not in t and '"strong"' not in t for t in sent)


def test_offline_heuristics_speech_split_and_non_answer_eval() -> None:
    assert not said_too_little("Fully remote") and not said_too_little("O(n)") and said_too_little("Um, hmm. Sorry, pass.")
    assert estimate_carl_heuristic("Fully remote", rubric=GENERAL)["context"] != "missing" and estimate_carl_heuristic("O(n)", rubric=CODING)["result"] == "strong"
    assert set(estimate_carl_heuristic("I did not check empty inputs or duplicates, and I do not know whether it works or passes", rubric=CODING).values()) == {"missing"}
    assert estimate_carl_heuristic("I did not sort it, but it handles empty input and duplicates and passes the sample.", rubric=CODING)["learning"] == "strong"
    script = 'import { splitForSpeech } from "./src/mockery/static/voice_clip.js"; const t = String.fromCharCode(96), p = splitForSpeech("word ".repeat(158) + "do " + t + "foo(a, b)" + t + " here", 800); console.log(JSON.stringify({unbalanced: p.filter(s => (s.split(t).length - 1) % 2 === 1).length, spanWhole: p.some(s => s.includes(t + "foo(a, b)" + t)), longest: Math.max(...p.map(s => s.length)), words: p.join(" ").split(" ").length}));'
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0 and json.loads(proc.stdout) == {"unbalanced": 0, "spanWhole": True, "longest": 792, "words": 162}, proc.stderr
    non_answers = [r for r in metrics.load_jsonl_dataset(ROOT / "evals" / "datasets" / "practice_interviewer.jsonl") if "non_answer" in r["id"]]
    assert len(non_answers) == 3
    for ex in non_answers:
        assert metrics.score_example("practice_interviewer", ex["reference_response"], ex)[0] == 1.0
        off = {**json.loads(ex["reference_response"]), "interviewer_reply": "I have not heard an answer yet, and that is fine. Let me ask something else: what is your favorite color?"}
        assert metrics.score_example("practice_interviewer", json.dumps(off), ex)[0] < 1.0
