"""My questions: the candidate's own saved questions, one hand-editable pack per interview format."""

import json
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mockery.banks import MAX_MY_QUESTIONS, split_pasted_questions
from mockery.server import create_app


def _offline_client(tmp_path: Path) -> TestClient:
    app = create_app(project_root=tmp_path, preload_asr=False)
    app.state.runtime.llm_config.provider, app.state.runtime.llm_config.api_key = "none", ""
    return TestClient(app)


def _mine(client: TestClient, category: str) -> list[dict]:
    return [q for q in client.get(f"/api/banks?category={category}&match_active_jd=false").json()["questions"] if q["mine"]]


def _add(client: TestClient, category: str, text: str, *, as_list: bool = False):
    return client.post("/api/banks/mine", json={"category": category, "text": text, **({"as_list": True} if as_list else {})})


def _start_qs(client: TestClient, **body: object) -> dict:
    return client.post("/api/practice/start", json={"question_source": "bank_only", **body}).json()


@pytest.mark.parametrize(("raw", "expected"), [
    ("", []),
    ("1. Tell me about a missed deadline.\n- Why this role?\n• Describe a conflict.\r\n2) What is 3.5 times 2?", ["Tell me about a missed deadline.", "Why this role?", "Describe a conflict.", "What is 3.5 times 2?"]),
    ("Design a ticketing system.\nAssume a 10 minute on-sale spike.\n\n \nDesign a URL shortener.", ["Design a ticketing system.\nAssume a 10 minute on-sale spike.", "Design a URL shortener."]),
    ("1. First?\n2. Second?\n\n3. Third?\n   Keep this line with it.\n\n-\n- \n***", ["First?", "Second?", "Third?\nKeep this line with it."]),
])
def test_a_pasted_list_splits_per_line_or_per_blank_line(raw: str, expected: list[str]) -> None:
    assert split_pasted_questions(raw) == expected


def test_saved_questions_are_listed_by_format_and_skip_repeats(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    kept = _add(client, "behavioral", "Tell me about closing the Q3 books two days early.\nBe specific.").json()
    assert kept["already_saved"] == 0 and len(kept["added"]) == 1
    assert (kept["added"][0]["title"], kept["added"][0]["prompt"]) == ("Tell me about closing the Q3 books two days early.", "Tell me about closing the Q3 books two days early.\nBe specific.")

    pasted = _add(client, "behavioral", "Describe a conflict with a peer.\n\nTell me about closing the Q3 books   two days early.\nBe specific.", as_list=True).json()
    assert [q["prompt"] for q in pasted["added"]] == ["Describe a conflict with a peer."] and pasted["already_saved"] == 1

    again = _add(client, "behavioral", 'Describe a  conflict with a peer.\nA new one?\nWhat does print("A") output?\nWhat does print("a") output?', as_list=True).json()
    assert [q["prompt"] for q in again["added"]] == ["A new one?", 'What does print("A") output?', 'What does print("a") output?'] and again["already_saved"] == 1
    assert len(_mine(client, "behavioral")) == 5 and _mine(client, "general") == []
    assert any(not q["mine"] for q in client.get("/api/banks?category=behavioral").json()["questions"])

    pack_path = tmp_path / "banks" / "my_behavioral.json"
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert pack["title"] == "My questions" and pack["category"] == "behavioral" and stat.S_IMODE(pack_path.stat().st_mode) == 0o600


def test_saved_questions_lose_contact_details_only(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    saved = _add(client, "general", "Why did Priya Raman at Northwind say to email priya.raman@example.com?\nCall (555) 010-0199 first?", as_list=True).json()
    assert [q["prompt"] for q in saved["added"]] == ["Why did Priya Raman at Northwind say to email [email address removed]?", "Call [phone number removed] first?"]
    assert saved["removed_details"] == ["email address", "phone number"] and "example.com" not in (tmp_path / "banks" / "my_general.json").read_text(encoding="utf-8")


def test_a_saved_question_opens_the_session_as_written_and_is_never_auto_selected(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    own = "Walk me through the Harbor Clinic scheduling rollout.\nWhat would you change?"
    saved_id = _add(client, "behavioral", own).json()["added"][0]["id"]
    picked = _start_qs(client, interview_type="behavioral", question_count=3, selected_question_id=saved_id)
    qs = picked["session"]["questions"]
    assert qs[0]["source"] == "custom" and qs[0]["prompt"] == own and [q["source"] for q in qs[1:]] == ["bank", "bank"] and own in picked["opening_turn"]["text"]
    auto = _start_qs(client, interview_type="behavioral", question_count=6)["session"]["questions"]
    assert len(auto) == 6 and all(q["source"] == "bank" and q["prompt"] != own for q in auto)
    assert all(q["prompt"] != own for q in _start_qs(client, interview_type="general", selected_question_id=saved_id)["session"]["questions"])


def test_removing_a_saved_question(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    added = _add(client, "coding", "Reverse a linked list.\nMerge two sorted arrays.", as_list=True).json()["added"]
    assert client.delete(f"/api/banks/mine/general/{added[0]['id']}").status_code == 404
    assert client.delete(f"/api/banks/mine/coding/{added[0]['id']}").json() == {"ok": True}
    assert [q["prompt"] for q in _mine(client, "coding")] == ["Merge two sorted arrays."]
    for path, code in ((f"coding/{added[0]['id']}", 404), ("behavioral/beh_conflict_01", 404), (f"poetry/{added[1]['id']}", 422)):
        assert client.delete(f"/api/banks/mine/{path}").status_code == code


def test_requests_that_cannot_be_saved_change_nothing(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    assert _add(client, "behavioral", "  \n ").status_code == 422 and _add(client, "poetry", "Why?").status_code == 422
    too_long = _add(client, "behavioral", "x" * 6001)
    assert too_long.status_code == 422 and "6,000" in too_long.json()["detail"]

    full = "\n".join(f"Question number {n}?" for n in range(MAX_MY_QUESTIONS))
    assert len(_add(client, "general", full, as_list=True).json()["added"]) == MAX_MY_QUESTIONS
    over = _add(client, "general", "One more?")
    assert over.status_code == 422 and "Remove some" in over.json()["detail"] and len(_mine(client, "general")) == MAX_MY_QUESTIONS

    broken = tmp_path / "banks" / "my_coding.json"
    broken.write_text("{ not json", encoding="utf-8")
    refused = _add(client, "coding", "Reverse a linked list.")
    assert refused.status_code == 422 and "left untouched" in refused.json()["detail"] and broken.read_text(encoding="utf-8") == "{ not json"
