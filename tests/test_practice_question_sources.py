"""Where a Practice session's questions come from: the format's own bank, the level
picked on Home, and (optionally) one question the candidate wrote themselves."""

from pathlib import Path

from fastapi.testclient import TestClient

from mockery.levels import normalize_level
from mockery.practice import PracticeConfig, PracticeQuestionItem, PracticeSession
from mockery.practice_conversation import _format_question_plan
from mockery.server import create_app


def _offline_client(tmp_path: Path) -> TestClient:
    app = create_app(project_root=tmp_path, preload_asr=False)
    app.state.runtime.llm_config.provider, app.state.runtime.llm_config.api_key = "none", ""
    return TestClient(app)


def _start(client: TestClient, **body: object) -> dict:
    res = client.post("/api/practice/start", json=body)
    assert res.status_code == 200, res.text
    return res.json()


def test_ladder_codes_fold_onto_role_neutral_seniority() -> None:
    assert [normalize_level(c) for c in ("L4", "l5", "L6", "L7", "EM")] == ["Mid", "Senior", "Lead", "Lead", "Manager"]
    assert normalize_level(" senior ") == "Senior" and normalize_level("Senior (L5)") == "Senior (L5)"
    assert PracticeConfig(target_level="L6").target_level == "Lead" and PracticeConfig(target_level="").target_level == "Senior"


def test_general_sessions_draw_only_from_the_general_bank(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    general = client.get("/api/banks?category=general&match_active_jd=false").json()["questions"]
    general_ids = {q["id"] for q in general}
    assert {"gen_company_01", "gen_future_01"} <= general_ids and all(q["category"] == "general" for q in general)
    qs = _start(client, interview_type="general", question_source="bank_only", question_count=4)["session"]["questions"]
    assert len(qs) == 4 and {q["bank_question_id"] for q in qs} <= general_ids and all(q["category"] == "general" and not (q["starter_code"] or q["core_requirements"]) for q in qs)


def test_blank_role_and_level_start_role_neutral(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    data = _start(client, interview_type="behavioral")
    opening = data["opening_turn"]["text"]
    assert data["session"]["role_title"] == "General role" and data["session"]["config"]["target_level"] == "Senior"
    assert "at the Senior level" in opening and "General role" not in opening and "Software Engineer" not in opening
    legacy = _start(client, role_title="Charge Nurse", interview_type="behavioral", target_level="EM")
    assert legacy["session"]["config"]["target_level"] == "Manager" and "for Charge Nurse (Manager)" in legacy["opening_turn"]["text"]


def test_custom_question_opens_the_session_verbatim(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    own = "Design a ticketing system for a 60,000 seat stadium.\nAssume a 10 minute on-sale spike."
    design = _start(client, interview_type="system_design", selected_question_id="sd_feed_01", custom_question=own)
    qs = design["session"]["questions"]
    assert len(qs) == 1 and (qs[0]["source"], qs[0]["bank_question_id"], qs[0]["prompt"], qs[0]["category"]) == ("custom", None, own, "system_design")
    assert qs[0]["title"] == "Design a ticketing system for a 60,000 seat stadium." and own in design["opening_turn"]["text"]
    beh = _start(client, interview_type="behavioral", question_source="bank_only", question_count=3, custom_question="Tell me about the time you closed the Q3 books two days early.")["session"]["questions"]
    assert [q["source"] for q in beh] == ["custom", "bank", "bank"]
    assert client.post("/api/practice/start", json={"interview_type": "coding", "custom_question": "x" * 6001}).status_code == 422


def test_custom_question_loses_contact_details_and_nothing_else(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    own = (
        "Priya Raman at Northwind asked me this in the Lisbon onsite: design a rate limiter for 10.0.0.1 behind https://api.example.com handling 1,000,000 requests a day.\n"
        "Follow up with her at priya.raman@example.com or (555) 010-0199. Reference 123-45-6789, card 4111 1111 1111 1111."
    )
    started = _start(client, interview_type="system_design", custom_question=own)
    prompt, opening = started["session"]["questions"][0]["prompt"], started["opening_turn"]["text"]
    assert all(g not in prompt and g not in opening for g in ("priya.raman@example.com", "(555) 010-0199", "123-45-6789", "4111 1111 1111 1111"))
    assert all(k in prompt for k in ("Priya Raman", "Northwind", "Lisbon", "10.0.0.1", "https://api.example.com", "1,000,000", "[email address removed]", "[phone number removed]"))
    assert started["removed_details"] == ["email address", "phone number", "Social Security number", "card number"]
    plain = "Tell me about the time you cut 2024 onboarding from 14 days to 9 for 300 new hires."
    untouched = _start(client, interview_type="behavioral", question_source="bank_only", custom_question=plain)
    assert untouched["session"]["questions"][0]["prompt"] == plain and untouched["removed_details"] == []


def test_system_design_level_bar_reaches_the_interviewer_plan(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    mid, lead = (_start(client, interview_type="system_design", question_source="bank_only", target_level=lvl, selected_question_id="sd_feed_01")["session"]["questions"][0] for lvl in ("Mid", "Lead"))
    assert mid["level_bar"] and lead["level_bar"] and mid["level_bar"] != lead["level_bar"]
    session = PracticeSession(config=PracticeConfig(interview_type="system_design", target_level="Lead"), questions=[PracticeQuestionItem.model_validate(lead)])
    assert f"Depth expected at Lead level: {lead['level_bar']}" in _format_question_plan(session)


def _spy_on_llm(client: TestClient) -> list[str]:
    llm = client.app.state.runtime.llm
    llm.config.provider, llm.config.api_key = "openai", "test-key"
    assert llm.config.is_configured
    asked: list[str] = []

    async def _fake(*, system: str, user: str, **_: object) -> str:
        asked.append(user)
        return '{"opening": "Welcome.", "questions": [{"title": "Ledger Migration", "competency": "Ownership", "prompt": "Tell me about the ledger migration."}]}'

    llm._complete_text = _fake  # type: ignore[method-assign]
    return asked


def test_nothing_to_tailor_means_no_llm_call_and_bank_questions(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    asked = _spy_on_llm(client)
    for source in ("mixed", "resume_jd_tailored"):
        qs = _start(client, role_title="Charge Nurse", interview_type="behavioral", question_source=source)["session"]["questions"]
        assert qs and {q["source"] for q in qs} == {"bank"}
    assert asked == []


def test_a_job_listing_is_enough_to_tailor(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    asked = _spy_on_llm(client)
    assert client.post("/api/profile/jd", json={"title": "Charge Nurse", "company": "Example Health", "text": "Lead a 24-bed surgical unit and coordinate staffing across shifts."}).status_code == 200
    qs = _start(client, interview_type="behavioral", question_source="resume_jd_tailored")["session"]["questions"]
    assert len(asked) == 1 and "surgical unit" in asked[0] and "tailored" in {q["source"] for q in qs}


def test_a_question_picked_under_another_format_is_not_carried_over(tmp_path: Path) -> None:
    client = _offline_client(tmp_path)
    design_id = client.get("/api/banks?category=system_design&match_active_jd=false").json()["questions"][0]["id"]
    sess = _start(client, interview_type="general", question_source="bank_only", selected_question_id=design_id)["session"]
    assert {q["category"] for q in sess["questions"]} == {"general"} and sess["config"]["selected_question_id"] is None
