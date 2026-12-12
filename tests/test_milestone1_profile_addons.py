import asyncio
import io
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mockery.addons import AddonManager
from mockery.banks import QuestionBankStore
from mockery.profiles import CandidateProfileStore, ResumeRedactionPrefs
from mockery.redactor import (
    DetectedSpan, RampartRedactor, clean_job_listing_text,
    extract_document_text, fetch_job_listing, parse_job_title_and_company,
)
from mockery.server import create_app

SYNTHETIC_RESUME = (
    "Jordan Rivera\nAustin, TX | jordan.rivera@example.org | (415) 555-0192 | https://github.com/jrivera-demo\n"
    "742 Evergreen Terrace, Austin, TX 78701\n\nEXPERIENCE\nStaff Software Engineer | Acme Cloud Systems (2021 - Present)\n"
    "- Designed a multi-region event ingestion pipeline handling 250k events/sec in Python, TypeScript, and PostgreSQL.\n"
    "- Reduced p99 latency on Project Nighthawk from 420ms to 65ms using Redis caching and query batching.\n\n"
    "Senior Software Engineer | Northstar Analytics (2018 - 2021)\n- Led migration from monolithic GraphQL service to federated TypeScript microservices.\n\n"
    "EDUCATION\nState University — B.S. Computer Science (2018)\n"
)

SYNTHETIC_JD = (
    "Senior Software Engineer, Full-stack\n\nAbout the role\n"
    "Build responsive TypeScript and React interfaces backed by high-throughput Python and PostgreSQL APIs.\n"
    "You will own end-to-end streaming inference UIs, rate limiting, and distributed observability.\n\nQualifications\n"
    "- 5+ years building production full-stack applications in TypeScript, React, and Python\n"
    "- Strong experience with distributed systems, caching, and web security\n\nEqual Opportunity Employer\n"
    "We are an equal opportunity employer and value diversity at our company. All qualified applicants\n"
    "will receive consideration for employment without regard to race, color, religion, or national origin.\n"
)


def _make_docx(paragraphs: list[str]) -> bytes:
    buf = io.BytesIO()
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


def test_extract_document_text_txt_and_docx() -> None:
    txt = extract_document_text("resume.txt", SYNTHETIC_RESUME.encode())
    docx = extract_document_text("resume.docx", _make_docx(["Jordan Rivera", "Senior Engineer at Acme Cloud Systems"]))
    assert all("Jordan Rivera" in out and "Acme Cloud Systems" in out for out in (txt, docx))


def test_redactor_rules_and_options() -> None:
    r = RampartRedactor()
    res = r.redact(SYNTHETIC_RESUME, keep_location=True, hide_employers_and_schools=False, custom_terms=["Project Nighthawk"], use_rampart=False).redacted_text
    assert all(h not in res for h in ("jordan.rivera@example.org", "415", "github.com/jrivera-demo", "742 Evergreen Terrace", "Jordan Rivera", "Project Nighthawk"))
    assert all(k in res for k in ("Austin", "Acme Cloud Systems", "[EMAIL_1]", "[PHONE_1]", "[CUSTOM_1]"))
    anon = r.redact(SYNTHETIC_RESUME, keep_location=False, hide_employers_and_schools=True, use_rampart=False).redacted_text
    assert all(h not in anon for h in ("Acme Cloud Systems", "State University", "78701"))
    unred = r.redact(SYNTHETIC_RESUME, keep_location=True, custom_terms=["Project Nighthawk"], unredacted_values=["  Project   Nighthawk  "], use_rampart=False).redacted_text
    assert "Project Nighthawk" in unred and "jordan.rivera@example.org" not in unred


def test_redactor_rampart_onnx_if_cached() -> None:
    r = RampartRedactor()
    if not r.is_downloaded():
        pytest.skip("Rampart ONNX model not downloaded in local cache")
    sf = (
        "Jordan Vance\nSan Francisco, CA | jordan.vance@finscale.io | (415) 555-0194 | https://github.com/jordanvance\n\n"
        "EXPERIENCE\nStaff Backend Engineer, FinScale Payments (2022–Present)\n"
        "- Architected a multi-region double-entry ledger handling 48,000 TPS at 99.995% availability.\n"
        "- Led zero-downtime migration from monolithic Postgres settlement tables to sharded Spanner partitions.\n"
    )
    cases = (
        (SYNTHETIC_RESUME, ("Jordan Rivera", "jordan.rivera@example.org"), ("Python", "TypeScript"), ""),
        (sf, ("Jordan Vance",), ("San Francisco, CA", "sharded Spanner", "99.995%"), "[PERSON_NAME_1]\n"),
        ("Alex Rivera | alex@example.com | (206) 555-0111\n\nEXPERIENCE\nSoftware Engineer", ("Alex", "Rivera", "alex@example.com"), ("Software Engineer",), ""),
        ("Elena Rostova\nSeattle, WA | elena@example.com\n\nEXPERIENCE\nStaff Engineer", ("Elena", "Rostova", "elena@example.com"), ("Seattle, WA",), ""),
        ("# Jordan Rivera\nAustin, TX | jordan@example.org\n\nSUMMARY\nJordan Rivera is a Staff Engineer.", ("Jordan", "Rivera", "jordan@example.org"), ("Austin, TX", "Staff Engineer"), ""),
    )
    for sample, hide, keep, prefix in cases:
        res = r.redact(sample, keep_location=True, hide_employers_and_schools=False, use_rampart=True)
        assert res.engine == "rampart+rules" and res.redacted_text.startswith(prefix)
        assert all(s not in res.redacted_text for s in hide) and all(k in res.redacted_text for k in keep)


def test_redactor_header_name_not_suppressed_by_early_rampart_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    r = RampartRedactor()
    sample = "Jordan Vance\nSan Francisco, CA | jordan.vance@finscale.io | (415) 555-0194\n\nSUMMARY\nJordan Vance builds payment ledgers.\n"
    monkeypatch.setattr(r, "is_downloaded", lambda: True)
    monkeypatch.setattr(r, "_run_rampart_onnx", lambda _text: [DetectedSpan(17, 26, "PERSON_NAME", "rampart")])
    r._session = object()
    res = r.redact(sample, keep_location=True, use_rampart=True)
    assert res.engine == "rampart+rules" and "Jordan Vance" not in res.redacted_text and res.redacted_text.count("[PERSON_NAME_1]") == 2 and "San Francisco, CA" in res.redacted_text


def test_jd_cleaner_and_ssrf_guard() -> None:
    cleaned = clean_job_listing_text(SYNTHETIC_JD)
    assert "Build responsive TypeScript" in cleaned and "Equal Opportunity Employer" not in cleaned
    title, company = parse_job_title_and_company("Job Application for Senior Software Engineer, Full-stack at ExampleCo", url="https://job-boards.greenhouse.io/exampleco/jobs/12345", text=cleaned)
    assert "Senior Software Engineer" in title and company.lower() == "exampleco"
    for bad in ("file:///etc/passwd", "http://127.0.0.1:8765/api/status", "http://localhost:8080/internal", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.1/secret"):
        with pytest.raises(ValueError):
            asyncio.run(fetch_job_listing(bad))


def test_question_banks_and_jd_ranking(tmp_path: Path) -> None:
    custom_dir = tmp_path / "banks"
    custom_dir.mkdir(parents=True)
    (custom_dir / "custom_test.json").write_text(json.dumps({
        "pack_id": "custom_test", "title": "Custom Test Pack", "category": "behavioral",
        "questions": [{"id": "custom_01", "competency": "Ownership", "levels": ["L5", "L6"], "prompt": "Tell me about a time you built a streaming inference UI.", "jd_tags": ["typescript", "react", "streaming", "inference"]}],
    }), encoding="utf-8")
    store = QuestionBankStore(user_banks_dir=custom_dir)
    assert {"behavioral_leadership_core", "system_design_core", "coding_practical_core", "custom_test"} <= {p["pack_id"] for p in store.list_packs()}
    beh, sd, coding = (store.list_questions(category=c) for c in ("behavioral", "system_design", "coding"))
    assert (len(beh), len(sd), len(coding)) == (21, 10, 8) and store.list_questions(category="system_design", jd_text=SYNTHETIC_JD)[0]["jd_relevance_score"] > 0

    lead = store.list_questions(level="Lead")
    assert lead and all("Lead" in q.get("levels", []) for q in lead) and [q["id"] for q in store.list_questions(level="L6")] == [q["id"] for q in lead]
    assert next(q for q in lead if q["id"] == "custom_01")["levels"] == ["Senior", "Lead"]
    all_qs = beh + sd + coding
    titles = [q["title"] for q in all_qs if q["id"] != "custom_01"]
    assert all(titles) and len(set(titles)) == len(titles) and not any(code in q.get("levels", []) for q in all_qs for code in ("L4", "L5", "L6", "L7", "EM"))


def test_profile_store_permissions_and_llm_safety(tmp_path: Path) -> None:
    store = CandidateProfileStore(tmp_path / "profiles", RampartRedactor())
    assert store.set_resume(filename="jordan.txt", raw_text=SYNTHETIC_RESUME, prefs=ResumeRedactionPrefs(use_rampart=False)).redacted_count >= 4
    llm_resume, pub = store.resume_for_llm(), store.public_dict()
    assert "jordan.rivera@example.org" not in llm_resume and "Jordan Rivera" not in llm_resume and "Acme Cloud Systems" in llm_resume
    assert pub["resume"] is not None and "raw_text" not in pub["resume"] and stat.S_IMODE(os.stat(store.profile_path).st_mode) == 0o600


def test_milestone1_rest_api_endpoints(tmp_path: Path) -> None:
    def _ok(res):
        assert res.status_code == 200, res.text
        return res.json()

    with TestClient(create_app(project_root=tmp_path, preload_asr=False)) as client:
        st = _ok(client.get("/api/status"))
        assert st["profile_summary"]["has_resume"] is False and st["addons"]["modules_map"]["practice_mode"] is True
        docx = _make_docx(["Jordan Rivera", "Austin, TX | jordan.rivera@example.org | (415) 555-0192", "Senior Software Engineer | Acme Cloud Systems (2020 - Present)"])
        res_r = _ok(client.post("/api/profile/resume/file", files={"file": ("jordan_resume.docx", docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}))["resume"]
        assert res_r["filename"] == "jordan_resume.docx" and "raw_text" not in res_r and "jordan.rivera@example.org" not in res_r["redacted_text"]
        red_text = _ok(client.post("/api/profile/resume/redact", params={k: res_r[k] for k in ("doc_id", "revision")}, json={"keep_location": True, "hide_employers_and_schools": True, "custom_terms": ["Senior"], "unredacted_values": [], "use_rampart": False}))["resume"]["redacted_text"]
        assert "Acme Cloud Systems" not in red_text and "[CUSTOM_1]" in red_text

        assert client.post("/api/profile/jd", json={"url": "http://127.0.0.1/admin"}).status_code == 400
        jd_data = _ok(client.post("/api/profile/jd", json={"title": "Senior Software Engineer, Full-stack", "company": "ExampleCo", "text": SYNTHETIC_JD, "target_level": "L5"}))
        jd_id = jd_data["imported_jd"]["id"]
        assert jd_data["active_jd_id"] == jd_id and "Equal Opportunity Employer" not in jd_data["imported_jd"]["text"]
        banks = _ok(client.get("/api/banks?category=system_design&match_active_jd=true"))
        assert banks["matched_jd_id"] == jd_id and len(banks["questions"]) == 10
        assert _ok(client.post("/api/addons/modules", json={"modules": {"coding_studio": False}}))["modules_map"]["coding_studio"] is False
        assert AddonManager(tmp_path, RampartRedactor()).status_dict()["modules_map"]["coding_studio"] is False
        _ok(client.delete(f"/api/profile/jd/{jd_id}"))
        _ok(client.delete("/api/profile/resume", params=client.get("/api/status").json()["profile_summary"]["resume_version"]))
        final = _ok(client.get("/api/profile"))
        assert final["resume"] is None and final["job_listings"] == []


def test_codex_security_and_correctness_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = RampartRedactor()
    res = r.redact(SYNTHETIC_RESUME, keep_location=False, custom_terms=["example.org"], use_rampart=False)
    assert all(tok not in res.redacted_text for tok in ("jordan.rivera@", "example.org", "Austin, TX"))
    store = CandidateProfileStore(tmp_path / "profiles", r)
    store.set_resume(filename="jordan.txt", raw_text=SYNTHETIC_RESUME, prefs=ResumeRedactionPrefs(use_rampart=False))
    pub = store.public_dict()
    spans = pub["resume"]["spans"]
    assert spans and all("original" not in sp and "display_value" in sp for sp in spans) and "jordan.rivera@example.org" not in json.dumps(pub)

    email_id = next(sp["id"] for sp in spans if sp["label"] == "EMAIL")
    toggled = store.toggle_span_redaction(email_id)
    assert toggled is not None and "jordan.rivera@example.org" in toggled.redacted_text
    toggled_back = store.toggle_span_redaction(email_id)
    assert toggled_back is not None and "jordan.rivera@example.org" not in toggled_back.redacted_text

    orig_redact = store.redactor.redact
    monkeypatch.setattr(store.redactor, "redact", lambda text, **kw: (store.clear_resume(), orig_redact(text, **kw))[1])
    store.update_redaction_prefs(ResumeRedactionPrefs(hide_employers_and_schools=True, use_rampart=False))
    assert store.state.resume is None

    with TestClient(create_app(project_root=tmp_path / "app", preload_asr=False)) as client:
        assert client.get("/api/profile", headers={"host": "attacker.example.com"}).status_code == 403
        assert client.get("/api/profile", headers={"host": "127.0.0.1:8765"}).status_code == 200
