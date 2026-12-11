import io
import json
import random
import string
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mockery.llm import _extract_json_object
from mockery.practice import estimate_carl_heuristic
from mockery.profiles import _mask_pii_preview
from mockery.prompts import render_prompt_template
from mockery.redactor import RampartRedactor, _resolve_public_http_url, extract_document_text
from mockery.server import create_app
from mockery.state_machines import validate_practice_invariants

_CHARS = string.ascii_letters + string.digits + " \n\t{}[]\"'\\/:;,.!?@#$%^&*()-_+=<>`~éñü🚀•—–"
_DIMS = ("context", "action", "result", "learning")


def _rstr(rng: random.Random, lo: int = 0, hi: int = 80) -> str:
    return "".join(rng.choice(_CHARS) for _ in range(rng.randint(lo, hi)))


def test_fuzz_extract_json_object_adversarial_inputs() -> None:
    rng, t0 = random.Random(20261121), time.perf_counter()
    for i in range(250):
        payload = {"id": f"k_{i}", "text": _rstr(rng, 0, 60), "nested": {"ok": rng.choice([True, False]), "nums": [rng.randint(-999, 999) for _ in range(3)]}}
        raw = json.dumps(payload, ensure_ascii=False)
        env = rng.choice([
            raw, f"```json\n{raw}\n```", f"<think>reasoning with {{fake: 'braces'}} and [1,2]</think>\n{raw}",
            f"Sure, here is the JSON:\n{raw}\nHope that helps!", f"<think>nested <think> inner</think>\n```JSON\n{raw}\n```\nTrailing note.",
        ])
        got = _extract_json_object(env)
        assert isinstance(got, dict) and got["id"] == payload["id"]

    hostile = [
        "", "   \n\t  ", "[]", "12345", '"just a string"', "{", "}" * 500, "{" * 250, "<think>" + "a" * 5000,
        "<think>a</think>" * 100 + '{"ok": 1}', '{"a": "unescaped "quote" inside"}', '{"a": 1, "b": }',
        "```json\n{truncated", '{"emoji": "🔥", "null": "\x00"}', *(_rstr(rng, 0, 200) for _ in range(250)),
    ]
    for raw in hostile:
        try:
            assert _extract_json_object(raw) is not None or raw.strip() == "null"
        except (json.JSONDecodeError, ValueError, RecursionError):
            pass
    assert (time.perf_counter() - t0) < 2.5


def test_fuzz_redactor_overlapping_pii_custom_terms_and_doc_extract() -> None:
    rng, redactor, t0 = random.Random(424242), RampartRedactor(), time.perf_counter()
    terms = ("", "   ", "[a-z]+", "(unclosed", "C++", "foo\\bar", ".*?", "FinScale", "Project$Alpha^2", "a" * 120)

    for i in range(180):
        email, phone = f"user.{i}@example-corp{i % 7}.io", f"(415) 555-{1000 + (i % 8999)}"
        ssn = f"{100 + (i % 700):03d}-{10 + (i % 80):02d}-{1000 + (i % 8999):04d}"
        custom = rng.choice(terms)
        parts = [
            f"Jordan Vance {i}" if rng.random() < 0.7 else _rstr(rng, 2, 24),
            f"San Francisco, CA | {email} | {phone} | https://github.com/dev{i}/repo?email={email}",
            f"Tax ID {ssn} | IP 192.168.1.{i % 250}",
            f"Worked on {custom} building distributed ledgers." if custom.strip() else "Built APIs.", _rstr(rng, 0, 120),
        ]
        rng.shuffle(parts)
        raw_text = "\n".join(parts)
        res = redactor.redact(
            raw_text, keep_location=rng.choice([True, False]), hide_employers_and_schools=rng.choice([True, False]),
            custom_terms=[custom] if custom else [], unredacted_values=[], use_rampart=False,
        )
        assert isinstance(res.redacted_text, str) and all(sec not in res.redacted_text for sec in (email, phone, ssn))
        prev_end = -1
        for sp in sorted(res.spans, key=lambda s: (s["start"], s["end"])):
            assert 0 <= sp["start"] < sp["end"] <= len(raw_text) and sp["start"] >= prev_end
            prev_end = sp["end"]
            masked = _mask_pii_preview(sp.get("value", ""), sp.get("label", ""))
            assert isinstance(masked, str) and masked

    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("word/document.xml", "<w:document><unclosed>")
    for fname, raw_bytes in (
        ("", b""), ("empty.pdf", b""), ("corrupt.pdf", b"%PDF-1.7\n\x00\xffbroken-stream-not-a-pdf"),
        ("truncated.pdf", b"%PDF-"), ("corrupt.docx", b"PK\x03\x04not-a-real-zip"), ("badxml.docx", bad_zip.getvalue()),
        ("weird.rtf", b"{\\rtf1\\ansi \\par Hello \\u1234? {{{}}}"), ("binary.txt", bytes(rng.getrandbits(8) for _ in range(512))),
        ("ligatures.txt", "ef\ufb01cient work\ufb02ow \x00 null".encode()),
    ):
        try:
            assert isinstance(extract_document_text(fname, raw_bytes), str)
        except ValueError:
            pass

    for bad_url in (
        "", "file:///etc/passwd", "javascript:alert(1)", "gopher://127.0.0.1:6379/_INFO", "http://localhost/jobs",
        "http://localhost.localdomain:8080/a", "http://127.0.0.1/admin", "http://[::1]/secret",
        "http://169.254.169.254/latest/meta-data/", "http://10.0.0.1/internal", "http://192.168.1.1/router",
        "http://0.0.0.0/", "http://user:pass@example.com/job", "https://service.local/job", "https://db.internal/job",
    ):
        with pytest.raises(ValueError):
            _resolve_public_http_url(bad_url)
    assert (time.perf_counter() - t0) < 4.0


def test_fuzz_prompt_template_and_carl_monotonicity() -> None:
    rng = random.Random(9001)
    pick = rng.choice
    for _ in range(200):
        a, b = pick(["{b}", "{{b}}", "\\1 $1 {c}", _rstr(rng, 0, 40)]), pick(["{a}", '{"json": 1}', _rstr(rng, 0, 40)])
        assert render_prompt_template('{"schema": true} A={a} B={b}', ("a", "b"), a=a, b=b) == f'{{"schema": true}} A={a} B={b}'

    rank = {"missing": 0, "partial": 1, "strong": 2}
    corpus = (
        "", "uh yeah", "No metrics here just chatting.",
        "When I led the legacy Postgres migration at my company, I designed dual-write verification.",
        "Latency dropped by 45% from 180 ms to 99 ms across 50k rps.",
        "I learned to always run shadow diffs first and turned it into a team template.",
    )
    for _ in range(150):
        carl = dict.fromkeys(_DIMS, "missing")
        for _ in range(6):
            nxt = estimate_carl_heuristic(f"{pick(corpus)} {_rstr(rng, 0, 40)}", existing=carl)
            assert all(nxt[d] in rank and rank[nxt[d]] >= rank[carl[d]] for d in _DIMS)
            carl = nxt


def _wire_flaky_llm(llm: Any, rng: random.Random) -> None:
    pick = rng.choice

    def _wrap(prob: float, label: str, fn):
        async def _inner(**kw: Any) -> Any:
            if rng.random() < prob:
                raise RuntimeError(f"Fuzzed LLM outage on {label}")
            return fn(**kw)
        return _inner

    def _debrief(**kw: Any) -> dict[str, Any]:
        qid = (kw.get("questions") or [{"id": "pq_0"}])[0]["id"]
        return {
            "overall_encouragement": "Great fuzz rep!", "top_strengths": ["Clear thinking"], "carl_primer": "CARL structures impact.",
            "question_reviews": [{"question_id": qid, "title": "Fuzz Q", "prompt": "Prompt", "carl": {"context": "strong", "action": "partial", "result": "missing", "learning": "missing"}, "strength": "Good start.", "coaching_tip": "Add result.", "carl_reframe": "I reduced latency by [X%]."}],
            "retry_drill": {"question_id": qid, "focus": "Result", "prompt": "Quantify in 45s."},
        }

    stubs = {
        "generate_practice_plan": (0.2, lambda **kw: (
            [{"id": f"pq_{i}_{rng.randint(1, 999)}", "source": "bank", "category": kw.get("interview_type") or "behavioral",
              "title": f"Fuzz Q{i}", "competency": "Systems", "prompt": f"Solve fuzz scenario {i}."}
             for i in range(max(1, min(4, int(kw.get("question_count") or 2))))],
            "Welcome to fuzz practice.",
        )),
        "generate_practice_interviewer_reply": (0.25, lambda **_: {
            "interviewer_reply": "Tell me more about the latency tradeoff.", "should_advance": pick([True, False]),
            "carl_signals": {d: pick(["strong", "partial", "missing"]) for d in _DIMS},
            "coach_nudge": {"tone": pick(["encourage", "tip"]), "message": "Keep going!"},
        }),
        "generate_practice_hint": (0.25, lambda **_: "Focus on the bottleneck first."),
        "generate_practice_debrief": (0.25, _debrief),
        "evaluate_practice_retry": (0.25, lambda **_: {
            "encouragement": "Nice retry!", "what_improved": "Stronger metric.", "one_more_polish": "Add learning.",
            "carl_after": {"context": "strong", "action": "strong", "result": "strong", "learning": "partial"},
        }),
    }
    for attr, (prob, fn) in stubs.items():
        setattr(llm, attr, _wrap(prob, attr, fn))


def _fuzz_request(client: TestClient, rng: random.Random, op: str, sid: str, step: int) -> Any:
    pick = rng.choice
    if op == "turn":
        return client.post(f"/api/practice/{sid}/turn", json={
            "text": pick(["", "   ", _rstr(rng, 1, 180), "```js\nwhile(1){}\n```"]), "expected_question_id": pick([None, "stale_qid_999"]),
            "workspace_context": pick([None, {"code": "```py\nprint(1)\n```", "language": "python;rm -rf /"}, {"diagram_graph": {"nodes": [{"id": "n1", "x": -9999, "y": 99999}], "edges": []}}]),
        })
    if op == "workspace":
        nodes = [{"id": f"n{k}", "type": pick(["service", "db", "unknown_type", ""]), "label": pick(["<script>alert(1)</script>", _rstr(rng, 0, 120)]), "note": _rstr(rng, 0, 200), "x": pick([-500, 0, 420, 99999, "bad_x"]), "y": pick([-200, 100, 99999, None])} for k in range(pick([0, 3, 60]))]
        edges = [{"id": f"e{k}", "from": "n0", "to": pick(["n0", "n1", "missing"]), "label": _rstr(rng, 0, 90)} for k in range(pick([0, 4, 25]))]
        return client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"diagram_graph": {"version": 1, "nodes": nodes, "edges": edges}, "diagram_summary": _rstr(rng, 0, 300), "code": f"````\n{_rstr(rng, 0, 400)}\n````", "language": pick(["javascript", "python", "../../../etc/passwd"]), "test_output": _rstr(rng, 0, 200)}})
    if op == "export_md":
        return client.get(f"/api/practice/{sid}/markdown")
    if op == "delete":
        return client.delete(f"/api/practice/sessions/{sid}")
    if op == "profile_file":
        fname, payload = pick([("corrupt.pdf", b"%PDF-1.7\n\x00\xffcorrupt"), ("bad.docx", b"PK\x03\x04broken"), ("ok.txt", f"Taylor Kim\ntaylor.{step}@corp.io | 415-555-0144\nBuilt ledgers.".encode())])
        return client.post("/api/profile/resume/file", files={"file": (fname, payload, "application/octet-stream")})
    if op == "asr_pcm":
        return client.post("/api/asr/transcribe", content=bytes(rng.getrandbits(8) for _ in range(pick([0, 1, 3, 17, 640]))), headers={"Content-Type": "application/octet-stream"})
    simple = {
        "hint": (f"/api/practice/{sid}/hint", {}),
        "next": (f"/api/practice/{sid}/next", {"expected_question_id": pick([None, "wrong_id"])}),
        "debrief": (f"/api/practice/{sid}/debrief", None),
        "retry": (f"/api/practice/{sid}/retry", {"answer_text": pick(["", _rstr(rng, 5, 160)])}),
        "profile_paste": ("/api/profile/resume/text", {"filename": pick(["", "../../evil.pdf", "resume.txt"]), "text": f"Alex Rivera\nalex.{step}@acme.dev | (415) 555-0199\n{_rstr(rng, 0, 120)}"}),
        "profile_prefs": ("/api/profile/resume/redact", {"keep_location": pick([True, False]), "hide_employers_and_schools": pick([True, False]), "custom_terms": [pick(["[a-z(", "C++", "Acme", "", ".*"])], "unredacted_values": [pick(["", "alex@acme.dev"])], "use_rampart": False}),
        "profile_jd": ("/api/profile/jd", pick([{"url": "http://127.0.0.1/secret", "text": ""}, {"url": "http://169.254.169.254/latest/meta-data/", "text": ""}, {"title": "Staff Eng", "company": "Stripe", "text": _rstr(rng, 0, 180)}])),
    }
    url, body = simple[op]
    return client.post(url, json=body) if body is not None else client.post(url)


def test_fuzz_stateful_practice_api_profile_and_asr_endpoints(tmp_path: Path) -> None:
    rng = random.Random(1337)
    pick = rng.choice
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    _wire_flaky_llm(rt.llm, rng)
    ops = ("start", "turn", "workspace", "hint", "next", "debrief", "retry", "export_md", "delete", "profile_paste", "profile_file", "profile_prefs", "profile_jd", "asr_pcm")
    weights = (14, 24, 18, 10, 12, 12, 12, 8, 6, 8, 6, 8, 6, 8)
    sids: list[str] = []

    with TestClient(app, raise_server_exceptions=False) as client:
        for step in range(180):
            op = rng.choices(ops, weights=weights, k=1)[0]
            if op == "start" or not sids:
                res = client.post("/api/practice/start", json={
                    "role_title": pick(["", "Staff Engineer", "<img src=x onerror=alert(1)>", "A" * 240]),
                    "interview_type": pick(["behavioral", "system_design", "coding", "general"]),
                    "question_source": pick(["mixed", "bank_only", "resume_jd_tailored"]),
                    "target_level": pick(["L4", "L5", "L6", "L7", "EM"]), "question_count": rng.randint(1, 4),
                })
                if res.status_code == 200:
                    sids.append(res.json()["session"]["id"])
            else:
                sid = pick(sids)
                res = _fuzz_request(client, rng, op, sid, step)
                if op == "delete" and res.status_code == 200 and sid in sids:
                    sids.remove(sid)
            assert res.status_code != 500, f"Raw 500 on {op} step {step}: {res.text}"
            if res.status_code == 503:
                assert res.json().get("detail"), f"Non-structured 503 on {op} step {step}"

        for sid in list(sids):
            if (sess := rt.practice_store.get(sid)) is not None:
                assert validate_practice_invariants(sess) == [] and sess.phase != "debriefing"
                md = sess.to_markdown()
                assert isinstance(md, str) and md
