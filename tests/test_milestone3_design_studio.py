from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

from evals.metrics import build_user_prompt_for_example, load_jsonl_dataset, render_system_prompt_for_example, score_practice_interviewer_reply, score_practice_retry_eval
from fastapi.testclient import TestClient

from mockery.practice import PracticeConfig, PracticeQuestionItem, PracticeSession
from mockery.practice_conversation import MAX_PRACTICE_CONVERSATION_CHARS, PRACTICE_CONVERSATION_VERSION, PracticeConversation, PracticeConversationMessage, build_practice_turn_messages, commit_practice_conversation_turn
from mockery.rubrics import CODING, SYSTEM_DESIGN
from mockery.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sd_client(tmp_path: Path, *, configured: bool = False) -> tuple[TestClient, Any]:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.llm_config.provider, rt.llm_config.api_key = ("openai", "test-key") if configured else ("none", "")
    return TestClient(app), rt


def _start_sd(client: TestClient, **overrides: Any) -> tuple[dict[str, Any], str, dict[str, Any]]:
    payload = {"role_title": "Senior Backend Engineer", "company": "Acme", "interview_type": "system_design", "question_source": "bank_only", "target_level": "L5", "selected_question_id": "sd_ai_stream_01", **overrides}
    if "custom_question" in overrides and "selected_question_id" not in overrides:
        payload.pop("selected_question_id", None)
    res = client.post("/api/practice/start", json=payload)
    assert res.status_code == 200
    sess = res.json()["session"]
    return sess, sess["id"], sess["questions"][0]


def _wire_sd_llm(rt: Any, *, signals: dict[str, str], q_ref: dict[str, Any] | None = None) -> dict[str, list[Any]]:
    seen: dict[str, list[Any]] = {"messages": [], "hint": [], "debrief": []}

    async def _fake_msgs(messages: Any, **_kw: Any) -> str:
        seen["messages"].append(list(messages))
        return json.dumps({
            "interviewer_reply": "Assume 50k peak RPS and p99 under 200ms. How will you partition writes?",
            "should_advance": False, "carl_signals": signals,
            "coach_nudge": {"tone": "tip", "message": "Good clarifying question on scale — now sketch the write path and partition key."},
        })

    async def _fake_text(*, user: str, operation: str = "", **_kw: Any) -> str:
        if operation == "practice_hint":
            seen["hint"].append(user)
            return "Think about what happens when a client reconnects mid-stream."
        if operation == "practice_debrief" and q_ref is not None:
            seen["debrief"].append(user)
            return json.dumps({
                "overall_encouragement": "Solid design reasoning.", "top_strengths": ["Clear streaming architecture."],
                "carl_primer": "Requirements -> Architecture -> Scale -> Tradeoffs.",
                "question_reviews": [{"question_id": q_ref["id"], "title": q_ref["title"], "prompt": q_ref["prompt"], "carl": {"requirements": "strong", "architecture": "strong", "scale": "partial", "tradeoffs": "partial"}, "strength": "Good scoping.", "coaching_tip": "Quantify buffer retention.", "carl_reframe": "Name the exact tradeoff on buffer TTL."}],
                "retry_drill": {"question_id": q_ref["id"], "focus": "Defend One Bottleneck & Tradeoff (45s)", "prompt": "Defend your reconnect buffer tradeoff in 45 seconds."},
            })
        return "{}"

    rt.llm._complete_messages, rt.llm._complete_text = _fake_msgs, _fake_text  # type: ignore[method-assign]
    return seen


def test_system_design_playbook_workspace_roundtrip_and_markdown(tmp_path: Path, monkeypatch: Any) -> None:
    client, rt = _sd_client(tmp_path)
    seen_diagrams, orig_reply = [], rt.llm.generate_practice_interviewer_reply
    async def _spy_reply(**kw: Any):
        if (summary := (kw.get("workspace_context") or {}).get("diagram_summary")):
            seen_diagrams.append(str(summary))
        return await orig_reply(**kw)
    monkeypatch.setattr(rt.llm, "generate_practice_interviewer_reply", _spy_reply)

    sess, sid, q0 = _start_sd(client, role_title="Staff Full-Stack Engineer", company="Acme AI")
    assert not sess["workspace_context"].get("diagram_graph") and len(sess["questions"]) == 1
    assert q0["bank_question_id"] == "sd_ai_stream_01" and len(q0["core_requirements"]) >= 3 and len(q0["deep_dives"]) >= 2

    graph = {
        "version": 1,
        "nodes": [
            {"id": "n_cli", "type": "client", "label": "Web App", "note": "SSE client", "x": 36, "y": 120},
            {"id": "n_gw", "type": "gateway", "label": "Edge Gateway", "note": "Auth + Rate limit", "x": 240, "y": 120},
            {"id": "n_buf", "type": "queue", "label": "Redis Streams", "note": "Token resume buffer", "x": 468, "y": 120},
        ],
        "edges": [{"id": "e_1", "from": "n_cli", "to": "n_gw", "label": "HTTPS / SSE"}, {"id": "e_2", "from": "n_gw", "to": "n_buf", "label": "Resume offset"}],
    }
    summary = "System Design Whiteboard (3 components, 2 connections):\nComponents:\n- [Client] Web App — SSE client\n- [API Gateway] Edge Gateway — Auth + Rate limit\n- [Queue] Redis Streams — Token resume buffer\nData Flows:\n- Web App -> Edge Gateway (HTTPS / SSE)\n- Edge Gateway -> Redis Streams (Resume offset)"
    notes = "API: POST /v1/chats/{id}/messages -> SSE stream\nSchema: messages(chat_id, msg_id, parent_id, content) PK(chat_id, msg_id)\nMath: 50k concurrent streams * 20 tok/s = 1M tok/s fan-out"
    assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"diagram_graph": graph, "diagram_summary": summary, "design_notes": notes, "checked_requirements": [q0["core_requirements"][0]]}}).status_code == 200

    loaded = client.get(f"/api/practice/sessions/{sid}")
    ws = loaded.json()["session"]["workspace_context"]
    assert loaded.status_code == 200 and len(ws["diagram_graph"]["nodes"]) == 3 and len(ws["diagram_graph"]["edges"]) == 2
    assert ws["design_notes"] == notes and ws["checked_requirements"] == [q0["core_requirements"][0]]

    assert client.post(f"/api/practice/{sid}/turn", json={"text": "Please review my current System Design whiteboard diagram.", "expected_question_id": q0["id"]}).status_code == 200
    assert seen_diagrams and "Redis Streams" in seen_diagrams[-1]
    assert client.post(f"/api/practice/{sid}/debrief").status_code == 200
    md = client.get(f"/api/practice/{sid}/markdown")
    assert md.status_code == 200 and all(s in md.text for s in ("## System Design Whiteboard Summary", "Edge Gateway -> Redis Streams (Resume offset)", "## System Design Notes (API / Schema / Math)", "POST /v1/chats/{id}/messages"))
    off = client.post("/api/addons/modules", json={"modules": {"system_design_studio": False}})
    assert off.status_code == 200 and off.json()["modules_map"]["system_design_studio"] is False


def test_design_studio_js_pure_helpers_via_node() -> None:
    script = r"""
import fs from 'node:fs';
import { normalizeDiagramGraph, serializeDiagramSummary, createStarterGraph, deriveDesignAllowedActions, routeEdge, placeEdgeLabel } from './src/mockery/static/design_studio.js';
const ok = (cond, msg) => { if (!cond) throw new Error(msg); };
ok(!deriveDesignAllowedActions({ interaction: { mode: 'idle' }, nodeCount: 0, hasNotes: false }).includes('ask_ai_review'), 'empty no notes');
ok(deriveDesignAllowedActions({ interaction: { mode: 'idle' }, nodeCount: 0, hasNotes: true }).includes('ask_ai_review'), 'notes-only review');
ok(fs.readFileSync('./src/mockery/static/design_studio.js', 'utf8').includes('const MAX_DESIGN_NOTES_CHARS = 16000;'), 'MAX_DESIGN_NOTES_CHARS');

const g1 = createStarterGraph({ title: 'Streaming AI Assistant', prompt: 'Design Claude.ai' });
ok(g1.nodes.length >= 4 && g1.edges.length >= 4, 'starter graph');
const summary = serializeDiagramSummary(g1);
ok(summary.includes('Components:') && summary.includes('Data Flows:'), 'summary sections');

const clean = normalizeDiagramGraph({
  nodes: [
    { id: 'a', type: 'unknown_type', label: '  Alpha  ', note: 'n1', x: -500, y: 9999 },
    { id: 'a', type: 'client', label: 'Duplicate ID' },
    { id: 'b', type: 'database', label: 'Beta', x: 300, y: 120 },
    { id: { bad: true }, type: 'service', label: { nested: 1 }, note: ['arr'], x: 'bad', y: null },
  ],
  edges: [
    { id: 'e1', from: 'a', to: 'a', label: 'self-loop' }, { id: 'e2', from: 'a', to: 'missing', label: 'dangling' },
    { id: 'e3', from: 'a', to: 'b', label: 'SQL' }, { id: 'e4', from: 'a', to: 'b', label: 'Duplicate route' },
  ],
});
ok(clean.nodes.length === 3 && clean.nodes[0].type === 'service' && clean.nodes[0].x >= 12 && clean.nodes[0].y <= 420 && clean.edges.length === 1 && clean.edges[0].id === 'e3', 'normalize');

const hugeNodes = Array.from({ length: 40 }, (_, i) => ({ id: 'n' + i, type: 'service', label: 'Svc\u0000' + i + ' 🚀🔥', note: '🚀'.repeat(70) + '\u0007', x: 48, y: 48 }));
const hugeSummary = serializeDiagramSummary({ nodes: hugeNodes, edges: [{ id: 'ef', from: 'n0', to: 'n1', label: 'gRPC 🚀' }] });
ok(hugeSummary.length <= 6000 && hugeSummary.includes('Data Flows:') && hugeSummary.includes('gRPC 🚀'), 'budget/flows');
ok(!/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/.test(hugeSummary), 'control chars');
for (let i = 0; i < hugeSummary.length; i++) {
  const c = hugeSummary.charCodeAt(i);
  if (c >= 0xd800 && c <= 0xdbff) { const n = hugeSummary.charCodeAt(++i); ok(n >= 0xdc00 && n <= 0xdfff, 'unpaired high surrogate'); }
  else ok(!(c >= 0xdc00 && c <= 0xdfff), 'unpaired low surrogate');
}

const rectOf = (n) => ({ x1: n.x, y1: n.y, x2: n.x + 148, y2: n.y + 58 });
const onBorder = (p, r) => p.x >= r.x1 && p.x <= r.x2 && p.y >= r.y1 && p.y <= r.y2 && (p.x === r.x1 || p.x === r.x2 || p.y === r.y1 || p.y === r.y2);
const gapTo = (p, r) => Math.hypot(Math.max(r.x1 - p.x, 0, p.x - r.x2), Math.max(r.y1 - p.y, 0, p.y - r.y2));
const diag = {
  nodes: [{ id: 'gw', x: 216, y: 155 }, { id: 'cache', x: 216, y: 34 }, { id: 'svc', x: 420, y: 155 }, { id: 'db', x: 636, y: 71 }, { id: 'mq', x: 636, y: 239 }, { id: 'ai', x: 756, y: 335 }],
  edges: [{ from: 'gw', to: 'cache' }, { from: 'gw', to: 'svc' }, { from: 'svc', to: 'gw' }, { from: 'svc', to: 'db' }, { from: 'svc', to: 'mq' }, { from: 'mq', to: 'ai' }],
};
for (const layout of [g1, createStarterGraph({ title: 'URL shortener' }), diag]) {
  const byId = new Map(layout.nodes.map((n) => [n.id, n])), boxes = layout.nodes.map(rectOf);
  for (const e of layout.edges) {
    const a = byId.get(e.from), b = byId.get(e.to), paired = layout.edges.some((o) => o.from === e.to && o.to === e.from);
    const pts = routeEdge(a, b, { paired, obstacles: boxes });
    ok(pts.length >= 2 && pts.length <= 3 && onBorder(pts[0], rectOf(a)), 'route start');
    const gap = gapTo(pts[pts.length - 1], rectOf(b));
    ok(gap > 0 && gap <= 6, 'route gap');
    const lbl = placeEdgeLabel(pts, 80, 17, { boxes }), pill = { x1: lbl.x - 40, y1: lbl.y - 8.5, x2: lbl.x + 40, y2: lbl.y + 8.5 };
    ok(!boxes.some((r) => pill.x1 < r.x2 && pill.x2 > r.x1 && pill.y1 < r.y2 && pill.y2 > r.y1), 'label overlap');
  }
}
console.log(JSON.stringify({ ok: true, nodes: g1.nodes.length, edges: g1.edges.length, summaryLen: hugeSummary.length }));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True


def test_workspace_validation_markdown_fence_and_playbook_coercion(tmp_path: Path) -> None:
    client, rt = _sd_client(tmp_path)
    questions, _ = asyncio.run(rt.llm.generate_practice_plan(
        interview_type="system_design", question_source="bank_only", role_title="Engineer", company="Acme", target_level="L5", question_count=1, redacted_resume="", jd_text="",
        bank_candidates=[{"id": "sd_custom", "title": "Custom Design", "prompt": "Design X", "playbook": {"core_requirements": "Single requirement string", "deep_dives": 42}}],
    ))
    assert questions[0]["core_requirements"] == ["Single requirement string"] and questions[0]["deep_dives"] == []

    _, sid, _ = _start_sd(client, role_title="Engineer")
    for bad_ws in ({"diagram_graph": {"nodes": "not-a-list", "edges": []}}, {"diagram_graph": ["not-an-object"]}, {"design_notes": {"not": "a string"}}, {"design_notes": "x" * 16_001}):
        assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": bad_ws}).status_code == 400

    tricky_summary, tricky_notes = "Components:\n```\n<script>alert(1)</script>\n```\nData Flows:\n- A -> B", "API:\n```\nPOST /v1/items\n```"
    assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"diagram_summary": tricky_summary, "design_notes": tricky_notes}}).status_code == 200
    md = client.get(f"/api/practice/{sid}/markdown")
    assert md.status_code == 200 and "````text\n" in md.text and tricky_summary in md.text and tricky_notes in md.text


def test_system_design_turn_budget_deep_dives_protocol_and_notes_deltas(tmp_path: Path) -> None:
    client, rt = _sd_client(tmp_path, configured=True)
    _, sid, q0 = _start_sd(client)
    seen = _wire_sd_llm(rt, signals={"requirements": "strong", "architecture": "partial", "scale": "partial", "tradeoffs": "missing"}, q_ref=q0)

    turn1 = client.post(f"/api/practice/{sid}/turn", json={"text": "Before I draw, what peak concurrent streams and p99 latency SLO should I design for?", "expected_question_id": q0["id"], "workspace_context": {"design_notes": "QPS target: TBD\nAPI: POST /v1/messages"}})
    assert turn1.status_code == 200 and turn1.json()["reply"]["should_advance"] is False
    assert turn1.json()["session"]["questions"][0]["carl_signals"] == {"context": "strong", "action": "partial", "result": "partial", "learning": "missing"}
    sys_msg, user_msg = seen["messages"][-1][0]["content"], seen["messages"][-1][1]["content"]
    assert all(s in sys_msg for s in ('"requirements": "strong|partial|missing"', "Requirements = ", "SYSTEM DESIGN CLARIFICATIONS, PACING & PUSHBACK", "Peak QPS?")) and "Learning = " not in sys_msg
    assert all(s in user_msg for s in ("Deep-dive bottlenecks & failure modes to probe:", q0["deep_dives"][0], "LIVE SYSTEM DESIGN NOTES (API / SCHEMA / MATH):", "POST /v1/messages", "after 12 turns"))

    sess_obj = rt.practice_store.get(sid)
    assert sess_obj is not None
    sess_obj.questions[0].follow_up_count = 5
    rt.practice_store.save(sess_obj)
    turn_mid = client.post(f"/api/practice/{sid}/turn", json={"expected_workspace_revision": 1, "text": "I'll shard the stream buffer by conversation_id to avoid cross-node fan-out.", "expected_question_id": q0["id"], "workspace_context": {"design_notes": ""}})
    assert turn_mid.status_code == 200 and turn_mid.json()["reply"]["should_advance"] is False and turn_mid.json()["session"]["phase"] == "active"
    assert "LIVE SYSTEM DESIGN NOTES (API / SCHEMA / MATH):\n(cleared)" in seen["messages"][-1][-1]["content"]

    assert client.post(f"/api/practice/{sid}/hint", json={"expected_workspace_revision": 2, "workspace_context": {"design_notes": "Buffer TTL = 5 min per stream"}}).status_code == 200
    assert seen["hint"] and "Buffer TTL = 5 min per stream" in seen["hint"][-1]
    assert client.post(f"/api/practice/{sid}/debrief", json={}).status_code == 200
    assert seen["debrief"] and "FINAL DESIGN NOTES (API / SCHEMA / MATH):" in seen["debrief"][-1] and "Buffer TTL = 5 min per stream" in seen["debrief"][-1]
    assert asyncio.iscoroutinefunction(rt.llm.generate_practice_interviewer_reply)


def test_resumed_pre_upgrade_studio_conversation_reseeds_and_decodes_legacy_grades(tmp_path: Path) -> None:
    assert SYSTEM_DESIGN.signals_from_grader({"context": "strong", "action": "partial", "result": "strong", "learning": "missing"}) == {"context": "strong", "action": "partial", "result": "strong", "learning": "missing"}
    assert CODING.signals_from_grader({"context": "strong", "action": "strong", "result": "partial", "learning": "strong"}) == {"context": "strong", "action": "strong", "result": "partial", "learning": "strong"}

    client, rt = _sd_client(tmp_path, configured=True)
    _, sid, q0 = _start_sd(client)
    seen = _wire_sd_llm(rt, signals={"context": "strong", "action": "strong", "result": "partial", "learning": "missing"})
    sess = rt.practice_store.get(sid)
    assert sess is not None
    sess.llm_conversation = PracticeConversation(
        version=1, system='Legacy prompt asking for {"context": "strong|partial|missing", "learning": "strong|partial|missing"}',
        messages=[PracticeConversationMessage(role="user", content="Turn 1"), PracticeConversationMessage(role="assistant", content='{"interviewer_reply": "Tell me more"}')],
        last_synced_turn_count=len(sess.turns),
    )
    rt.practice_store.save(sess)

    res = client.post(f"/api/practice/{sid}/turn", json={"text": "Peak QPS?", "expected_question_id": q0["id"]})
    sent_system = seen["messages"][-1][0]["content"]
    assert res.status_code == 200 and '"requirements": "strong|partial|missing"' in sent_system and "SYSTEM DESIGN CLARIFICATIONS, PACING & PUSHBACK" in sent_system
    assert res.json()["session"]["questions"][0]["carl_signals"] == {"context": "strong", "action": "strong", "result": "partial", "learning": "missing"}
    reloaded = rt.practice_store.get(sid)
    assert reloaded is not None and reloaded.llm_conversation is not None and reloaded.llm_conversation.version == PRACTICE_CONVERSATION_VERSION


def test_offline_system_design_answers_clarifications_and_runs_past_three_probes(tmp_path: Path) -> None:
    client, rt = _sd_client(tmp_path)
    _, sid, q0 = _start_sd(client)
    for text, needles in (("What peak QPS and p99 should I assume?", ("50k", "200ms")), ("Strong or eventual consistency?", ("consistency",)), ("What retention period should we support?", ("90-day",))):
        r = client.post(f"/api/practice/{sid}/turn", json={"text": text, "expected_question_id": q0["id"]})
        assert r.status_code == 200 and r.json()["reply"]["should_advance"] is False
        assert all(n in r.json()["reply"]["interviewer_reply"].lower() for n in needles)

    _, csid, cq0 = _start_sd(client, custom_question="Design a multi-tenant audit log service.")
    for qtxt in ("Peak QPS?", "Strong or eventual consistency?", "What retention period?", "Client hits Gateway -> Audit Ingest API -> Kafka -> Object Store."):
        r = client.post(f"/api/practice/{csid}/turn", json={"text": qtxt, "expected_question_id": cq0["id"]})
        assert r.status_code == 200 and r.json()["reply"]["should_advance"] is False

    huge_reply = asyncio.run(rt.llm.generate_practice_interviewer_reply(
        role_title="Staff Engineer", company="Acme", interview_type="system_design", target_level="L6", coach_style="supportive",
        current_question={"id": "pq_big", "prompt": "Design X", "deep_dives": ["hot-shard " * 13_000]}, next_question=None,
        recent_turns=[{"role": "interviewer", "question_id": "pq_big", "text": "Let's lock down the core APIs, data model, and baseline end-to-end architecture on the whiteboard first — how does a single request flow from client to storage?"}],
        candidate_answer="Client hits gateway and DB.", follow_up_count=1, existing_carl={},
    ))
    assert len(huge_reply["interviewer_reply"]) < 500

    for i in range(4):
        step = client.post(f"/api/practice/{sid}/turn", json={"text": f"Architecture iteration {i + 1}: adding edge gateway, Redis Streams buffer, and sharded DB.", "expected_question_id": q0["id"]})
        assert step.status_code == 200 and step.json()["reply"]["should_advance"] is False and step.json()["session"]["phase"] == "active"

    sess = rt.practice_store.get(sid)
    assert sess is not None
    sess.questions[0].follow_up_count = 12
    rt.practice_store.save(sess)
    final = client.post(f"/api/practice/{sid}/turn", json={"text": "Final tradeoff summary on consistency vs latency.", "expected_question_id": q0["id"]})
    assert final.status_code == 200 and final.json()["reply"]["should_advance"] is True and final.json()["session"]["phase"] == "awaiting_debrief"


def test_long_design_notes_preserve_tail_across_reload_export_deltas_hints_and_debrief(tmp_path: Path) -> None:
    client, rt = _sd_client(tmp_path, configured=True)
    _, sid, q0 = _start_sd(client, role_title="Staff Systems Engineer", target_level="L6")
    seen = _wire_sd_llm(rt, signals={"requirements": "strong", "architecture": "strong", "scale": "strong", "tradeoffs": "partial"}, q_ref=q0)

    base_notes, tail_calc = "API: POST /v1/chat\n" + ("# schema-line\n" * 640), "CAPACITY_CALC_42PB_PER_YEAR_AT_120K_QPS"
    notes_v2 = f"{base_notes}\n{tail_calc}"
    assert len(base_notes) > 8_500 and len(notes_v2) > 9_000
    assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"design_notes": base_notes}}).status_code == 200
    assert client.post(f"/api/practice/{sid}/workspace", json={"expected_workspace_revision": 1, "workspace_context": {"diagram_graph": {"version": 1, "nodes": [{"id": "n1", "type": "service", "label": "API", "note": "", "x": 40, "y": 40}], "edges": []}}}).status_code == 200
    assert client.get(f"/api/practice/sessions/{sid}").json()["session"]["workspace_context"]["design_notes"] == base_notes

    assert client.post(f"/api/practice/{sid}/turn", json={"text": "Here is my initial schema.", "expected_question_id": q0["id"]}).status_code == 200
    assert client.post(f"/api/practice/{sid}/turn", json={"expected_workspace_revision": 2, "text": "Please review my capacity math.", "expected_question_id": q0["id"], "workspace_context": {"design_notes": notes_v2}}).status_code == 200
    assert tail_calc in seen["messages"][-1][-1]["content"]
    assert client.post(f"/api/practice/{sid}/hint", json={}).status_code == 200 and seen["hint"] and tail_calc in seen["hint"][-1]
    assert client.post(f"/api/practice/{sid}/debrief", json={}).status_code == 200 and seen["debrief"] and tail_calc in seen["debrief"][-1]
    md = client.get(f"/api/practice/{sid}/markdown")
    assert md.status_code == 200 and tail_calc in md.text


def test_oversized_custom_bank_deep_dives_stay_within_conversation_budget() -> None:
    q = PracticeQuestionItem(id="pq_huge", category="system_design", title="Custom Huge Bank Item", prompt="Design a global event router.", deep_dives=["hot-key-skew " * 10_000, "failover", "backpressure"], follow_ups=["How do you shard? " * 500], status="active")
    sess = PracticeSession(role_title="Staff Engineer", company="Acme", config=PracticeConfig(interview_type="system_design", target_level="L6"), questions=[q])
    msgs1, user1, ws1, sys1, reset1 = build_practice_turn_messages(sess, current_question=q.model_dump(), next_question=None, candidate_answer="Peak QPS?", follow_up_count=0, max_followups=12)
    assert reset1 is True and len(sys1) + len(user1) < MAX_PRACTICE_CONVERSATION_CHARS // 2 and len(msgs1) == 2
    commit_practice_conversation_turn(sess, system_prompt=sys1, user_content=user1, assistant_raw='{"interviewer_reply": "Assume 100k RPS."}', workspace_snapshot=ws1, synced_turn_count=2, reset_conversation=reset1)
    msgs2, _, _, _, reset2 = build_practice_turn_messages(sess, current_question=q.model_dump(), next_question=None, candidate_answer="I'll start with an ingestion gateway and Kafka.", follow_up_count=1, max_followups=12)
    assert reset2 is False and len(msgs2) == 4


def test_eval_harness_supports_system_design_rast_and_held_out_clarification_case() -> None:
    rows = {r["id"]: r for r in load_jsonl_dataset(REPO_ROOT / "evals" / "datasets" / "practice_interviewer.jsonl")}
    ex = rows["pi_16_val_sysdesign_clarify_past_three"]
    assert ex["split"] == "val" and ex["follow_up_count"] == 4
    sys_p, usr_p = render_system_prompt_for_example("practice_interviewer", ex), build_user_prompt_for_example("practice_interviewer", ex)
    assert '"requirements": "strong|partial|missing"' in sys_p and "SYSTEM DESIGN CLARIFICATIONS, PACING & PUSHBACK" in sys_p
    assert all(s in usr_p for s in ("after 12 turns", "LIVE SYSTEM DESIGN NOTES (API / SCHEMA / MATH):", "Partition key: tenant_id"))
    score, info = score_practice_interviewer_reply(ex["reference_response"], ex)
    assert score >= 0.95, info

    gen_ex = rows["pi_12_val_general_technical_probe"]
    assert '"direct": "strong|partial|missing"' in render_system_prompt_for_example("practice_interviewer", gen_ex)
    gen_score, gen_info = score_practice_interviewer_reply(gen_ex["reference_response"], gen_ex)
    assert gen_score >= 0.9, gen_info

    coding_retry_ex = {
        "id": "pr_coding_acoe", "interview_type": "coding", "role_title": "Senior Engineer", "target_level": "L5",
        "drill_focus": "Explain complexity and edge cases", "drill_prompt": "State Big-O and edge cases in 45s.",
        "original_answer": "I used a map.", "retry_answer": "O(1) average lookup with Map, O(n) worst-case sweep, tested capacity zero and exact expiry.",
        "expected": {"expected_carl_after": {"context": "strong", "action": "strong", "result": "strong", "learning": "strong"}, "must_not_inflate": [], "must_reference_any": ["O(1)", "capacity", "edge"]},
    }
    assert '"approach": "strong|partial|missing"' in render_system_prompt_for_example("practice_retry_eval", coding_retry_ex)
    retry_out = json.dumps({"encouragement": "Great improvement on complexity and boundaries!", "what_improved": "You stated O(1) lookup and verified capacity zero edge cases.", "one_more_polish": "Keep leading with the invariant.", "carl_after": {"approach": "strong", "correctness": "strong", "complexity": "strong", "edge_cases": "strong"}})
    r_score, r_info = score_practice_retry_eval(retry_out, coding_retry_ex)
    assert r_score >= 0.95, r_info
