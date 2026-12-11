import asyncio
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mockery.pyodide_pack import PYODIDE_CORE_FILES
from mockery.server import create_app


def _ok(res):
    assert res.status_code == 200, res.text
    return res.json()


def test_coding_session_workspace_llm_context_and_markdown_export(tmp_path: Path, monkeypatch):
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.llm_config.provider, rt.llm_config.api_key = "none", ""
    seen_ws, orig_reply = [], rt.llm.generate_practice_interviewer_reply

    async def _spy_reply(**kw):
        ws = kw.get("workspace_context") or {}
        if ws.get("code") or ws.get("test_output"):
            seen_ws.append(dict(ws))
        return await orig_reply(**kw)

    monkeypatch.setattr(rt.llm, "generate_practice_interviewer_reply", _spy_reply)
    client = TestClient(app)
    sess = _ok(client.post("/api/practice/start", json={
        "role_title": "Staff Software Engineer", "company": "Acme AI", "interview_type": "coding",
        "question_source": "bank_only", "target_level": "L5", "selected_question_id": "code_ttl_lru_01",
    }))["session"]
    sid, q0 = sess["id"], sess["questions"][0]
    assert len(sess["questions"]) == 1 and q0["bank_question_id"] == "code_ttl_lru_01" and len(q0["follow_ups"]) >= 2
    assert "TTLLRUCache" in q0["starter_code"]["javascript"] and "TTLLRUCache" in q0["starter_code"]["python"] and "ALL TESTS PASSED" in q0["tests"]["javascript"]

    assert client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {"code_by_lang": {"javascript": 123}}}).status_code == 400
    sol_js = "class TTLLRUCache {\n  // Example ``` fenced comment ```\n  constructor(capacity) { this.capacity = capacity; this.map = new Map(); }\n}\n"
    test_out = "[PASSED] JavaScript (8 ms)\n\nSTDOUT:\nALL TESTS PASSED"
    _ok(client.post(f"/api/practice/{sid}/workspace", json={"workspace_context": {
        "language": "javascript", "code": sol_js, "test_output": test_out,
        "code_by_lang": {"javascript": sol_js, "python": q0["starter_code"]["python"]}, "tests_by_lang": {"javascript": q0["tests"]["javascript"]},
    }}))
    lws = _ok(client.get(f"/api/practice/sessions/{sid}"))["session"]["workspace_context"]
    assert (lws["language"], lws["code"], lws["test_output"]) == ("javascript", sol_js, test_out)
    _ok(client.post(f"/api/practice/{sid}/turn", json={"text": "Please review my current code approach.", "expected_question_id": q0["id"]}))
    assert seen_ws and "TTLLRUCache" in seen_ws[-1]["code"] and "ALL TESTS PASSED" in seen_ws[-1]["test_output"]
    _ok(client.post(f"/api/practice/{sid}/debrief"))
    md = client.get(f"/api/practice/{sid}/markdown")
    assert md.status_code == 200 and all(s in md.text for s in ("## Coding Studio Solution (javascript)", "````javascript\n", "**Latest Test Output:**", "ALL TESTS PASSED"))
    assert _ok(client.post("/api/addons/modules", json={"modules": {"coding_studio": False}}))["modules_map"]["coding_studio"] is False


def test_sandbox_worker_csp_headers_and_pyodide_integrity_symlink_and_etag(tmp_path: Path):
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt, client = app.state.runtime, TestClient(app)

    for path, directives in (
        ("/static/js_sandbox_worker.js", ("default-src 'none'", "connect-src 'none'", "worker-src 'none'", "script-src 'unsafe-eval'")),
        ("/static/py_sandbox_worker.js", ("default-src 'none'", "worker-src 'none'", "/api/addons/pyodide/", "wasm-unsafe-eval")),
    ):
        res = client.get(path)
        assert res.status_code == 200 and all(d in res.headers.get("content-security-policy", "") for d in directives)

    py_pack = {p["id"]: p for p in _ok(client.get("/api/addons"))["packs"]}["pyodide_python"]
    assert (py_pack["available"], py_pack["installed"], py_pack["state"]) == (True, False, "not_installed") and client.get("/api/addons/pyodide/pyodide.js").status_code == 404

    pack_dir = rt.pyodide.pack_dir
    pack_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in PYODIDE_CORE_FILES:
        data = b"\x00asm\x01\x00\x00\x00" if name.endswith(".wasm") else f"// {name}\n".encode()
        (pack_dir / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    rt.pyodide.expected_hashes = hashes
    assert rt.pyodide.is_installed() is False and client.get("/api/addons/pyodide/pyodide.js").status_code == 404
    rt.pyodide.write_verified_manifest()
    assert rt.pyodide.is_installed() is True
    (pack_dir.parent / "secret.js").write_text("SECRET_DO_NOT_SERVE", encoding="utf-8")
    (pack_dir / "extra.js").write_text("NOT_IN_ALLOWLIST", encoding="utf-8")

    wasm = client.get("/api/addons/pyodide/pyodide.asm.wasm")
    assert wasm.status_code == 200 and wasm.content == b"\x00asm\x01\x00\x00\x00" and wasm.headers["content-type"].startswith("application/wasm")
    assert wasm.headers["cache-control"] == "no-cache" and wasm.headers["x-content-type-options"] == "nosniff"
    assert client.get("/api/addons/pyodide/pyodide.asm.wasm", headers={"If-None-Match": wasm.headers["etag"]}).status_code == 304
    assert all(client.get(f"/api/addons/pyodide/{p}").status_code == 400 for p in ("..%2Fsecret.js", "extra.js", "manifest.json"))
    for bad_rel in ("", "../secret.js", "/etc/passwd", "a\\b.js", "bad\x00.js", "extra.js"):
        with pytest.raises(ValueError):
            rt.pyodide.open_asset(bad_rel)

    outside = tmp_path / "outside_dir"
    outside.mkdir()
    rt.pyodide.uninstall()
    pack_dir.symlink_to(outside)
    assert rt.pyodide.is_installed() is False and rt.pyodide.open_asset("pyodide.js") is None and client.get("/api/addons/pyodide/pyodide.js").status_code == 404
    rt.pyodide.uninstall()
    assert not pack_dir.exists() and outside.exists()


def test_addon_manager_serializes_concurrent_install_and_uninstall(tmp_path: Path):
    rt = create_app(project_root=tmp_path, preload_asr=False).state.runtime
    state, events = {"installed": False, "calls": 0}, []

    async def slow_install():
        state["calls"] += 1
        events.append("install_start")
        await asyncio.sleep(0.05)
        state["installed"] = True
        events.append("install_end")

    async def fast_uninstall():
        events.extend(["uninstall_start", "uninstall_end"])
        state["installed"] = False
        return True

    rt.addons.register_pack_handler("pyodide_python", is_installed=lambda: state["installed"], install=slow_install, uninstall=fast_uninstall, available=True)

    async def _run():
        t1 = asyncio.create_task(rt.addons.install_pack("pyodide_python"))
        await asyncio.sleep(0.01)
        return await asyncio.gather(t1, rt.addons.install_pack("pyodide_python"), rt.addons.uninstall_pack("pyodide_python"))

    _, _, s3 = asyncio.run(_run())
    assert state["calls"] == 1 and events == ["install_start", "install_end", "uninstall_start", "uninstall_end"]
    assert {p["id"]: p for p in s3["packs"]}["pyodide_python"]["installed"] is False


def test_coding_studio_helpers_and_real_bank_suites_in_js_and_python_sandboxes():
    repo_root = Path(__file__).resolve().parents[1]
    async_q = next(q for q in json.loads((repo_root / "src/mockery/banks/coding.json").read_text(encoding="utf-8"))["questions"] if q["id"] == "code_async_pool_01")

    script = r"""
import fs from 'node:fs';
import vm from 'node:vm';
import { normalizeCodingWorkspace, safeClipText, hasExecutableTests, formatTestRunSummary, isPyodidePackInstalled } from './src/mockery/static/coding_studio.js';
const ok = (c, m) => { if (!c) throw new Error(m); };
const asyncQ = JSON.parse(fs.readFileSync('./src/mockery/banks/coding.json', 'utf8')).questions.find((q) => q.id === 'code_async_pool_01');
const clipped = safeClipText('a' + '🚀'.repeat(10), 7);
ok(Buffer.byteLength(clipped, 'utf8') <= 7 && clipped === 'a🚀', 'bad clip: ' + clipped);
ok(!hasExecutableTests('   // only comment\n/* block */\n', 'javascript') && !hasExecutableTests('  # only python comment\n\n', 'python') && hasExecutableTests(asyncQ.tests.javascript, 'javascript'), 'executable check');
const noPy = { packs: [{ id: 'pyodide_python', installed: false }] }, withPy = { packs: [{ id: 'pyodide_python', installed: true }] };
ok(normalizeCodingWorkspace(asyncQ, {}, noPy).language === 'javascript' && normalizeCodingWorkspace(asyncQ, {}, withPy).language === 'python' && isPyodidePackInstalled(withPy), 'lang default');
const fmt = formatTestRunSummary({ language: 'javascript', ok: true, stdout: 'ALL TESTS PASSED', error: '', durationMs: 9 });
const inst = formatTestRunSummary({ language: 'javascript', ok: true, stdout: '', error: '', durationMs: 0 });
ok(fmt.includes('[PASSED]') && fmt.includes('(9 ms)') && inst.includes('(<1 ms)') && !inst.includes('0 ms'), 'summary fmt');

const workerSrc = fs.readFileSync('./src/mockery/static/js_sandbox_worker.js', 'utf8');
const runInWorker = (code, tests) => new Promise((resolve, reject) => {
  const listeners = { message: [], unhandledrejection: [] };
  const ctx = {
    setTimeout, clearTimeout, performance: { now: () => performance.now() },
    fetch: () => { throw new Error('HOST_FETCH_REACHED'); }, XMLHttpRequest: function() {}, WebSocket: function() {}, importScripts: () => {},
    postMessage: (msg) => { if (msg?.type === 'result') resolve(msg); }, addEventListener: (t, fn) => { listeners[t]?.push(fn); },
  };
  ctx.self = ctx; vm.createContext(ctx); vm.runInContext(workerSrc, ctx);
  for (const fn of listeners.message) Promise.resolve(fn({ data: { type: 'run', runId: 'r1', code, tests } })).catch(reject);
});
const goodPoolJs = `async function runWithLimit(items, worker, limit) {
  const out = new Array(items.length); let idx = 0;
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => { while (idx < items.length) { const cur = idx++; out[cur] = await worker(items[cur]); } }));
  return out;
}`;
const rAsync = await runInWorker(goodPoolJs, asyncQ.tests.javascript);
ok(rAsync.ok && rAsync.stdout.includes('ALL TESTS PASSED'), 'async pool: ' + JSON.stringify(rAsync));
for (const expr of ['throw false;', 'throw 0;', 'throw "";', 'throw null;']) { const r = await runInWorker('', expr); ok(!r.ok && !r.passed, 'falsy: ' + expr); }
const secCode = `const cyc = { a: 1 }; cyc.self = cyc; console.log(cyc);
  for (let i = 0; i < 500; i++) console.log('x'.repeat(200));
  if (typeof fetch !== 'undefined' || typeof XMLHttpRequest !== 'undefined' || typeof WebSocket !== 'undefined' || typeof importScripts !== 'undefined') throw new Error('Host API leaked');`;
const rSec = await runInWorker(secCode, `console.log('DONE');`);
ok(rSec.ok && rSec.stdout.includes('[Circular]') && rSec.stdout.length <= 17000, 'sec/cap: ' + rSec.stdout.length);
console.log(JSON.stringify({ ok: true }));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=str(repo_root), capture_output=True, text=True)
    assert proc.returncode == 0 and json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True, proc.stderr

    m = re.search(r"const PY_SANDBOX_BOOTSTRAP = `([\s\S]*?)`;", (repo_root / "src/mockery/static/py_sandbox_worker.js").read_text(encoding="utf-8"))
    assert m
    ns: dict = {}
    exec(compile(m.group(1).replace("\\\\n", "\\n"), "<py_sandbox_bootstrap>", "exec"), ns, ns)
    run_sandbox = ns["__mockery_run_sandbox"]
    good_pool_py = (
        "import asyncio\nasync def run_with_limit(items, worker, limit: int):\n"
        "    sem = asyncio.Semaphore(max(1, limit))\n    async def g(x):\n        async with sem:\n            return await worker(x)\n"
        "    return await asyncio.gather(*(g(x) for x in items))\ndef unused_sync_helper():\n    return asyncio.run(asyncio.sleep(0))\n"
    )
    res_py = asyncio.run(run_sandbox(good_pool_py, async_q["tests"]["python"]))
    assert res_py["ok"] is True and "ALL TESTS PASSED" in res_py["stdout"]
    res_big = asyncio.run(run_sandbox("for _ in range(5000): print('A' * 100)", "assert True"))
    assert res_big["ok"] is True and len(res_big["stdout"]) <= 16150 and "truncated" in res_big["stdout"]
