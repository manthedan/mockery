/* Sandboxed Offline Python Execution Worker (Pyodide WASM)
 * Strict Worker CSP limits script-src/connect-src to /api/addons/pyodide/. Spawned fresh per run.
 */
"use strict";

const _postMessage = self.postMessage.bind(self);
const _perf = self.performance;
const _perfNow = _perf?.now ? _perf.now.bind(_perf) : () => Date.now();
const LOCAL_PYODIDE_BASE = "/api/addons/pyodide/";
const MAX_ERROR_CHARS = 8000;
const BLOCKED_APIS = (
  "fetch XMLHttpRequest WebSocket EventSource importScripts indexedDB caches " +
  "BroadcastChannel Worker SharedWorker MessageChannel postMessage close navigator"
).split(" ");

function disableRuntimeHostApis() {
  for (const name of BLOCKED_APIS) {
    try {
      Object.defineProperty(self, name, { value: undefined, writable: false, configurable: false });
    } catch {
      try { self[name] = undefined; } catch {}
    }
  }
}

const PY_SANDBOX_BOOTSTRAP = `
import ast, contextlib, io, traceback
class _BoundedWriter(io.TextIOBase):
    def __init__(self, limit=16000):
        self.limit, self.used, self.parts, self.truncated = limit, 0, [], False
    def write(self, s):
        s = s if isinstance(s, str) else str(s)
        rem = self.limit - self.used
        if rem > 0 and s:
            self.parts.append(s[:rem])
            self.used += min(len(s), rem)
        if len(s) > max(rem, 0):
            self.truncated = True
        return len(s)
    def getvalue(self):
        return "".join(self.parts) + ("\\n… [output truncated]" if self.truncated else "")
class _TopLevelAsyncioRunRewriter(ast.NodeTransformer):
    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = lambda self, n: n
    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                and f.value.id == "asyncio" and f.attr == "run" and len(node.args) == 1 and not node.keywords):
            return ast.copy_location(ast.Await(value=node.args[0]), node)
        return node
async def __mockery_run_sandbox(code_src: str, tests_src: str) -> dict:
    out_buf, err_buf, ns, ok, error_text = _BoundedWriter(16000), _BoundedWriter(8000), {"__name__": "__main__"}, True, ""
    try:
        sol = compile((code_src or "") + "\\n", "<solution>", "exec")
        tree = _TopLevelAsyncioRunRewriter().visit(ast.parse((tests_src or "") + "\\n", "<tests>", "exec"))
        ast.fix_missing_locations(tree)
        tests = compile(tree, "<tests>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(sol, ns, ns)
            coro = eval(tests, ns, ns)
            if coro is not None and hasattr(coro, "__await__"):
                await coro
    except BaseException as exc:
        ok = False
        raw = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=12))
        error_text = raw[:8000] + "\\n… [traceback truncated]" if len(raw) > 8000 else raw
    stdout = "\\n".join(filter(None, (out_buf.getvalue(), err_buf.getvalue())))
    if len(stdout) > 16100:
        stdout = stdout[:16000] + "\\n… [output truncated]"
    return {"ok": ok, "stdout": stdout.rstrip("\\n"), "error": error_text.rstrip("\\n")}
`;

let hasRun = false;
let pyInstance = null;
let prewarmPromise = null;
const errText = (err) => (err instanceof Error ? err.message : String(err)).slice(0, MAX_ERROR_CHARS);
const postResult = (runId, ok, stdout, error, durationMs) =>
  _postMessage({ type: "result", runId, ok, passed: ok, stdout, error, duration_ms: durationMs });

async function ensurePyodideReady(runId = "") {
  if (pyInstance) return pyInstance;
  prewarmPromise ??= (async () => {
    if (runId) _postMessage({ type: "status", runId, status: "loading" });
    importScripts(`${LOCAL_PYODIDE_BASE}pyodide.js`);
    if (typeof self.loadPyodide !== "function") {
      throw new Error("Local Pyodide bootstrap did not expose loadPyodide().");
    }
    const py = await self.loadPyodide({ indexURL: LOCAL_PYODIDE_BASE });
    disableRuntimeHostApis();
    await py.runPythonAsync(PY_SANDBOX_BOOTSTRAP);
    return (pyInstance = py);
  })();
  return prewarmPromise;
}

self.addEventListener("message", async (ev) => {
  const payload = ev.data || {};
  if (payload.type === "prewarm") {
    if (hasRun || pyInstance || prewarmPromise) return;
    try {
      await ensurePyodideReady("");
      if (!hasRun) _postMessage({ type: "warm_ready" });
    } catch (err) {
      _postMessage({ type: "warm_error", error: errText(err) });
    }
    return;
  }
  if (hasRun || payload.type !== "run") return;
  hasRun = true;
  const runId = payload.runId || "";
  try {
    const py = await ensurePyodideReady(runId);
    _postMessage({ type: "ready", runId });
    const startedAt = _perfNow();
    const runner = py.globals.get("__mockery_run_sandbox");
    const pyRes = await runner(typeof payload.code === "string" ? payload.code : "", typeof payload.tests === "string" ? payload.tests : "");
    const res = pyRes.toJs({ dict_converter: Object.fromEntries });
    pyRes.destroy?.();
    runner.destroy?.();
    postResult(runId, Boolean(res.ok), String(res.stdout || "").slice(0, 16100), String(res.error || "").slice(0, MAX_ERROR_CHARS + 64), Math.max(0, Math.round(_perfNow() - startedAt)));
  } catch (err) {
    postResult(runId, false, "", errText(err), 0);
  }
});
