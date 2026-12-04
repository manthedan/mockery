/* Sandboxed JS Execution Worker (strict Worker CSP; fresh per submission, terminated on exit). */
"use strict";

const _postMessage = self.postMessage.bind(self);
const _setTimeout = self.setTimeout.bind(self);
const _clearTimeout = self.clearTimeout.bind(self);
const _perfNow = self.performance?.now ? self.performance.now.bind(self.performance) : () => Date.now();
const LIMITS = { logs: 200, output: 16000, error: 8000, timers: 250 };
const BLOCKED_GLOBALS = (
  "fetch XMLHttpRequest WebSocket EventSource importScripts indexedDB caches " +
  "BroadcastChannel Worker SharedWorker MessageChannel navigator postMessage " +
  "close localStorage sessionStorage FileReaderSync"
).split(" ");

function disableHostApis() {
  for (const name of BLOCKED_GLOBALS) {
    try {
      Object.defineProperty(self, name, { value: undefined, writable: false, configurable: false });
    } catch {
      try { self[name] = undefined; } catch {}
    }
  }
}

function createFormatter(limit) {
  let rem = limit;
  const fmt = { truncated: false, hasRoom: () => rem > 0, spend: (n) => { rem = Math.max(0, rem - n); } };
  const take = (s, fallback = "") => {
    if (s.length <= rem) {
      rem -= s.length;
      return s;
    }
    const out = rem > 0 ? `${s.slice(0, rem)}…` : fallback;
    rem = 0;
    fmt.truncated = true;
    return out;
  };
  const list = (open, close, items, total, max, render) => {
    const parts = [take(open)];
    let n = 0;
    for (const item of items) {
      if (rem <= 0) break;
      if (n >= max) return parts.concat(take(`, … +${total - max} more`), take(close)).join("");
      parts.push((n++ ? take(", ") : "") + render(item));
    }
    return parts.concat(take(close)).join("");
  };
  const val = (v, depth = 0, seen = new WeakSet()) => {
    if (rem <= 0) return take("…", "…");
    const t = typeof v;
    if (v == null || t === "number" || t === "boolean" || t === "symbol") return take(String(v));
    if (t === "string") return take(depth ? JSON.stringify(v.slice(0, rem + 4)) : v);
    if (t === "bigint") return take(`${v}n`);
    if (t === "function") return take(`[Function ${v.name || "anonymous"}]`);
    if (v instanceof Error) return take(String(v.stack || `${v.name}: ${v.message}`));
    if (depth > 3) return take("[Object]");
    if (seen.has(v)) return take("[Circular]");
    seen.add(v);
    const sub = (x) => val(x, depth + 1, seen);
    try {
      if (Array.isArray(v)) return list("[", "]", v, v.length, 50, sub);
      if (v instanceof Map) return list(`Map(${v.size}) { `, " }", v.entries(), v.size, 30, ([k, x]) => `${sub(k)}${take(" => ")}${sub(x)}`);
      if (v instanceof Set) return list(`Set(${v.size}) { `, " }", v.values(), v.size, 30, sub);
      const ks = Object.keys(v);
      return list("{ ", " }", ks, ks.length, 30, (k) => `${take(`${k}: `)}${sub(v[k])}`);
    } catch {
      return take(Object.prototype.toString.call(v));
    }
  };
  return Object.assign(fmt, { take, val });
}

function formatThrownError(err) {
  const fmt = createFormatter(LIMITS.error);
  if (!(err instanceof Error)) return `Thrown: ${fmt.val(err)}`;
  const msg = `${err.name || "Error"}: ${err.message || ""}`.trim();
  const stack = typeof err.stack === "string" ? err.stack.split("\n").slice(0, 8).join("\n") : "";
  return fmt.take(!stack ? msg : stack.includes(err.message) ? stack : `${msg}\n${stack}`);
}

let hasRun = false;

self.addEventListener("message", async (ev) => {
  const payload = ev.data || {};
  if (hasRun || payload.type !== "run") return;
  hasRun = true;

  const logs = [];
  const pendingTimers = new Set();
  const logFmt = createFormatter(LIMITS.output);
  let timerCount = 0, drainResolver = null, asyncErr = null, runErr = null;
  const recordAsyncError = (err) => { asyncErr ??= { err }; };
  const makeLog = (prefix) => (...args) => {
    if (logs.length >= LIMITS.logs || !logFmt.hasRoom()) {
      logFmt.truncated = true;
      return;
    }
    const head = prefix ? logFmt.take(`${prefix} `) : "";
    logs.push(head + args.map((a, i) => (logFmt.hasRoom() ? (i ? logFmt.take(" ") : "") + logFmt.val(a) : "")).join(""));
    logFmt.spend(1);
  };
  const sandboxConsole = Object.freeze({
    log: makeLog(""), info: makeLog(""), warn: makeLog("[warn]"), error: makeLog("[error]"),
    assert: (cond, ...a) => {
      if (cond) return;
      const fmt = createFormatter(500);
      throw new Error(a.length ? a.map((x) => fmt.val(x)).join(" ") : "Assertion failed");
    },
  });

  self.addEventListener("unhandledrejection", (ev) => {
    ev.preventDefault?.();
    recordAsyncError(ev.reason);
  });

  const settle = () => { if (!pendingTimers.size) drainResolver?.(); };
  const trackedSetTimeout = (fn, delay = 0, ...args) => {
    if (typeof fn !== "function") throw new TypeError("setTimeout requires a function callback in the coding sandbox.");
    if (++timerCount > LIMITS.timers) throw new Error(`Exceeded maximum timer limit (${LIMITS.timers}) in sandbox.`);
    const handle = _setTimeout(() => {
      pendingTimers.delete(handle);
      try {
        Promise.resolve(fn(...args)).catch(recordAsyncError);
      } catch (err) {
        recordAsyncError(err);
      } finally {
        settle();
      }
    }, Math.max(0, Math.min(Number(delay) || 0, 2500)));
    pendingTimers.add(handle);
    return handle;
  };
  const trackedClearTimeout = (h) => { if (pendingTimers.delete(h)) { _clearTimeout(h); settle(); } };

  disableHostApis();
  const startedAt = _perfNow();
  try {
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    const scope = Object.assign(
      Object.fromEntries(["self", "globalThis", "window", ...BLOCKED_GLOBALS].map((k) => [k, undefined])),
      {
        console: sandboxConsole, setTimeout: trackedSetTimeout, clearTimeout: trackedClearTimeout, clearInterval: () => {},
        setInterval: () => { throw new Error("setInterval is disabled in the coding sandbox; use setTimeout or async/await."); },
      }
    );
    const src = `"use strict";\n${typeof payload.code === "string" ? payload.code : ""}\n;\n${typeof payload.tests === "string" ? payload.tests : ""}\n`;
    await new AsyncFunction(...Object.keys(scope), src)(...Object.values(scope));
    for (let rounds = 0; rounds < 12; rounds++) {
      await Promise.resolve();
      if (pendingTimers.size) await new Promise((r) => { drainResolver = r; });
      drainResolver = null;
      await new Promise((r) => _setTimeout(r, 0));
      if (!pendingTimers.size) break;
    }
  } catch (err) {
    runErr = { err };
  } finally {
    pendingTimers.forEach(_clearTimeout);
    pendingTimers.clear();
  }

  const failed = runErr || asyncErr;
  if (logFmt.truncated) logs.push("… [output truncated]");
  _postMessage({
    type: "result", runId: payload.runId || "", ok: !failed, passed: !failed,
    stdout: logs.join("\n").slice(0, LIMITS.output + 64),
    error: failed ? formatThrownError(failed.err).slice(0, LIMITS.error + 64) : "",
    duration_ms: Math.max(0, Math.round(_perfNow() - startedAt)),
  });
});
