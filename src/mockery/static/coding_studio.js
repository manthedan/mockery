/* Coding Interview Studio
 * Offline-first code editor + sandboxed JS/Python test runner plugin for Practice Studio.
 * JS & Python run in single-use CSP-locked Web Workers; Python loads strictly from /api/addons/pyodide/.
 */
import { createMachine, createPackOpTracker, formatApiDetail } from "./state_machines.js";

const JS_TIMEOUT_MS = 3500, PY_BOOT_TIMEOUT_MS = 20000, PY_RUN_TIMEOUT_MS = 4000;
const MAX_CODE_UTF8_BYTES = 24000, MAX_TEST_OUTPUT_UTF8_BYTES = 4000;

export const CODING_LANGUAGES = [
  { id: "javascript", label: "JavaScript", badge: "JS · Built-in", indent: "  " },
  { id: "python", label: "Python", badge: "PY · Pyodide", indent: "    " },
  { id: "pseudocode", label: "Whiteboard", badge: "Pseudocode", indent: "  " },
];
const VALID_LANG_IDS = new Set(CODING_LANGUAGES.map((l) => l.id));
const DEFAULT_STARTERS = {
  javascript: "// Write your JavaScript solution here\n",
  python: "# Write your Python solution here\n",
  pseudocode: "// Outline your algorithm, invariants, and time/space complexity here\n",
};
const DEFAULT_TESTS = { javascript: "// Add test assertions here\n", python: "# Add Python assert statements here\n", pseudocode: "" };
const LONE_SURROGATES_RE = /[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g;
const objOrEmpty = (v) => (v && typeof v === "object" ? v : {});
const isExecLang = (lang) => lang === "javascript" || lang === "python";
const findPyPack = (addons) => (Array.isArray(addons?.packs) ? addons.packs : []).find((p) => p && p.id === "pyodide_python");

export function safeClipText(text, maxUtf8Bytes) {
  const clean = typeof text === "string" && text ? text.replace(LONE_SURROGATES_RE, "") : "";
  const limit = Math.max(0, Number(maxUtf8Bytes) || 0);
  if (!clean || !limit) return "";
  if (clean.length * 3 <= limit) return clean;
  let bytes = 0, endIdx = 0;
  for (let i = 0; i < clean.length; ) {
    const cp = clean.codePointAt(i), b = cp <= 0x7f ? 1 : cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
    if (bytes + b > limit) break;
    bytes += b;
    i += cp > 0xffff ? 2 : 1;
    endIdx = i;
  }
  return clean.slice(0, endIdx);
}

export function hasExecutableTests(testsText, language) {
  const raw = typeof testsText === "string" ? testsText : "";
  if (!raw.trim() || !isExecLang(language)) return false;
  const body = language === "javascript" ? raw.replace(/\/\*[\s\S]*?\*\//g, "") : raw;
  const lineComment = language === "python" ? /#.*$/ : /\/\/.*$/;
  return body.split("\n").some((line) => line.replace(lineComment, "").trim().length > 0);
}

export function isPyodidePackInstalled(addons) {
  const py = findPyPack(addons);
  return Boolean(py && (py.installed || py.state === "installed"));
}

export function detectDefaultLanguage(question, savedWorkspace, addons) {
  const savedLang = typeof savedWorkspace?.language === "string" ? savedWorkspace.language : "";
  if (VALID_LANG_IDS.has(savedLang)) return savedLang;
  const starter = objOrEmpty(question?.starter_code);
  const hasPy = typeof starter.python === "string" && starter.python.trim();
  const hasJs = typeof starter.javascript === "string" && starter.javascript.trim();
  if (isPyodidePackInstalled(addons) && hasPy) return "python";
  return hasJs ? "javascript" : hasPy ? "python" : "javascript";
}

export function normalizeCodingWorkspace(question, savedWorkspace, addons) {
  const starter = objOrEmpty(question?.starter_code), tests = objOrEmpty(question?.tests);
  const saved = objOrEmpty(savedWorkspace), savedCode = objOrEmpty(saved.code_by_lang), savedTests = objOrEmpty(saved.tests_by_lang);
  const language = detectDefaultLanguage(question, saved, addons);
  const pick = (sMap, qMap, dMap, lang) =>
    safeClipText(typeof sMap[lang] === "string" ? sMap[lang] : typeof qMap[lang] === "string" ? qMap[lang] : dMap[lang], MAX_CODE_UTF8_BYTES);
  const codeByLang = {
    javascript: pick(savedCode, starter, DEFAULT_STARTERS, "javascript"),
    python: pick(savedCode, starter, DEFAULT_STARTERS, "python"),
    pseudocode: pick(savedCode, {}, DEFAULT_STARTERS, "pseudocode"),
  };
  if (typeof saved.code === "string" && saved.code.trim() && !(language in savedCode)) {
    codeByLang[language] = safeClipText(saved.code, MAX_CODE_UTF8_BYTES);
  }
  return {
    language, codeByLang,
    testsByLang: { javascript: pick(savedTests, tests, DEFAULT_TESTS, "javascript"), python: pick(savedTests, tests, DEFAULT_TESTS, "python"), pseudocode: "" },
    testOutput: safeClipText(typeof saved.test_output === "string" ? saved.test_output : "", MAX_TEST_OUTPUT_UTF8_BYTES),
  };
}

export function formatDurationMs(durationMs) {
  if (!Number.isFinite(durationMs)) return "";
  const ms = Math.max(0, Math.round(durationMs));
  return ms < 1 ? "<1 ms" : `${ms} ms`;
}

export function formatTestRunSummary({ language, ok, stdout, error, durationMs, timedOut = false }) {
  const langLabel = language === "python" ? "Python (Pyodide)" : "JavaScript";
  const status = timedOut ? "TIMEOUT" : ok ? "PASSED" : "FAILED";
  const msText = Number.isFinite(durationMs) ? ` (${formatDurationMs(durationMs)})` : "";
  const parts = [`[${status}] ${langLabel}${msText}`];
  const cleanOut = safeClipText(stdout || "", 2400).trim(), cleanErr = safeClipText(error || "", 1200).trim();
  if (cleanOut) parts.push(`STDOUT:\n${cleanOut}`);
  if (cleanErr) parts.push(`ERROR:\n${cleanErr}`);
  return safeClipText(parts.join("\n\n"), MAX_TEST_OUTPUT_UTF8_BYTES);
}

/* ---------------- Zero-dependency syntax highlighting ---------------- */

const escapeCodeHtml = (text) => String(text ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const SYNTAX_RULES = {
  javascript: {
    re: /(\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$))|("(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?|`(?:\\[\s\S]|[^`\\])*`?)|(\b(?:0[xX][\da-fA-F_]+|0[bB][01_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?n?)\b)|([A-Za-z_$][\w$]*)/g,
    keywords: new Set("async await break case catch class const continue debugger default delete do else export extends finally for from function if import in instanceof let new of return static super switch this throw try typeof var void while yield".split(" ")),
    literals: new Set(["true", "false", "null", "undefined", "NaN", "Infinity"]),
    definers: new Set(["function", "class"]),
  },
  python: {
    re: /(#[^\n]*)|((?:[rRbBfFuU]{0,2})(?:"""[\s\S]*?(?:"""|$)|\'\'\'[\s\S]*?(?:\'\'\'|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|(\b(?:0[xX][\da-fA-F_]+|0[bB][01_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?j?)\b)|([A-Za-z_]\w*)/g,
    keywords: new Set("and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case".split(" ")),
    literals: new Set(["True", "False", "None", "self", "cls"]),
    definers: new Set(["def", "class"]),
  },
};

export function highlightCode(source, language) {
  const text = String(source ?? ""), rules = SYNTAX_RULES[language];
  if (!rules) return escapeCodeHtml(text);
  const re = new RegExp(rules.re.source, "g");
  let out = "", last = 0, prevWord = "", m;
  while ((m = re.exec(text)) !== null) {
    if (!m[0]) { re.lastIndex += 1; continue; }
    if (m.index > last) out += escapeCodeHtml(text.slice(last, m.index));
    const tok = m[0];
    let cls = m[1] !== undefined ? "syn-com"
      : m[2] !== undefined ? "syn-str"
      : m[3] !== undefined ? "syn-num"
      : rules.keywords.has(tok) ? "syn-kw"
      : rules.literals.has(tok) ? "syn-lit"
      : rules.definers.has(prevWord) ? "syn-def" : "";
    if (!cls) {
      let i = re.lastIndex;
      while (text[i] === " ") i += 1;
      if (text[i] === "(") cls = "syn-fn";
    }
    out += cls ? `<span class="${cls}">${escapeCodeHtml(tok)}</span>` : escapeCodeHtml(tok);
    prevWord = m[4] !== undefined ? tok : m[1] === undefined ? "" : prevWord;
    last = re.lastIndex;
  }
  return last < text.length ? out + escapeCodeHtml(text.slice(last)) : out;
}

/* ---------------- Human-readable test output ---------------- */

const RAW_FRAME_RE = /^\s*at\s|_sandbox_worker\.js|https?:\/\/(?:127\.0\.0\.1|localhost)[^\s)]*|^\s*File ".*", line \d+|^Traceback \(most recent call last\):|^\s*(?:eval|anonymous)@|pyodide\.asm|<anonymous>:\d+/;
const PASS_LINE_RE = /^\s*(?:✓|✔|✅|\[?\s*(?:pass(?:ed)?|ok)\s*\]?(?=[\s:·\-–—]|$))/i;
const FAIL_LINE_RE = /^\s*(?:✗|✘|×|❌|\[?\s*(?:fail(?:ed|ure)?|not ok|error)\s*\]?(?=[\s:·\-–—]|$))/i;
const ALL_PASS_RE = /all\s+(?:\d+\s+)?tests?\s+passed/i;
const stripResultMarker = (line) => line.replace(PASS_LINE_RE, "").replace(FAIL_LINE_RE, "").replace(/^[\s:·\-–—]+/, "").trim();

export function summarizeTestOutput({ stdout = "", error = "" } = {}) {
  const rows = [], trace = [];
  const pushLine = (line, fromError) => {
    const text = String(line).replace(/\s+$/, "");
    if (!text.trim()) return;
    if (RAW_FRAME_RE.test(text)) return trace.push(text);
    if (ALL_PASS_RE.test(text)) {
      const raw = stripResultMarker(text) || text.trim();
      rows.push({ tone: "pass", text: raw === raw.toUpperCase() ? raw[0] + raw.slice(1).toLowerCase() : raw, summary: true });
    } else if (PASS_LINE_RE.test(text)) rows.push({ tone: "pass", text: stripResultMarker(text) || "Passed" });
    else if (FAIL_LINE_RE.test(text) || fromError) rows.push({ tone: "fail", text: stripResultMarker(text) || text.trim() });
    else rows.push({ tone: "info", text: text.trim() });
  };
  String(stdout || "").split("\n").forEach((l) => pushLine(l, false));
  let errHeadSeen = false;
  for (const l of String(error || "").split("\n")) {
    if (!l.trim()) continue;
    if (RAW_FRAME_RE.test(l)) trace.push(l.replace(/\s+$/, ""));
    else if (!errHeadSeen) { errHeadSeen = true; pushLine(l, true); }
    else rows.push({ tone: "detail", text: l.trim() });
  }
  return {
    rows, rawTrace: trace.join("\n"),
    passCount: rows.filter((r) => r.tone === "pass" && !r.summary).length,
    failCount: rows.filter((r) => r.tone === "fail").length,
  };
}

const shortRunId = () => `run_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

/* ---------------- Canonical Coding Runner State Derivation ---------------- */

export function deriveCodingRunnerState({
  language = "javascript", activeRun = null, matchingResult = null, cancelled = false,
  staleResult = false, testsPresent = false, pyodideInstalled = false, pyodideInstalling = false, pyodideUninstalling = false,
} = {}) {
  const baseActions = ["switch_language", "edit_code", "reset_starter", "ask_ai_review"];
  const make = (status, pillText, consoleMeta, consoleBodyDefault, extra = {}) => ({
    status, pillText, pillTone: "neutral", canRun: false, canCancel: false, runButtonText: "Run Tests",
    consoleMeta, consoleBodyDefault, consoleTone: "neutral", allowedActions: baseActions, ...extra,
  });
  const runnable = (status, pillText, consoleMeta, consoleBodyDefault, extra = {}) =>
    make(status, pillText, consoleMeta, consoleBodyDefault, { canRun: true, allowedActions: ["run_tests", ...baseActions], ...extra });

  if (activeRun) {
    const runLang = activeRun.language || "javascript", runLabel = runLang === "python" ? "Python" : "JS";
    const runningExtra = { pillTone: "running", canCancel: true, runButtonText: "Running…", allowedActions: ["cancel_run", ...baseActions] };
    if (runLang === language) {
      if (language === "python" && !activeRun.booted) {
        return make("booting_pyodide", activeRun.phase === "loading" ? "Loading Python…" : "Starting Python…", "Starting isolated local Pyodide runtime…", "Booting local Python WASM runtime…", runningExtra);
      }
      return make("running", "Running…", "Running inside isolated sandbox…", "Executing tests…", runningExtra);
    }
    const otherActions = ["cancel_run", ...baseActions];
    if (language === "python" && !pyodideInstalled && !pyodideInstalling && !pyodideUninstalling) otherActions.splice(1, 0, "install_pyodide");
    return make("running_other_lang", `Running ${runLabel}…`, `${runLabel} test run is still in progress — cancel or wait to run here`, `Waiting for active ${runLabel} sandbox run to finish (or click Cancel).`, { ...runningExtra, allowedActions: otherActions });
  }
  if (language === "pseudocode") return make("pseudocode", "Whiteboard Mode", "Whiteboard pseudocode mode (no test runner)", "Talk through your approach and click “Ask AI to review code” for feedback.");
  if (language === "python" && pyodideUninstalling) return make("pyodide_uninstalling", "Removing Python…", "Offline Python runner is being removed…", "Offline Python runner is currently being uninstalled.", { pillTone: "running" });
  if (language === "python" && pyodideInstalling) return make("pyodide_installing", "Installing Python…", "Downloading local Pyodide WASM pack…", "Installing offline Python runtime (~14 MB)…", { pillTone: "running" });
  if (language === "python" && !pyodideInstalled) return make("pyodide_missing", "Python runner not added", "Add the Python runner above to run tests", "You can write Python now. Tests run on this Mac once the runner is added.", { allowedActions: ["install_pyodide", ...baseActions] });
  if (!testsPresent) return make("no_tests", "No Tests", "No tests to run", "Add executable assertions in the Test Suite tab to run tests.");
  if (cancelled || matchingResult?.status === "cancelled") return runnable("cancelled", "Cancelled", "Test run cancelled — press Run Tests to run again", "Test execution was cancelled before completion.");

  const ms = formatDurationMs(matchingResult?.durationMs), st = matchingResult?.status;
  if (st === "passed") return runnable("passed", `Tests Passed${ms ? ` · ${ms}` : ""}`, `All assertions passed${ms ? ` in ${ms}` : ""}`, "Completed with no output.", { pillTone: "pass", consoleTone: "pass" });
  if (st === "timeout") return runnable("timeout", "Timed Out", "Execution terminated (timeout)", "Execution timed out.", { pillTone: "fail", consoleTone: "fail" });
  if (st === "failed") return runnable("failed", "Tests Failed", `Test failure${ms ? ` after ${ms}` : ""}`, "Tests failed.", { pillTone: "fail", consoleTone: "fail" });
  if (st === "saved") return runnable("saved", "Ready", "Saved output", "Saved output.");
  if (staleResult) return runnable("stale", "Modified", "Buffer edited since last run — press Run Tests to re-verify", "Previous test output cleared because the code or test suite changed.");
  return runnable("ready", "Ready", "Press Run Tests or ⌘/Ctrl+Enter", "No test runs yet for this language.");
}

/* ---------------- Coding Studio Plugin ---------------- */

const EDITOR_HINT_DEFAULT = "<kbd>Tab</kbd> indents · <kbd>Esc</kbd> then <kbd>Tab</kbd> leaves the editor · <kbd>⌘↵</kbd> runs tests";
const EDITOR_HINT_ESCAPED = "Press <kbd>Tab</kbd> or <kbd>⇧Tab</kbd> to leave the editor — or keep typing to stay";
const PY_TIMEOUT_MSG = `Python execution timed out after ${(PY_RUN_TIMEOUT_MS / 1000).toFixed(1)}s (possible infinite loop).`;
const JS_TIMEOUT_MSG = `Execution timed out after ${(JS_TIMEOUT_MS / 1000).toFixed(1)}s (possible infinite loop or unresolved promise).`;
const RESULT_STATUSES = new Set(["passed", "failed", "timeout", "saved"]);

function renderCodingShellHtml(langBtns) {
  return `<div class="cs-studio" data-cs-root>
    <div class="cs-header">
      <div class="cs-header-left"><span class="practice-kicker">Editor</span><span class="cs-status-pill" data-cs-status role="status" aria-live="polite">Ready</span></div>
      <div class="cs-header-actions">
        <button type="button" class="sd-chip-btn" data-cs-hints-toggle title="Reveal the approach one step at a time">Guided steps</button>
        <button type="button" class="btn btn-quiet btn-xs sd-review-btn" data-cs-review title="Send your code and latest test results to your interviewer"><svg class="sd-review-glyph" viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><path d="M8 1.6l1.5 4.1 4.1 1.5-4.1 1.5L8 12.8 6.5 8.7 2.4 7.2l4.1-1.5z" fill="currentColor"/></svg><span>Ask AI to review</span></button>
        <button type="button" class="btn btn-quiet btn-xs cs-cancel-btn hidden" data-cs-cancel title="Cancel active sandbox run">Cancel</button>
        <button type="button" class="btn btn-primary btn-xs cs-run-btn" data-cs-run title="Run unit tests (⌘/Ctrl+Enter)">Run Tests</button>
      </div>
    </div>
    <div class="cs-hints-panel hidden" data-cs-hints></div>
    <div class="cs-toolbar">
      <div class="cs-lang-group" role="group" aria-label="Programming language">${langBtns}</div>
      <span class="sd-toolbar-spacer" aria-hidden="true"></span>
      <div class="cs-tab-group" role="tablist" aria-label="Editor view"><button type="button" role="tab" class="cs-tab-btn active" data-cs-tab="solution">Solution</button><button type="button" role="tab" class="cs-tab-btn" data-cs-tab="tests">Tests</button></div>
      <button type="button" class="sd-icon-btn" data-cs-reset title="Restore the starter code for this language" aria-label="Restore starter code"><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3.2 8a4.8 4.8 0 108-3.6M3.2 2.6v3.2h3.2" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
    </div>
    <div class="cs-py-banner hidden" data-cs-py-banner></div>
    <div class="cs-editor-wrap">
      <pre class="cs-gutter" data-cs-gutter aria-hidden="true">1</pre>
      <div class="cs-code-layer"><pre class="cs-highlight" data-cs-highlight aria-hidden="true"></pre><textarea class="cs-textarea" data-cs-editor spellcheck="false" autocomplete="off" autocapitalize="off" aria-label="Code editor (press Escape then Tab to move focus out of the editor)"></textarea></div>
    </div>
    <div class="cs-editor-hint" data-cs-editor-hint aria-live="polite">${EDITOR_HINT_DEFAULT}</div>
    <div class="cs-console" data-cs-console>
      <div class="cs-console-head"><span class="practice-kicker">Test results</span><span class="cs-console-meta" data-cs-console-meta role="status" aria-live="polite">Press Run Tests or ⌘/Ctrl+Enter</span></div>
      <div class="cs-console-body" data-cs-console-body></div>
    </div>
  </div>`;
}

export function createCodingStudioPlugin({ escapeHtml, showToast, clientMachines = null, getAddons, onAddonsUpdated, packOps = null }) {
  const sharedPackOps = packOps || createPackOpTracker();
  return function mountCodingStudio({ containerEl, session, onWorkspaceChange, onAskAiReview }) {
    const getCurrentQuestion = (sess = state.session) => {
      const qs = sess?.questions || [];
      return qs.length ? qs[Math.min(sess?.current_question_index || 0, qs.length - 1)] || qs[0] : null;
    };
    const initialAddons = getAddons?.() || null;
    const initialWs = normalizeCodingWorkspace(getCurrentQuestion(session), session?.workspace_context, initialAddons);
    const initialResultsByLang = { javascript: null, python: null };
    if (initialWs.testOutput && isExecLang(initialWs.language)) {
      const out = initialWs.testOutput;
      initialResultsByLang[initialWs.language] = {
        status: out.startsWith("[PASSED]") ? "passed" : out.startsWith("[TIMEOUT]") ? "timeout" : out.startsWith("[FAILED]") ? "failed" : "saved",
        durationMs: null, stdout: out, error: "",
        codeSnap: initialWs.codeByLang[initialWs.language], testsSnap: initialWs.testsByLang[initialWs.language], summary: out,
      };
    }

    const state = {
      session, addons: initialAddons, language: initialWs.language, activeTab: "solution",
      codeByLang: initialWs.codeByLang, testsByLang: initialWs.testsByLang,
      resultsByLang: initialResultsByLang, cancelledByLang: { javascript: null, python: null },
      hintsOpen: false, revealedHints: 0, lastLineCount: 0, tabEscaped: false, destroyed: false,
    };
    const runnerMachine = createMachine({
      name: "codingStudio", initial: "idle", registry: clientMachines,
      transitions: { idle: ["booting_pyodide", "running"], booting_pyodide: ["running", "idle"], running: ["idle"] },
    });

    let activeRun = null, warmPySpare = null, resetConfirmTimer = null, resetConfirmArmed = false;

    const q = (sel) => containerEl.querySelector(sel);
    const notifyChanged = () => onWorkspaceChange?.();
    const matchesBuf = (rec, lang) => Boolean(rec && rec.codeSnap === state.codeByLang[lang] && rec.testsSnap === state.testsByLang[lang]);
    const getMatchingResult = (lang = state.language) => (isExecLang(lang) && matchesBuf(state.resultsByLang[lang], lang) ? state.resultsByLang[lang] : null);
    const isCancelledForBuf = (lang = state.language) => isExecLang(lang) && matchesBuf(state.cancelledByLang[lang], lang);
    const hasStaleResult = (lang = state.language) => Boolean(isExecLang(lang) && state.resultsByLang[lang] && !matchesBuf(state.resultsByLang[lang], lang));
    const activeEditorText = () => (state.activeTab === "tests" ? state.testsByLang[state.language] : state.codeByLang[state.language]) ?? "";
    const getPyodidePackFlags = () => {
      const pyPack = findPyPack(state.addons);
      return {
        installed: isPyodidePackInstalled(state.addons),
        installing: sharedPackOps.isInstalling("pyodide_python") || pyPack?.state === "installing",
        uninstalling: sharedPackOps.isUninstalling("pyodide_python") || pyPack?.state === "uninstalling",
      };
    };
    const getDerivedRunnerState = () => {
      const py = getPyodidePackFlags();
      return deriveCodingRunnerState({
        language: state.language, activeRun, matchingResult: getMatchingResult(),
        cancelled: isCancelledForBuf(), staleResult: hasStaleResult(),
        testsPresent: hasExecutableTests(state.testsByLang[state.language], state.language),
        pyodideInstalled: py.installed, pyodideInstalling: py.installing, pyodideUninstalling: py.uninstalling,
      });
    };
    const setActiveEditorText = (val) => {
      const clipped = safeClipText(val, MAX_CODE_UTF8_BYTES);
      if (isExecLang(state.language)) state.cancelledByLang[state.language] = null;
      if (state.activeTab === "tests") state.testsByLang[state.language] = clipped;
      else state.codeByLang[state.language] = clipped;
    };

    function syncGutter(text) {
      const layer = q("[data-cs-highlight]");
      const key = `${state.language}\u0000${text}`;
      if (layer && state.lastHighlightKey !== key) {
        state.lastHighlightKey = key;
        layer.innerHTML = `${highlightCode(text, state.language)}\n`;
        const editor = q("[data-cs-editor]");
        if (editor) { layer.scrollTop = editor.scrollTop; layer.scrollLeft = editor.scrollLeft; }
      }
      const gutter = q("[data-cs-gutter]");
      const lines = Math.max(1, (text.match(/\n/g) || []).length + 1);
      if (gutter && lines !== state.lastLineCount) {
        state.lastLineCount = lines;
        gutter.textContent = Array.from({ length: lines }, (_, i) => i + 1).join("\n");
      }
    }

    function renderEditorHint() {
      const hint = q("[data-cs-editor-hint]");
      if (!hint) return;
      hint.classList.toggle("is-escaped", state.tabEscaped);
      hint.innerHTML = state.tabEscaped ? EDITOR_HINT_ESCAPED : EDITOR_HINT_DEFAULT;
    }
    const setTabEscaped = (next) => {
      const val = Boolean(next);
      if (state.tabEscaped !== val) { state.tabEscaped = val; renderEditorHint(); }
    };

    function renderStatusPill() {
      const pill = q("[data-cs-status]"), runBtn = q("[data-cs-run]"), cancelBtn = q("[data-cs-cancel]");
      const derived = getDerivedRunnerState();
      if (pill) {
        pill.classList.remove("is-pass", "is-fail", "is-running");
        pill.textContent = derived.pillText;
        if (derived.pillTone !== "neutral") pill.classList.add(`is-${derived.pillTone}`);
      }
      if (runBtn) { runBtn.disabled = !derived.canRun; runBtn.textContent = derived.runButtonText; }
      if (cancelBtn) { cancelBtn.classList.toggle("hidden", !derived.canCancel); cancelBtn.disabled = !derived.canCancel; }
    }

    function renderHints() {
      const box = q("[data-cs-hints]"), btn = q("[data-cs-hints-toggle]");
      if (!box) return;
      const hints = Array.isArray(getCurrentQuestion()?.follow_ups) ? getCurrentQuestion().follow_ups.filter(Boolean) : [];
      if (btn) {
        btn.textContent = hints.length ? `Guided steps ${Math.min(state.revealedHints, hints.length)}/${hints.length}` : "Guided steps";
        btn.classList.toggle("is-open", !!state.hintsOpen);
        btn.setAttribute("aria-expanded", String(!!state.hintsOpen));
      }
      box.classList.toggle("hidden", !state.hintsOpen);
      if (!state.hintsOpen) return;
      if (!hints.length) return void (box.innerHTML = `<div class="cs-hints-empty">Start by stating your invariant & complexity, then test a small edge case by hand.</div>`);
      const visible = hints.slice(0, state.revealedHints);
      const actionHtml = state.revealedHints < hints.length
        ? `<button type="button" class="btn btn-quiet btn-xs" data-cs-reveal-hint>Reveal step ${state.revealedHints + 1} of ${hints.length}</button>`
        : `<span class="cs-hints-done">All ${hints.length} steps revealed</span>`;
      const listHtml = visible.length
        ? `<ol class="cs-hints-list">${visible.map((h) => `<li>${escapeHtml(h)}</li>`).join("")}</ol>`
        : `<div class="cs-hints-empty">Sketch your approach first — reveal a step only when you want a nudge.</div>`;
      box.innerHTML = `<div class="cs-hints-inner"><div class="cs-hints-head"><span class="practice-kicker">Guided steps</span>${actionHtml}</div>${listHtml}</div>`;
    }
    function renderPyBanner() {
      const banner = q("[data-cs-py-banner]");
      if (!banner) return;
      const { installed, installing, uninstalling } = getPyodidePackFlags(), busy = installing || uninstalling;
      const needsPyodide = state.language === "python" && (!installed || busy);
      banner.classList.toggle("hidden", !needsPyodide);
      if (!needsPyodide) return void (banner.innerHTML = "");
      banner.innerHTML = `<div class="cs-py-banner-text"><strong>${uninstalling ? "Removing the Python test runner…" : "Run Python tests on this Mac"}</strong> Add the local Python test runner (14 MB) to run tests offline. You can still write Python and ask for a review right now.</div><div class="cs-py-banner-actions"><button type="button" class="btn btn-ink btn-xs" data-cs-install-pyodide ${busy ? "disabled" : ""}>${installing ? "Downloading…" : uninstalling ? "Removing…" : "Add Python runner"}</button><button type="button" class="btn btn-quiet btn-xs" data-cs-switch-js ${busy ? "disabled" : ""}>Switch to JavaScript</button></div>`;
    }
    function renderToolbarAndEditor({ preserveCursor = false } = {}) {
      containerEl.querySelectorAll("[data-cs-lang]").forEach((b) => b.classList.toggle("active", b.getAttribute("data-cs-lang") === state.language));
      const testsTab = q('[data-cs-tab="tests"]'), isPseudo = state.language === "pseudocode";
      if (testsTab) {
        testsTab.classList.toggle("hidden", isPseudo);
        if (isPseudo && state.activeTab === "tests") state.activeTab = "solution";
      }
      containerEl.querySelectorAll("[data-cs-tab]").forEach((b) => {
        const active = b.getAttribute("data-cs-tab") === state.activeTab;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      const editor = q("[data-cs-editor]");
      if (!editor) return;
      const nextText = activeEditorText();
      if (!preserveCursor || editor.value !== nextText) editor.value = nextText;
      editor.placeholder = state.activeTab === "tests" ? "Edit or add unit test assertions here…"
        : isPseudo ? "Outline your algorithm, data structures, edge cases, and Big-O complexity…" : "Write your solution here…";
      syncGutter(editor.value);
    }
    const renderConsolePlain = (body, text) => { body.innerHTML = `<p class="cs-out-empty">${escapeHtml(text || "")}</p>`; };
    function renderConsole() {
      const meta = q("[data-cs-console-meta]"), body = q("[data-cs-console-body]");
      if (!body || !meta) return;
      body.classList.remove("is-pass", "is-fail");
      const derived = getDerivedRunnerState();
      meta.textContent = derived.consoleMeta;
      if (derived.consoleTone !== "neutral") body.classList.add(`is-${derived.consoleTone}`);
      if (!RESULT_STATUSES.has(derived.status)) return renderConsolePlain(body, derived.consoleBodyDefault);
      const currentRes = getMatchingResult();
      const digest = summarizeTestOutput({ stdout: currentRes?.stdout || "", error: currentRes?.error || "" });
      if (!digest.rows.length && !digest.rawTrace) return renderConsolePlain(body, currentRes?.summary || derived.consoleBodyDefault);
      const marks = { pass: "✓", fail: "✕" }, labels = { pass: "Pass", fail: "Fail" };
      const plain = !digest.rows.some((r) => r.tone === "pass" || r.tone === "fail");
      const rowsHtml = digest.rows.map((r) => `<li class="cs-out-row is-${r.tone}${r.summary ? " is-summary" : ""}"><span class="cs-out-mark" aria-hidden="true">${marks[r.tone] ?? ""}</span>${labels[r.tone] ? `<span class="cs-out-label">${labels[r.tone]}</span>` : ""}<span class="cs-out-text">${escapeHtml(r.text)}</span></li>`).join("");
      const traceHtml = digest.rawTrace ? `<details class="cs-raw-trace"><summary>Show raw trace</summary><pre>${escapeHtml(digest.rawTrace)}</pre></details>` : "";
      const listHtml = rowsHtml ? `<ul class="cs-out-rows${plain ? " is-plain" : ""}">${rowsHtml}</ul>` : "";
      body.innerHTML = `${listHtml}${traceHtml}`;
    }

    const renderRunnerUI = () => { renderStatusPill(); renderConsole(); };
    const renderAll = (opts = {}) => { renderStatusPill(); renderHints(); renderPyBanner(); renderToolbarAndEditor(opts); renderEditorHint(); renderConsole(); };
    const syncEditorChange = (val) => { setActiveEditorText(val); syncGutter(val); renderRunnerUI(); notifyChanged(); };

    /* ---------------- Sandboxed Workers + Warm Python Spare ---------------- */

    const killWorker = (w) => {
      if (!w) return;
      w.onmessage = w.onerror = null;
      try { w.terminate(); } catch {}
    };
    const disposeWarmPySpare = () => {
      if (!warmPySpare) return;
      killWorker(warmPySpare.worker);
      warmPySpare = null;
    };

    function armWarmPySpare() {
      if (state.destroyed || warmPySpare || activeRun || state.language !== "python") return;
      const py = getPyodidePackFlags();
      if (!py.installed || py.installing || py.uninstalling) return;
      try {
        const w = new Worker("/static/py_sandbox_worker.js"), entry = { worker: w, ready: false };
        w.onmessage = (ev) => {
          if (warmPySpare !== entry) return;
          if (ev.data?.type === "warm_ready") entry.ready = true;
          else if (ev.data?.type === "warm_error") disposeWarmPySpare();
        };
        w.onerror = () => { if (warmPySpare === entry) disposeWarmPySpare(); };
        warmPySpare = entry;
        w.postMessage({ type: "prewarm" });
      } catch { warmPySpare = null; }
    }

    function terminateActiveRun(reason = "terminate") {
      if (!activeRun) return null;
      const run = activeRun;
      activeRun = null;
      if (run.timer) clearTimeout(run.timer);
      killWorker(run.worker);
      clientMachines?.endOp?.("coding_test_run");
      if (runnerMachine.state !== "idle") runnerMachine.transition("idle", { event: reason });
      return run;
    }

    function cancelActiveRun() {
      const run = terminateActiveRun("cancel_run");
      if (!run) return;
      state.cancelledByLang[run.language] = { codeSnap: run.codeSnap, testsSnap: run.testsSnap };
      if (state.destroyed) return;
      renderRunnerUI();
      showToast("Cancelled running tests.", 2000);
      if (run.language === "python") armWarmPySpare();
    }

    function finishRun(runRef, { ok, stdout, error, durationMs, timedOut = false }) {
      if (state.destroyed || activeRun !== runRef) return;
      const status = timedOut ? "timeout" : ok ? "passed" : "failed";
      terminateActiveRun(status);
      const cleanStdout = safeClipText(stdout || "", 3000), cleanError = safeClipText(error || "", 1800);
      state.cancelledByLang[runRef.language] = null;
      state.resultsByLang[runRef.language] = {
        status, durationMs: Number.isFinite(durationMs) ? Math.max(0, Math.round(durationMs)) : null,
        stdout: cleanStdout, error: cleanError, codeSnap: runRef.codeSnap, testsSnap: runRef.testsSnap,
        summary: formatTestRunSummary({ language: runRef.language, ok, stdout: cleanStdout, error: cleanError, durationMs, timedOut }),
      };
      renderRunnerUI();
      notifyChanged();
      if (runRef.language === "python") armWarmPySpare();
    }

    function launchIsolatedWorker(language, code, tests) {
      terminateActiveRun("restart");
      state.cancelledByLang[language] = null;
      const runId = shortRunId();
      let worker, usedWarmSpare = false;
      if (language === "python" && warmPySpare) {
        ({ worker, ready: usedWarmSpare } = warmPySpare);
        warmPySpare = null;
      } else {
        try {
          worker = new Worker(language === "python" ? "/static/py_sandbox_worker.js" : "/static/js_sandbox_worker.js");
        } catch (err) {
          const ref = { id: runId, worker: null, timer: null, booted: true, phase: "running", language, codeSnap: code, testsSnap: tests };
          activeRun = ref;
          return finishRun(ref, { ok: false, stdout: "", error: `Could not launch sandbox worker: ${err.message || err}`, durationMs: 0 });
        }
      }

      const bootingPy = language === "python" && !usedWarmSpare;
      const runRef = { id: runId, worker, timer: null, booted: !bootingPy, phase: bootingPy ? "starting" : "running", language, codeSnap: code, testsSnap: tests };
      activeRun = runRef;
      clientMachines?.beginOp?.("coding_test_run", { language, runId });
      runnerMachine.transition(bootingPy ? "booting_pyodide" : "running", { event: "launch_worker", reason: language });

      const armTimer = (ms, error) => {
        if (runRef.timer) clearTimeout(runRef.timer);
        runRef.timer = setTimeout(() => finishRun(runRef, { ok: false, stdout: "", error, durationMs: ms, timedOut: true }), ms);
      };
      if (language === "javascript") armTimer(JS_TIMEOUT_MS, JS_TIMEOUT_MSG);
      else if (usedWarmSpare) armTimer(PY_RUN_TIMEOUT_MS, PY_TIMEOUT_MSG);
      else armTimer(PY_BOOT_TIMEOUT_MS, "Local Pyodide WASM runtime took too long to boot. Try reinstalling Offline Python in Settings → Add-Ons.");

      worker.onmessage = (ev) => {
        if (state.destroyed || activeRun !== runRef) return;
        const msg = ev.data || {};
        if (msg.runId !== runId) return;
        if (language === "python" && msg.type === "status") {
          if (!runRef.booted && typeof msg.status === "string" && msg.status.trim()) {
            runRef.phase = msg.status.trim();
            renderRunnerUI();
          }
          return;
        }
        if (language === "python" && msg.type === "ready") {
          if (runRef.booted) return;
          runRef.booted = true;
          runRef.phase = "running";
          runnerMachine.transition("running", { event: "pyodide_ready" });
          renderRunnerUI();
          return armTimer(PY_RUN_TIMEOUT_MS, PY_TIMEOUT_MSG);
        }
        if (msg.type === "result") finishRun(runRef, { ok: Boolean(msg.ok), stdout: msg.stdout || "", error: msg.error || "", durationMs: msg.duration_ms });
      };
      worker.onerror = (err) => {
        if (!state.destroyed && activeRun === runRef) finishRun(runRef, { ok: false, stdout: "", error: err.message || "Sandbox worker runtime error.", durationMs: 0 });
      };
      renderRunnerUI();
      worker.postMessage({ type: "run", runId, code, tests });
    }

    function runTests() {
      if (activeRun) return;
      if (state.language === "pseudocode") return showToast("Switch to JavaScript or Python to execute unit tests.", 2400);
      if (state.language === "python") {
        const py = getPyodidePackFlags();
        if (py.installing || py.uninstalling) return showToast(py.uninstalling ? "Offline Python runner is currently being removed." : "Offline Python runner is still installing.", 2400);
        if (!py.installed) return showToast("Install Offline Python (~14 MB) above to run Python tests locally.", 2800);
      }
      const code = state.codeByLang[state.language] || "", tests = state.testsByLang[state.language] || "";
      if (!hasExecutableTests(tests, state.language)) return showToast("No tests to run — add assertions in the Test Suite tab first.", 2600);
      launchIsolatedWorker(state.language, code, tests);
    }

    const syncAddons = (next) => {
      onAddonsUpdated?.(next);
      if (!state.destroyed) state.addons = getAddons?.() || next;
    };

    async function installPyodideInline() {
      if (!sharedPackOps.begin("pyodide_python", "installing")) return;
      renderPyBanner();
      renderRunnerUI();
      let refreshedFromResponse = false, startedInBackground = false;
      try {
        const res = await fetch("/api/addons/pyodide_python/install?background=true", { method: "POST" });
        const data = await res.json().catch(() => ({}));
        if (data?.addons) { refreshedFromResponse = true; syncAddons(data.addons); }
        if (!res.ok) throw new Error(formatApiDetail(data.detail, "Pyodide installation failed."));
        if (state.destroyed) return;
        const authoritative = getAddons?.() || data?.addons || state.addons;
        if (findPyPack(authoritative)?.state === "installing") {
          startedInBackground = true;
          return showToast("Downloading offline Python runner in the background…", 2800);
        }
        showToast(
          isPyodidePackInstalled(authoritative)
            ? "Offline Python runner (Pyodide) installed! You can now run Python tests offline."
            : "Offline Python installation is still finalizing — please check Add-Ons.",
          3200
        );
      } catch (err) {
        if (!state.destroyed) showToast(String(err.message || err), 3600);
      } finally {
        if (!startedInBackground && findPyPack(getAddons?.() || state.addons)?.state !== "installing") sharedPackOps.end("pyodide_python");
        if (!refreshedFromResponse) {
          try {
            const freshRes = await fetch("/api/addons");
            if (freshRes.ok) syncAddons(await freshRes.json());
          } catch {}
        }
        if (!state.destroyed) renderAll({ preserveCursor: true });
      }
    }
    const setResetBtnArmed = (armed) => {
      const btn = q("[data-cs-reset]");
      if (!btn) return;
      btn.classList.toggle("is-armed", armed);
      btn.title = armed ? "Click again to confirm reset (undoable with Cmd+Z)" : "Restore starter code";
      btn.setAttribute("aria-label", armed ? "Confirm restore starter code" : "Restore starter code");
    };
    const clearResetConfirmArm = () => {
      if (resetConfirmTimer) { clearTimeout(resetConfirmTimer); resetConfirmTimer = null; }
      if (resetConfirmArmed) { resetConfirmArmed = false; setResetBtnArmed(false); }
    };
    function insertTextPreservingUndo(ta, start, end, text) {
      if (!ta) return;
      ta.focus();
      ta.setSelectionRange(start, end);
      let usedExec = false;
      try { if (typeof document.execCommand === "function") usedExec = document.execCommand("insertText", false, text); } catch {}
      if (usedExec) return;
      if (typeof ta.setRangeText === "function") ta.setRangeText(text, start, end, "end");
      else { ta.value = ta.value.slice(0, start) + text + ta.value.slice(end); ta.selectionStart = ta.selectionEnd = start + text.length; }
    }

    function resetStarterForActiveTab() {
      const curQ = getCurrentQuestion(), isTests = state.activeTab === "tests";
      const fallback = state.language === "python" ? "# Write your Python solution here\n" : "// Write your solution here\n";
      const targetText = safeClipText(
        isTests ? (typeof curQ?.tests?.[state.language] === "string" ? curQ.tests[state.language] : "")
          : (typeof curQ?.starter_code?.[state.language] === "string" ? curQ.starter_code[state.language] : fallback),
        MAX_CODE_UTF8_BYTES
      );
      if (activeEditorText() !== targetText && !resetConfirmArmed) {
        resetConfirmArmed = true;
        setResetBtnArmed(true);
        resetConfirmTimer = setTimeout(clearResetConfirmArm, 4500);
        return showToast("Click Reset again to restore starter code (undoable with Cmd+Z).", 3400);
      }
      clearResetConfirmArm();
      if (isExecLang(state.language)) state.cancelledByLang[state.language] = null;
      const ta = q("[data-cs-editor]");
      if (ta) { insertTextPreservingUndo(ta, 0, ta.value.length, targetText); syncEditorChange(ta.value); }
      else { setActiveEditorText(targetText); renderAll(); notifyChanged(); }
      showToast(isTests ? "Restored curated test suite." : "Restored starter code.", 2000);
    }

    /* ---------------- Event Handlers ---------------- */

    const switchLanguage = (nextLang) => {
      if (!VALID_LANG_IDS.has(nextLang) || nextLang === state.language) return;
      clearResetConfirmArm();
      if (state.language === "python") disposeWarmPySpare();
      state.language = nextLang;
      if (nextLang === "pseudocode") state.activeTab = "solution";
      renderAll();
      notifyChanged();
      if (nextLang === "python") armWarmPySpare();
    };

    const CLICK_ACTIONS = [
      ["[data-cs-lang]", (el) => switchLanguage(el.getAttribute("data-cs-lang"))],
      ["[data-cs-tab]", (el) => {
        const nextTab = el.getAttribute("data-cs-tab");
        if ((nextTab === "solution" || nextTab === "tests") && nextTab !== state.activeTab) {
          clearResetConfirmArm();
          state.activeTab = nextTab;
          renderToolbarAndEditor();
        }
      }],
      ["[data-cs-hints-toggle]", () => { state.hintsOpen = !state.hintsOpen; renderHints(); }],
      ["[data-cs-reveal-hint]", () => {
        const hints = Array.isArray(getCurrentQuestion()?.follow_ups) ? getCurrentQuestion().follow_ups : [];
        if (state.revealedHints < hints.length) { state.revealedHints += 1; renderHints(); }
      }],
      ["[data-cs-reset]", resetStarterForActiveTab],
      ["[data-cs-run]", runTests],
      ["[data-cs-cancel]", cancelActiveRun],
      ["[data-cs-install-pyodide]", installPyodideInline],
      ["[data-cs-switch-js]", () => switchLanguage("javascript")],
      ["[data-cs-review]", () => {
        if (!(state.codeByLang[state.language] || "").trim()) return showToast("Write a bit of code or pseudocode first before asking for a review.", 2400);
        notifyChanged();
        const st = getMatchingResult()?.status;
        onAskAiReview?.(
          st === "passed" ? "My tests are currently passing — please review my solution for edge cases, time/space complexity, and code clarity."
            : st === "failed" || st === "timeout" ? "I hit a test failure — please give me a gentle, non-spoiler hint on what might be going wrong in my code."
            : "Please review my current code approach — highlight what looks solid and probe one edge case or complexity trade-off."
        );
      }],
    ];

    function onClick(ev) {
      for (const [sel, fn] of CLICK_ACTIONS) {
        const hit = ev.target.closest(sel);
        if (hit) return fn(hit);
      }
    }
    const onInput = (ev) => { if (ev.target.matches("[data-cs-editor]")) { setTabEscaped(false); syncEditorChange(ev.target.value); } };
    const onScroll = (ev) => {
      if (!ev.target.matches("[data-cs-editor]")) return;
      const gutter = q("[data-cs-gutter]"), layer = q("[data-cs-highlight]");
      if (gutter) gutter.scrollTop = ev.target.scrollTop;
      if (layer) { layer.scrollTop = ev.target.scrollTop; layer.scrollLeft = ev.target.scrollLeft; }
    };

    function onKeyDown(ev) {
      if (!ev.target?.matches?.("[data-cs-editor]")) return;
      const ta = ev.target;
      if (ev.key === "Escape") return setTabEscaped(true);
      if (ev.key === "Shift" || ev.key === "Control" || ev.key === "Alt" || ev.key === "Meta") return;
      if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") { ev.preventDefault(); setTabEscaped(false); return runTests(); }

      const indent = (CODING_LANGUAGES.find((l) => l.id === state.language) || CODING_LANGUAGES[0]).indent;
      const start = ta.selectionStart, end = ta.selectionEnd, val = ta.value;
      const lineStart = val.lastIndexOf("\n", Math.max(0, start - 1)) + 1;

      if (ev.key === "Tab") {
        if (state.tabEscaped) return setTabEscaped(false);
        ev.preventDefault();
        if (!ev.shiftKey && start === end) {
          insertTextPreservingUndo(ta, start, end, indent);
        } else {
          let deltaStart = 0, deltaEnd = 0;
          const updated = val.slice(lineStart, end).split("\n").map((line, idx) => {
            if (!ev.shiftKey) {
              if (idx === 0) deltaStart = indent.length;
              deltaEnd += indent.length;
              return indent + line;
            }
            const remove = line.startsWith(indent) ? indent.length : line.startsWith("\t") ? 1 : Math.min(line.match(/^ +/)?.[0]?.length || 0, indent.length);
            if (idx === 0) deltaStart = -Math.min(remove, start - lineStart);
            deltaEnd -= remove;
            return line.slice(remove);
          });
          insertTextPreservingUndo(ta, lineStart, end, updated.join("\n"));
          ta.selectionStart = Math.max(lineStart, start + deltaStart);
          ta.selectionEnd = Math.max(ta.selectionStart, end + deltaEnd);
        }
        return syncEditorChange(ta.value);
      }

      setTabEscaped(false);
      if (ev.key === "Enter") {
        const curLine = val.slice(lineStart, start);
        const leading = curLine.match(/^[ \t]*/)?.[0] || "";
        const extra = (state.language === "python" ? /:\s*$/ : /\{\s*$/).test(curLine) ? indent : "";
        if (leading || extra) {
          ev.preventDefault();
          insertTextPreservingUndo(ta, start, end, `\n${leading}${extra}`);
          syncEditorChange(ta.value);
        }
      }
    }

    const langBtns = CODING_LANGUAGES.map((l) => `<button type="button" class="cs-lang-btn" data-cs-lang="${escapeHtml(l.id)}"><span>${escapeHtml(l.label)}</span></button>`).join("");
    containerEl.innerHTML = renderCodingShellHtml(langBtns);
    renderAll();
    if (state.language === "python") armWarmPySpare();

    const editorEl = q("[data-cs-editor]");
    const listeners = [
      [containerEl, "click", onClick], [containerEl, "input", onInput], [containerEl, "keydown", onKeyDown],
      [containerEl, "focusout", (ev) => { if (ev.target?.matches?.("[data-cs-editor]")) setTabEscaped(false); }],
      ...(editorEl ? [[editorEl, "scroll", onScroll]] : []),
    ];
    for (const [target, type, fn] of listeners) target.addEventListener(type, fn);
    const unsubscribePackOps = sharedPackOps.subscribe((packId) => {
      if (state.destroyed || packId !== "pyodide_python") return;
      renderPyBanner();
      renderRunnerUI();
    });

    return {
      getWorkspaceContext() {
        const clipCode = (v) => safeClipText(v || "", MAX_CODE_UTF8_BYTES);
        return {
          language: state.language,
          code: clipCode(state.codeByLang[state.language]),
          test_output: safeClipText(getMatchingResult()?.summary || "", MAX_TEST_OUTPUT_UTF8_BYTES),
          code_by_lang: { javascript: clipCode(state.codeByLang.javascript), python: clipCode(state.codeByLang.python), pseudocode: clipCode(state.codeByLang.pseudocode) },
          tests_by_lang: { javascript: clipCode(state.testsByLang.javascript), python: clipCode(state.testsByLang.python) },
        };
      },
      getStateSnapshot() {
        const derived = getDerivedRunnerState();
        return {
          studio: "coding", language: state.language, activeTab: state.activeTab, runnerState: runnerMachine.state,
          derivedStatus: derived.status, activeRunLanguage: activeRun?.language || null, activeRunPhase: activeRun?.phase || null,
          tabEscaped: state.tabEscaped, hintsOpen: state.hintsOpen, revealedHints: state.revealedHints,
          pyodideInstalled: isPyodidePackInstalled(state.addons), canRun: derived.canRun, canCancel: derived.canCancel, allowedActions: derived.allowedActions,
        };
      },
      updateSession(nextSession) { state.session = nextSession; renderHints(); },
      updateAddons(nextAddons) {
        const wasInstalled = isPyodidePackInstalled(state.addons);
        state.addons = nextAddons;
        const nowInstalled = isPyodidePackInstalled(nextAddons);
        if (wasInstalled && !nowInstalled) {
          disposeWarmPySpare();
          if (activeRun?.language === "python") terminateActiveRun("pyodide_uninstalled");
        } else if (!wasInstalled && nowInstalled && state.language === "python") armWarmPySpare();
        renderPyBanner();
        renderRunnerUI();
      },
      destroy() {
        state.destroyed = true;
        clearResetConfirmArm();
        disposeWarmPySpare();
        unsubscribePackOps?.();
        terminateActiveRun("destroy");
        clientMachines?.unregister?.("codingStudio");
        for (const [target, type, fn] of listeners) target.removeEventListener(type, fn);
      },
    };
  };
}
