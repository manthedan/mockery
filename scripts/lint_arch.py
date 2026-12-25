#!/usr/bin/env python3
"""Actionable architecture, boundary, DOM-ID, and state-chart verifier for Mockery."""

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR, STATIC_DIR, ROUTERS_DIR, CHARTS_DOC = ROOT / "src/mockery", ROOT / "src/mockery/static", ROOT / "src/mockery/routers", ROOT / "docs/state-charts.md"

FORBIDDEN_RUNTIME_IMPORTS = frozenset({"evals", "gepa", "litellm"})
FORBIDDEN_PROMPT_IMPORTS = frozenset({"fastapi", "httpx", "openai", "uvicorn", "websockets", "mockery"})
HTTP_ROUTE_METHODS = frozenset({"get", "post", "put", "patch", "delete"})

_HTML_ID_RE = re.compile(r"""\bid\s*=\s*["']([A-Za-z_][A-Za-z0-9_-]*)["']""")
_JS_ASSIGN_ID_RE = re.compile(r"""\.id\s*=\s*["']([A-Za-z_][A-Za-z0-9_-]*)["']""")
_JS_ID = r"""["']([A-Za-z_][A-Za-z0-9_-]*)["']"""
_JS_ID_HELPER_RE = re.compile(r"\bconst (\w+) = \(id\w*\b")  # setHidden(id, …), onClick(id, …)
_JS_ID_LIST_RE = re.compile(r"(\[[^\[\]]*\])\s*\.(?:map\(el\)|forEach\(\(id\))|\b(?:onAll\(|for \(const id of )(\[[^\[\]]*\])")
_JS_ID_TABLE_RE = re.compile(r"\bfor \(const \[id\b[^\]]*\] of \[")
_INNERHTML_TPL_RE = re.compile(r"""\.innerHTML\s*=\s*`([^`]*)`""")
_TPL_EXPR_RE = re.compile(r"""\$\{([^}]+)\}""")
_SAFE_HTML_HELPERS = ("escapeHtml(", "formatWithNewlines(", "highlightCode(", "dimFillersHtml(", "renderMarkdownSafe(", "render")
_SAFE_KNOWN_IDENTIFIERS = frozenset({"you", "aiTone", "title", "body", "action", "langBtns", "paletteButtons", "dragDisabled", "typeOpts", "gridId", "markerId", "markerSelId", "rowsHtml", "traceHtml"})
_STALE_TAG_RE = re.compile(r"\bMilestone\s+\d|scratch/triage-lab|#\s*noqa:\s*F401")
_JS_FSM_PROBE = """import * as sm from "./src/mockery/static/state_machines.js";
const out = {};
for (const [name, fn] of [["practice_mic", sm.createPracticeMicMachine], ["practice_op", sm.createPracticeOpMachine], ["practice_retry_timer", sm.createRetryTimerMachine], ["practice_workspace_save", sm.createWorkspaceSaveMachine]]) {
  const m = fn(), initial = m.state, seen = new Set([initial]), q = [initial], transitions = {};
  while (q.length) {
    const s = q.shift();
    m.reset(s, { event: "probe" });
    transitions[s] = m.allowedNext().slice().sort();
    for (const n of transitions[s]) if (!seen.has(n)) { seen.add(n); q.push(n); }
  }
  out[name] = { initial, states: [...seen].sort(), transitions };
}
process.stdout.write(JSON.stringify(out));"""


def _err(code: str, loc: object, msg: str, why: str, fix: str) -> str:
    return f"[{code}] {loc}: {msg}\n  Why: {why}\n  Fix: {fix}"


def _parse_py(path: Path) -> tuple[Path, ast.AST]:
    rel = path.relative_to(ROOT)
    return rel, ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))


def check_runtime_isolation() -> list[str]:
    """ARCH001 & ARCH002: Enforce runtime/eval isolation and prompt purity."""
    errors: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        rel, tree = _parse_py(py_file)
        for node in ast.walk(tree):
            roots = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else (["mockery" if node.level > 0 else node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and (node.level > 0 or node.module) else [])
            for mod in roots:
                if mod in FORBIDDEN_RUNTIME_IMPORTS:
                    errors.append(_err("ARCH001", f"{rel}:{node.lineno}", f"Forbidden runtime import '{mod}'.", "Production code under src/mockery/ must not depend on optional offline eval/GEPA packages.", f"Move eval or optimization logic into evals/ and keep src/mockery/ zero-dependency on {mod}."))
                if py_file.name == "prompts.py" and mod in FORBIDDEN_PROMPT_IMPORTS:
                    errors.append(_err("ARCH002", f"{rel}:{node.lineno}", f"Forbidden import '{mod}' in prompts.py.", "prompts.py is the shared pure-Python single source of truth imported by both runtime and offline evals.", "Keep prompts.py stdlib-only and pass runtime context as plain template arguments."))
    return errors


def check_wrapped_llm_routes() -> list[str]:
    """ARCH003: Ensure HTTP route calls to `await runtime.llm.*` sit inside try/except."""
    route_files = [SRC_DIR / "server.py", *(sorted(ROUTERS_DIR.glob("*.py")) if ROUTERS_DIR.is_dir() else [])]
    errors: list[str] = []

    def walk(node: ast.AST, in_try: bool, route_name: str, rel: Path) -> None:
        if isinstance(node, ast.Try):
            for child in node.body:
                walk(child, in_try or bool(node.handlers), route_name, rel)
            for child in (*node.handlers, *node.orelse, *node.finalbody):
                walk(child, in_try, route_name, rel)
            return
        if isinstance(node, ast.Await) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Attribute) and isinstance(fn.value.value, ast.Name) and fn.value.value.id == "runtime" and fn.value.attr == "llm" and not in_try:
                errors.append(_err("ARCH003", f"{rel}:{node.lineno}", f"Unwrapped `await runtime.llm.{fn.attr}(...)` in route `{route_name}`.", "Uncaught LLM/provider exceptions escape FastAPI as plain-text 500s and break client JSON parsing.", f"Wrap `await runtime.llm.{fn.attr}(...)` in `try ... except Exception as exc:` and raise `HTTPException(status_code=503, detail=...)`."))
                return
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk(child, in_try, route_name, rel)

    for py_file in route_files:
        rel, tree = _parse_py(py_file)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and isinstance(d.func.value, ast.Name) and d.func.value.id in ("app", "router") and d.func.attr in HTTP_ROUTE_METHODS for d in node.decorator_list):
                for stmt in node.body:
                    walk(stmt, False, node.name, rel)
    return errors


def check_router_slice_isolation() -> list[str]:
    """ARCH004: Domain routers under src/mockery/routers/ must stay isolated from siblings and server.py."""
    errors: list[str] = []
    for py_file in sorted(ROUTERS_DIR.glob("*.py")) if ROUTERS_DIR.is_dir() else []:
        if py_file.name == "__init__.py":
            continue
        rel, tree = _parse_py(py_file)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                errors.append(_err("ARCH004", f"{rel}:{node.lineno}", f"Router imports sibling router `.{node.module}`.", "Domain routers must be independent vertical slices to prevent circular coupling.", "Share domain logic via src/mockery/<domain>.py or pass helpers through runtime."))
                continue
            mods = [node.module] if isinstance(node, ast.ImportFrom) and node.module else ([a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for mod in mods:
                if mod == "server" or mod.startswith(("mockery.server", "mockery.routers")):
                    errors.append(_err("ARCH004", f"{rel}:{node.lineno}", f"Router imports `{mod}`.", "Routers must not depend back on the server composition root or sibling routers.", "Inject needed runtime callables into `build_*_router(runtime, ...)`."))
    return errors


def _js_id_refs(text: str) -> list[tuple[int, str]]:
    """Offset and name of each literal id that JS looks up: helper arguments, id lists, and the first entry in the rows of `for (const [id, …] of [`."""
    helpers = "|".join({"getElementById", "el", *_JS_ID_HELPER_RE.findall(text)})
    refs = [(m.start(1), m[1]) for m in re.finditer(rf"\b(?:{helpers})\(\s*{_JS_ID}", text)]
    for m in _JS_ID_LIST_RE.finditer(text):
        refs += [(m.start(m.lastindex) + s.start(1), s[1]) for s in re.finditer(_JS_ID, m[m.lastindex])]
    for m in _JS_ID_TABLE_RE.finditer(text):
        depth, pos = 1, m.end()
        while depth:
            depth += {"[": 1, "]": -1}.get(text[pos], 0)
            pos += 1
            if depth == 2 and text[pos - 1] == "[" and (s := re.compile(_JS_ID).match(text, pos)):
                refs.append((s.start(1), s[1]))
    return refs


def check_dom_id_integrity() -> list[str]:
    """DOM001: Verify the DOM ids that JS looks up match real IDs in index.html or JS templates."""
    known_ids = set(_HTML_ID_RE.findall((STATIC_DIR / "index.html").read_text(encoding="utf-8")))
    js_texts = {f: re.sub(r"(?m)^[ \t]*(?://|\*).*$", "", f.read_text(encoding="utf-8")) for f in sorted(STATIC_DIR.glob("*.js"))}
    for text in js_texts.values():
        known_ids.update(_HTML_ID_RE.findall(text), _JS_ASSIGN_ID_RE.findall(text))
    errors: list[str] = []
    for js_file, text in js_texts.items():
        for offset, dom_id in _js_id_refs(text):
            if dom_id not in known_ids:
                errors.append(_err("DOM001", f"{js_file.relative_to(ROOT)}:{text.count(chr(10), 0, offset) + 1}", f"Unknown DOM id '{dom_id}'.", "Referencing a missing or renamed DOM id silently returns null and breaks UI flows.", f'Add id="{dom_id}" in src/mockery/static/index.html (or its template) or remove the stale reference.'))
    return errors


def check_innerhtml_xss_safety() -> list[str]:
    r"""DOM002: Flag raw unescaped dynamic interpolations inside `.innerHTML = `...`` templates."""
    def literal_ternary(s: str) -> bool:
        s = s.strip()
        if re.fullmatch(r"""(?:"[^"]*"|'[^']*')""", s):
            return True
        if "?" not in s or ":" not in s:
            return False
        left, right = s.split("?", 1)[1].split(":", 1)
        return literal_ternary(left) and literal_ternary(right)

    errors: list[str] = []
    for js_file in sorted(STATIC_DIR.glob("*.js")):
        rel, text = js_file.relative_to(ROOT), js_file.read_text(encoding="utf-8")
        for match in _INNERHTML_TPL_RE.finditer(text):
            lineno = text[: match.start()].count("\n") + 1
            for expr_match in _TPL_EXPR_RE.finditer(match.group(1)):
                e = expr_match.group(1).strip()
                if not (e.startswith(_SAFE_HTML_HELPERS) or e in _SAFE_KNOWN_IDENTIFIERS or e.endswith(("Html", "HTML")) or re.fullmatch(r"[\s0-9A-Z_+\-*/()]+", e) or literal_ternary(e)):
                    errors.append(_err("DOM002", f"{rel}:{lineno}", f"Potentially unescaped interpolation `${{{e}}}` inside `.innerHTML = ...`.", "Interpolating dynamic text directly into `.innerHTML` creates an XSS vector.", "Wrap dynamic strings with `escapeHtml(...)` or assign via `.textContent` instead."))
    return errors


def check_comment_hygiene() -> list[str]:
    """HYG001: Block stale build-plan/prototype tags and `# noqa: F401` runtime probes in src/mockery/."""
    errors: list[str] = []
    for path in sorted(SRC_DIR.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".js", ".css", ".html"}:
            rel = path.relative_to(ROOT)
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if m := _STALE_TAG_RE.search(line):
                    errors.append(_err("HYG001", f"{rel}:{lineno}", f"Disallowed stale tag or probe `{m.group(0)}`.", "Build-plan milestones, deleted scratch references, and `# noqa: F401` import probes rot quickly.", "Use plain domain names in comments and `importlib.util.find_spec(...)` for package probes."))
    return errors


def render_state_charts_markdown() -> str:
    """Generate canonical Mermaid state charts directly from Python + JS state machines."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from mockery.state_machines import export_machine_specs

    def block(name: str, initial: str | None, transitions, mermaid: str | None = None) -> list[str]:
        body = [mermaid.rstrip()] if mermaid else ["stateDiagram-v2", *([f"  [*] --> {initial}"] if initial else []), *(f"  {s} --> {d}" for s, ds in transitions for d in ds)]
        return [f"### `{name}`", "", "```mermaid", *body, "```", ""]

    specs = export_machine_specs()["machines"]
    js_specs = json.loads(subprocess.run(["node", "--input-type=module", "-e", _JS_FSM_PROBE], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    lines = [
        "# Mockery State Charts (Auto-Generated)", "",
        "Generated directly from `src/mockery/state_machines.py` and `src/mockery/static/state_machines.js`.",
        "Do not edit manually — regenerate with `uv run python scripts/lint_arch.py --write-charts`.", "",
        "## Backend State Machines (`src/mockery/state_machines.py`)", "",
    ]
    for name, spec in specs.items():
        if spec.get("transitions") or spec.get("mermaid"):
            lines.extend(block(name, (spec.get("states") or [None])[0], (spec.get("transitions") or {}).items(), spec.get("mermaid")))
    lines.extend(["## Frontend Client State Machines (`src/mockery/static/state_machines.js`)", ""])
    for name, spec in js_specs.items():
        lines.extend(block(name, spec["initial"], sorted(spec["transitions"].items())))
    return "\n".join(lines).rstrip() + "\n"


def check_state_charts_freshness(write: bool = False) -> list[str]:
    """FSM001: Keep docs/state-charts.md strictly in sync with code."""
    expected = render_state_charts_markdown()
    if write:
        CHARTS_DOC.parent.mkdir(parents=True, exist_ok=True)
        CHARTS_DOC.write_text(expected, encoding="utf-8")
        return []
    rel = CHARTS_DOC.relative_to(ROOT)
    if not CHARTS_DOC.exists():
        return [_err("FSM001", rel, f"Missing {rel}.", "Visual state charts are a checked-in verification artifact derived from the FSM code.", "Run `uv run python scripts/lint_arch.py --write-charts`.")]
    if CHARTS_DOC.read_text(encoding="utf-8") != expected:
        return [_err("FSM001", rel, f"{rel} is out of sync with state_machines.py / state_machines.js.", "State charts must never drift from the live transition tables.", "Run `uv run python scripts/lint_arch.py --write-charts` and commit the updated diagram.")]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Mockery architecture & boundary linter")
    parser.add_argument("--write-charts", action="store_true", help="Regenerate docs/state-charts.md from live Python and JS state machines.")
    args = parser.parse_args()
    errors = [err for fn in (check_runtime_isolation, check_wrapped_llm_routes, check_router_slice_isolation, check_dom_id_integrity, check_innerhtml_xss_safety, check_comment_hygiene) for err in fn()]
    errors.extend(check_state_charts_freshness(write=args.write_charts))
    if errors:
        print(f"Architecture lint failed with {len(errors)} issue(s):\n\n" + "\n\n".join(errors) + "\n", file=sys.stderr)
        return 1
    print("Architecture lint passed: boundaries, routers, LLM guards, DOM IDs/XSS, and state charts are clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
