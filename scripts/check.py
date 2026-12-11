#!/usr/bin/env python3
"""Inner Loop verifier for Mockery (`--ui` adds Chrome UAT + UI explorer)."""

import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def main() -> int:
    p = argparse.ArgumentParser(description="Run Mockery's deterministic Inner Loop verification suite.")
    p.add_argument("--ui", action="store_true", help="Also run Browser UAT and Bombadil-style UI invariant explorer.")
    p.add_argument("--explore-steps", type=int, default=35, help="Steps for UI explorer when --ui is set.")
    p.add_argument("--explore-seed", type=int, default=42, help="Deterministic RNG seed for UI explorer.")
    args = p.parse_args()
    root, py, t_start = Path(__file__).resolve().parent.parent, sys.executable, perf_counter()
    js = [["node", "--check", str(f.relative_to(root))] for f in sorted((root / "src/mockery/static").glob("*.js"))]
    stages = [
        ("Ruff static analysis", [py, "-m", "ruff", "check", "src", "tests", "scripts"]),
        ("Architecture, boundary, DOM-ID & state-chart lint", [py, "scripts/lint_arch.py"]),
        (f"Node syntax check ({len(js)} static JS files)", *js),
        ("Pytest (unit + state machines + FSM verification + property fuzzing)", [py, "-m", "pytest", "-q"]),
    ]
    if args.ui:
        stages.append(("Headless Chrome CDP Browser UAT", [py, "scripts/verify_ui.py", "uat"]))
        stages.append((f"Property-Based UI Explorer (seed={args.explore_seed}, steps={args.explore_steps})", [py, "scripts/verify_ui.py", "explore", "--steps", str(args.explore_steps), "--seed", str(args.explore_seed)]))
    for label, *cmds in stages:
        print(f"\n==> {label}")
        t0 = perf_counter()
        if any((rc := subprocess.run(cmd, cwd=root).returncode) for cmd in cmds):
            print(f"[FAIL] {label} ({perf_counter() - t0:.2f}s)", file=sys.stderr)
            return rc
        print(f"[OK]   {label} ({perf_counter() - t0:.2f}s)")
    print(f"\nAll Inner Loop checks passed in {perf_counter() - t_start:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
