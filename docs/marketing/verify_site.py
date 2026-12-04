"""Headless Chrome check for the release site in site/ (Desktop + Mobile, Dark + Light)."""

from __future__ import annotations

import argparse
import asyncio
import http.server
import shutil
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import verify_ui as V  # noqa: E402

VIEWPORTS = {"desktop": (1440, 900, False), "mobile": (390, 844, True)}
INSTALL_CMD = "curl -fsSL https://raw.githubusercontent.com/manthedan/mockery/main/install.sh | sh"
AUDIT_JS = """(async (theme, load, walk) => {
  const q = (s, r = document) => [...r.querySelectorAll(s)], tap = async (e) => { e.click(); await new Promise((r) => setTimeout(r, 60)); };
  const outer = q('.tabs [role="tab"]');
  if (walk) {
    for (const t of outer) { await tap(t); const s = q('.seg [role="tab"]', document.getElementById(t.getAttribute('aria-controls'))); for (const v of [...s, ...(s[0] ? [s[0]] : [])]) await tap(v); }
    for (const t of [outer[0], ...q('.hero [role="tab"]'), document.querySelector('.hero [role="tab"]')]) await tap(t);
  }
  const imgs = q('img'), doc = document.documentElement;
  if (load) { imgs.forEach((i) => { i.loading = 'eager'; }); await Promise.all(imgs.map((i) => i.decode().catch(() => null))); }
  return { tabs: outer.length, images: imgs.length, stored: localStorage.getItem('mockery-site-theme'),
    broken: imgs.filter((i) => !(i.complete && i.naturalWidth > 0)).map((i) => i.currentSrc || i.src),
    wrongTheme: q('picture img').map((i) => i.currentSrc).filter((s) => !s.endsWith('_' + theme + '.webp')),
    overflowing: q('body *').filter((e) => !e.closest('.tabs-scroll') && e.getClientRects().length && e.getBoundingClientRect().right > innerWidth + 1).map((e) => e.tagName + '.' + e.className).slice(0, 6),
    scrollWidth: doc.scrollWidth, innerWidth, overflowX: doc.scrollWidth > innerWidth, bg: getComputedStyle(document.body).backgroundColor,
    pressed: document.querySelector('[data-theme-choice][aria-pressed="true"]')?.dataset.themeChoice };
})"""


def serve_site() -> tuple[http.server.ThreadingHTTPServer, int]:
    quiet = type("QuietHandler", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *_: None})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **kw: quiet(*a, directory=str(REPO / "site"), **kw))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


async def run(out_dir: Path | None) -> int:
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    server, port = serve_site()
    origin, failures = f"http://127.0.0.1:{port}", []
    chrome_proc, chrome_profile, ws_url = await V.launch_chrome()

    def check(name: str, ok: bool, detail: object = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
        if not ok:
            failures.append(name)

    try:
        async with V.CDPClient(ws_url, out_dir) as cdp:
            await cdp.send("Browser.grantPermissions", {"origin": origin, "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]})
            for (vp, (w, h, mob)), theme in [(v, t) for v in VIEWPORTS.items() for t in ("dark", "light")]:
                print(f"\n{vp} {w}x{h} · {theme}")
                await cdp.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 2, "mobile": mob})
                await cdp.send("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": theme}]})
                await cdp.navigate(f"{origin}/index.html")
                await cdp.eval("localStorage.clear()")
                await cdp.navigate(f"{origin}/index.html")
                await asyncio.sleep(0.5)
                audit = await cdp.eval(f"{AUDIT_JS}({theme!r}, true, true)")
                check("follows prefers-color-scheme", audit["pressed"] == theme and not audit["wrongTheme"], audit["bg"])
                check("zero broken images", not audit["broken"], f"{audit['images']} images, {audit['tabs']} showcase tabs")
                check("zero horizontal overflow", not audit["overflowX"] and not audit["overflowing"], f"scrollWidth {audit['scrollWidth']} / viewport {audit['innerWidth']} {audit['overflowing']}")
                if out_dir:
                    await cdp.screenshot(f"site_{vp}_{theme}_fold.png")
                    await cdp.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": int((await cdp.send("Page.getLayoutMetrics"))["cssContentSize"]["height"]), "deviceScaleFactor": 1, "mobile": mob})
                    await asyncio.sleep(0.4)
                    await cdp.screenshot(f"site_{vp}_{theme}_full.png")
                    await cdp.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 2, "mobile": mob})
                for target, load, exp_st in (("light" if theme == "dark" else "dark", "true", "light" if theme == "dark" else "dark"), (theme, "false", None)):
                    await cdp.eval(f"document.querySelector('[data-theme-choice=\"{target}\"]').click()")
                    await asyncio.sleep(1.0)
                    res = await cdp.eval(f"{AUDIT_JS}({target!r}, {load}, false)")
                    ok = res["pressed"] == target and not res["wrongTheme"] and res["stored"] == exp_st
                    check(f"theme switch → {target}" + ("" if exp_st else " (back to system)"), ok and (not exp_st or (not res["broken"] and res["bg"] != audit["bg"])), f"{audit['bg']} → {res['bg']}" if exp_st else "")
                await cdp.send("Page.bringToFront")
                for sel in ('[data-copy="#heroCmd"]', '[data-copy="#installCmd"]'):
                    lbl, clip = await cdp.eval(f"(async()=>{{await navigator.clipboard.writeText('');const b=document.querySelector('{sel}');b.click();await new Promise(r=>setTimeout(r,300));return [b.textContent,await navigator.clipboard.readText()];}})()")
                    check(f"copy {sel}", clip == INSTALL_CMD and lbl == "Copied", repr(lbl))
                await cdp.eval("document.getElementById('tabBehavioral').focus()")
                await cdp.press_key("ArrowRight", "ArrowRight")
                await asyncio.sleep(0.15)
                active = await cdp.eval("document.querySelector('.tabs [aria-selected=\"true\"]').id + '|' + [...document.querySelectorAll('.panel.is-active')].map(p => p.id).join(',')")
                check("arrow keys change showcase tab", active == "tabWhiteboard|panelWhiteboard", active)
                for name, errs in (("console errors", cdp.console_errors), ("page exceptions", cdp.exceptions), ("HTTP errors", cdp.http_errors)):
                    check(f"zero {name}", not errs, errs)
    finally:
        chrome_proc.terminate()
        server.shutdown()
        shutil.rmtree(chrome_profile, ignore_errors=True)
    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


def main() -> int:
    p = argparse.ArgumentParser(description="Verify the Mockery release site in headless Chrome.")
    p.add_argument("--out-dir", type=Path, default=None, help="Optional directory for above-the-fold and full-page screenshots.")
    return asyncio.run(run(p.parse_args().out_dir))


if __name__ == "__main__":
    raise SystemExit(main())
