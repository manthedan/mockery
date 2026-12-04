/* Mockery release site: theme switch, tabs, copy-to-clipboard. No dependencies. */
(() => {
  "use strict";
  const root = document.documentElement, THEME_KEY = "mockery-site-theme";
  const LIGHT_MEDIA = "(prefers-color-scheme: light)", lightQuery = matchMedia(LIGHT_MEDIA);
  const $all = (sel, el = document) => [...el.querySelectorAll(sel)];
  const systemTheme = () => (lightQuery.matches ? "light" : "dark");
  const explicitTheme = () => (["light", "dark"].includes(root.getAttribute("data-theme")) ? root.getAttribute("data-theme") : null);
  const activeTheme = () => explicitTheme() || systemTheme();
  const shotUrl = (p, t) => p.querySelector(t === "light" ? "source[data-theme-source]" : "img").getAttribute(t === "light" ? "srcset" : "src");

  const preloadShown = (theme) => Promise.all(
    [...new Set($all("picture").filter((p) => p.getClientRects().length).map((p) => shotUrl(p, theme)))]
      .map((src) => new Promise((r) => Object.assign(new Image(), { onload: r, onerror: r, src }))),
  );

  function syncThemeUi() {
    const theme = activeTheme(), explicit = explicitTheme();
    const media = explicit ? (explicit === "light" ? "all" : "not all") : LIGHT_MEDIA;
    $all("source[data-theme-source]").forEach((s) => { if (s.media !== media) s.media = media; });
    $all("[data-theme-choice]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.themeChoice === theme)));
    $all("a[data-shot-link]").forEach((a) => { const p = a.querySelector("picture"); if (p) a.setAttribute("href", shotUrl(p, theme)); });
  }

  let themeReq = 0;
  async function chooseTheme(theme) {
    if (theme === activeTheme()) return;
    const req = ++themeReq;
    await Promise.race([preloadShown(theme), new Promise((r) => setTimeout(r, 1200))]);
    if (req !== themeReq) return;
    const follow = theme === systemTheme();
    follow ? root.removeAttribute("data-theme") : root.setAttribute("data-theme", theme);
    try { follow ? localStorage.removeItem(THEME_KEY) : localStorage.setItem(THEME_KEY, theme); } catch (_) {}
    syncThemeUi();
  }

  $all("[data-theme-choice]").forEach((b) => b.addEventListener("click", () => chooseTheme(b.dataset.themeChoice)));
  lightQuery.addEventListener("change", syncThemeUi);
  syncThemeUi();
  const warm = () => preloadShown(activeTheme() === "light" ? "dark" : "light");
  addEventListener("load", () => ("requestIdleCallback" in window ? requestIdleCallback(warm) : setTimeout(warm, 600)));

  $all('[role="tablist"]').forEach((tablist) => {
    const tabs = $all(':scope > [role="tab"]', tablist);
    const panelOf = (t) => document.getElementById(t.getAttribute("aria-controls"));
    const note = tablist.parentElement.querySelector("[data-stage-note]");
    const select = (tab, focus = false) => {
      tabs.forEach((t) => {
        const on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        panelOf(t).classList.toggle("is-active", on);
      });
      if (note) note.textContent = panelOf(tab).dataset.note || "";
      if (focus) { tab.focus(); tab.scrollIntoView({ block: "nearest", inline: "nearest" }); }
    };
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => select(tab));
      tab.addEventListener("keydown", (ev) => {
        const n = tabs.length, idx = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 }[ev.key];
        if (idx !== undefined) { ev.preventDefault(); select(tabs[idx], true); }
      });
    });
  });

  const live = document.querySelector("[data-live]");
  async function copyText(text) {
    try { if (navigator.clipboard && isSecureContext) { await navigator.clipboard.writeText(text); return true; } } catch (_) {}
    const a = Object.assign(document.createElement("textarea"), { value: text, readOnly: true });
    a.style.cssText = "position:fixed;top:0;left:0;opacity:0;";
    document.body.append(a); a.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) {}
    a.remove(); return ok;
  }

  $all("button[data-copy]").forEach((btn) => {
    const idle = btn.textContent;
    let timer = 0;
    btn.addEventListener("click", async () => {
      const span = document.querySelector(`${btn.dataset.copy} [data-copy-text]`), ok = await copyText(span.textContent.trim());
      btn.textContent = ok ? "Copied" : "Press ⌘C"; btn.dataset.copyState = ok ? "copied" : "failed";
      if (!ok) { const r = document.createRange(); r.selectNodeContents(span); getSelection().removeAllRanges(); getSelection().addRange(r); }
      if (live) live.textContent = ok ? "Command copied to clipboard." : "Command selected. Press Command-C to copy.";
      clearTimeout(timer);
      timer = setTimeout(() => { btn.textContent = idle; delete btn.dataset.copyState; if (live) live.textContent = ""; }, 1800);
    });
  });
})();
