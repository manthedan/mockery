import argparse
import contextlib
import json
import logging
import os
import secrets
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from .paths import is_loopback_host as _is_loopback_host
from .paths import resolve_data_root


def _format_url_host(host: str) -> str:
    clean = (host or "").strip().strip("[]")
    return "127.0.0.1" if clean in ("0.0.0.0", "::", "") else (f"[{clean}]" if ":" in clean else clean)


def _open_browser_when_ready(
    *, probe_url: str, open_url: str, stop_event: threading.Event, timeout_s: float = 15.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while not stop_event.is_set() and (rem := deadline - time.monotonic()) > 0:
        with contextlib.suppress(Exception), urllib.request.urlopen(probe_url, timeout=0.5) as resp:
            if getattr(resp, "status", 0) == 200:
                if not stop_event.is_set():
                    webbrowser.open(open_url)
                return
        if stop_event.wait(min(0.15, rem)):
            return


def main() -> None:
    p = argparse.ArgumentParser(prog="mockery", description="Mockery — Local-first Apple Silicon mock interview studio")
    p.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=None, help="Port to serve (default: MOCKERY_PORT or 8765)")
    p.add_argument("--data-dir", default="", help="Directory for sessions and .env.local")
    p.add_argument("--lan-token", default=None, help="Auth token for non-loopback --host")
    p.add_argument("--no-browser", action="store_true", help="Do not open the web UI in your browser")
    p.add_argument("--no-preload-asr", action="store_true", help="Skip background speech model preloading on startup")
    p.add_argument("--dump-machines", action="store_true", help="Print state machine specs as JSON and exit")
    args = p.parse_args()
    if args.dump_machines:
        from .state_machines import export_machine_specs
        return print(json.dumps(export_machine_specs(), indent=2))
    root = resolve_data_root(Path(args.data_dir) if args.data_dir else None)
    for env_name in (".env", ".env.local"):
        load_dotenv(root / env_name, override=False)
    port = int(args.port if args.port is not None else os.getenv("MOCKERY_PORT") or os.getenv("MOCK_HELPER_PORT", "8765"))
    raw_token = args.lan_token if args.lan_token is not None else os.getenv("MOCKERY_LAN_TOKEN", "")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    for name in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    from .downloads import sanitize_error_text
    from .server import create_app
    def _redact_hub(rec: logging.LogRecord) -> bool:
        with contextlib.suppress(Exception):
            if (cleaned := sanitize_error_text(msg := rec.getMessage())) != msg:
                rec.msg, rec.args = cleaned, ()
        return True
    logging.getLogger("huggingface_hub").addFilter(_redact_hub)
    lan_token = None if _is_loopback_host(args.host) else ((raw_token or "").strip() or secrets.token_urlsafe(24))
    base, suffix = f"http://{_format_url_host(args.host)}:{port}", (f"?token={lan_token}" if lan_token else "")
    url, probe_url = (f"{base}/{suffix}" if lan_token else base), f"{base}/api/machines{suffix}"
    banner = f"Mockery listening on {args.host}:{port} (LAN token auth enabled)\n  Open: {url}" if lan_token else f"Mockery running at {url}"
    print(f"\n  {banner}\n  Data: {root}\n")
    stop_probe = threading.Event()
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, kwargs={"probe_url": probe_url, "open_url": url, "stop_event": stop_probe}, name="mockery-browser-open", daemon=True).start()
    try:
        uvicorn.run(
            create_app(project_root=root, preload_asr=not args.no_preload_asr, auth_token=lan_token),
            host=args.host.strip().strip("[]") or "127.0.0.1", port=port, log_level="info",
        )
    finally:
        stop_probe.set()


if __name__ == "__main__":
    main()
