from __future__ import annotations

import asyncio
import email.utils
import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from mockery.downloads import DownloadCancelledError, _hf_auth_headers_for_url, _parse_retry_after, download_verified_file, format_download_error, make_hf_progress_tqdm_class
from mockery.pyodide_pack import PyodidePackManager
from mockery.server import create_app


class _Stream(httpx.SyncByteStream):
    def __init__(self, source: bytes | Any, err_msg: str = "drop") -> None:
        self._source, self._err_msg = source, err_msg

    def __iter__(self):
        if isinstance(self._source, bytes):
            yield self._source
            raise httpx.ReadError(self._err_msg)
        yield from self._source()


def _download(handler: Any, dest: Path, sha: str, max_attempts: int = 3, backoff_base_s: float = 0.0, sleep_fn: Any = None, **kw: Any) -> tuple[Path, int]:
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return download_verified_file(f"https://example.test/{dest.name}", dest, sha, client=client, max_attempts=max_attempts, backoff_base_s=backoff_base_s, sleep_fn=sleep_fn or (lambda _s: None), **kw)


def _download_ok(handler: Any, dest: Path, payload: bytes, **kw: Any) -> None:
    path, size = _download(handler, dest, hashlib.sha256(payload).hexdigest(), **kw)
    assert path == dest and size == len(payload) and dest.read_bytes() == payload


def _pack(addons: dict[str, Any], pack_id: str = "phonon_tts") -> dict[str, Any]:
    return next(p for p in addons["packs"] if p["id"] == pack_id)


def _ws_recv(ws: Any, timeout_s: float = 3.0) -> dict[str, Any]:
    box, err = {}, []
    def _reader() -> None:
        try:
            box["msg"] = ws.receive_json()
        except BaseException as exc:
            err.append(exc)
    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive():
        raise TimeoutError(f"Timed out waiting {timeout_s}s for WebSocket JSON message")
    if err:
        raise err[0]
    return box["msg"]


def _ws_wait_addon_event(ws: Any, event: str) -> dict[str, Any]:
    for _ in range(12):
        msg = _ws_recv(ws)
        if msg.get("type") == "addons_status" and msg.get("event") == event:
            return msg
    raise AssertionError(f"Did not receive addons_status event={event!r}")


def test_download_retries_on_502_and_reports_progress(tmp_path: Path) -> None:
    payload, attempts, retries, progress = b"phonon-model-bytes-" * 1024, {"n": 0}, [], []
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("accept-encoding") == "identity"
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return httpx.Response(502, text="Bad Gateway", request=req)
        return httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))}, request=req)
    _download_ok(
        handler, tmp_path / "default-voice.safetensors", payload, max_attempts=4,
        progress_cb=lambda done, total: progress.append((done, total)),
        retry_cb=lambda att, mx, note: retries.append((att, mx, note)),
    )
    assert attempts["n"] == 3 and len(retries) == 2 and "502" in retries[0][2]
    assert progress[-1] == (len(payload), len(payload)) and list(tmp_path.glob("*.part")) == []


def test_download_resumes_partial_file_with_http_range(tmp_path: Path) -> None:
    payload = b"0123456789abcdef" * 4096
    split_at, seen_ranges = len(payload) // 2, []
    def handler(req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("Range")
        seen_ranges.append(rng)
        if rng is None:
            return httpx.Response(200, headers={"Content-Length": str(len(payload))}, stream=_Stream(payload[:split_at], "simulated mid-stream disconnect"), request=req)
        assert rng == f"bytes={split_at}-"
        return httpx.Response(206, content=payload[split_at:], headers={"Content-Range": f"bytes {split_at}-{len(payload) - 1}/{len(payload)}", "Content-Length": str(len(payload) - split_at)}, request=req)
    _download_ok(handler, tmp_path / "model.q8.gguf", payload)
    assert seen_ranges == [None, f"bytes={split_at}-"]


def test_download_rejects_malformed_206_range_and_restarts_cleanly(tmp_path: Path) -> None:
    payload = b"abcdefgh" * 2048
    split_at, calls = len(payload) // 2, {"n": 0}
    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, headers={"Content-Length": str(len(payload))}, stream=_Stream(payload[:split_at]), request=req)
        if calls["n"] == 2:
            return httpx.Response(206, content=payload[10:], headers={"Content-Range": f"bytes 10-{len(payload) - 1}/{len(payload)}", "Content-Length": str(len(payload) - 10)}, request=req)
        assert req.headers.get("Range") is None
        return httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))}, request=req)
    _download_ok(handler, tmp_path / "weights.bin", payload, max_attempts=4)
    assert calls["n"] == 3


def test_download_416_commits_complete_verified_partial(tmp_path: Path) -> None:
    payload, calls = b"complete-partial-payload" * 512, {"n": 0}
    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, headers={"Content-Length": str(len(payload))}, stream=_Stream(payload, "eof drop"), request=req)
        assert req.headers.get("Range") == f"bytes={len(payload)}-"
        return httpx.Response(416, headers={"Content-Range": f"bytes */{len(payload)}"}, request=req)
    _download_ok(handler, tmp_path / "full.bin", payload)
    assert calls["n"] == 2


def test_download_limits_error_formatting_and_retry_after(tmp_path: Path) -> None:
    payload, dest = b"z" * 4096, tmp_path / "cached.bin"
    dest.write_bytes(payload)
    with pytest.raises(RuntimeError, match="safety size limit"):
        download_verified_file("https://example.test/cached.bin", dest, hashlib.sha256(payload).hexdigest(), max_bytes=1024)
    signed_url = "https://us.aws.cdn.hf.co/xet-bridge-us/6ad606ed/d4c21581?xip=mdpI28aP9io&Expires=1795414522&Policy=eyJTdGF0ZW1lbnQi&Signature=MEQCIG757"
    req = httpx.Request("GET", signed_url)
    exc = httpx.HTTPStatusError(f"Server error '502 Bad Gateway' for url '{signed_url}' For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/502", request=req, response=httpx.Response(502, request=req))
    cleaned = format_download_error(exc, label="default-voice.safetensors")
    assert all(tok in cleaned for tok in ("502", "us.aws.cdn.hf.co", "default-voice.safetensors"))
    assert all(tok not in cleaned for tok in ("Signature=", "Policy=", "developer.mozilla.org"))
    now = 1_700_000_000.0
    assert _parse_retry_after("12", now_epoch=now) == pytest.approx(12.0, abs=0.1)
    assert _parse_retry_after(email.utils.formatdate(now + 7, usegmt=True), now_epoch=now) == pytest.approx(7.0, abs=1.0)
    assert _parse_retry_after("Infinity", now_epoch=now) is None and _parse_retry_after("NaN", now_epoch=now) is None
    with pytest.raises(RuntimeError, match="wait 120s"):
        _download(lambda r: httpx.Response(429, headers={"Retry-After": "120"}, request=r), tmp_path / "rate_limited.bin", "0" * 64, max_attempts=4, sleep_fn=time.sleep)
    assert list(tmp_path.glob("*.part")) == []


@pytest.mark.parametrize(("url", "disable_implicit", "expected"), [
    ("https://huggingface.co/gradium/phonon-31m-en/resolve/main/config.json", False, {"Authorization": "Bearer hf_test_secret_token"}),
    ("http://huggingface.co/gradium/phonon-31m-en/resolve/main/config.json", False, {}),
    ("https://huggingface.co:8443/gradium/phonon-31m-en/resolve/main/config.json", False, {}),
    ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/v1/a.bin", False, {}),
    ("https://cdn.jsdelivr.net/pyodide/v0.27.5/full/pyodide.js", False, {}),
    ("https://huggingface.co/gradium/phonon-31m-en/resolve/main/config.json", True, {}),
])
def test_hf_auth_headers_strict_https_origin_and_implicit_opt_out(monkeypatch: pytest.MonkeyPatch, url: str, disable_implicit: bool, expected: dict[str, str]) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1") if disable_implicit else monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    assert _hf_auth_headers_for_url(url) == expected


def test_download_cancellation_during_stream_and_backoff_cleans_up_staging(tmp_path: Path) -> None:
    cancel_ev, dest = threading.Event(), tmp_path / "big.bin"
    def _slow_chunks():
        for i in range(1, 11):
            if i >= 2:
                cancel_ev.set()
            yield b"x" * 65536
    with pytest.raises(DownloadCancelledError):
        _download(lambda r: httpx.Response(200, headers={"Content-Length": str(65536 * 10)}, stream=_Stream(_slow_chunks), request=r), dest, "0" * 64, cancel_event=cancel_ev)
    assert not dest.exists() and list(tmp_path.glob("*.part")) == []
    cancel_backoff, dest2 = threading.Event(), tmp_path / "backoff.bin"
    with pytest.raises(DownloadCancelledError):
        _download(lambda r: httpx.Response(200, stream=_Stream(b"partial-data" * 100), request=r), dest2, "0" * 64, backoff_base_s=5.0, retry_cb=lambda *_a: cancel_backoff.set(), cancel_event=cancel_backoff, sleep_fn=time.sleep)
    assert not dest2.exists() and list(tmp_path.glob("*.part")) == []


def test_pyodide_install_retries_transient_502(tmp_path: Path) -> None:
    fake_assets = {"pyodide.js": b"console.log('pyodide');", "pyodide.asm.js": b"var asm = 1;"}
    calls, updates = {"pyodide.js": 0, "pyodide.asm.js": 0}, []
    def handler(req: httpx.Request) -> httpx.Response:
        name = req.url.path.rsplit("/", 1)[-1]
        calls[name] = calls.get(name, 0) + 1
        if name == "pyodide.js" and calls[name] == 1:
            return httpx.Response(502, request=req)
        return httpx.Response(200, content=fake_assets[name], headers={"Content-Length": str(len(fake_assets[name]))}, request=req)
    mgr = PyodidePackManager(tmp_path / "pyodide", base_url="https://example.test/pyodide", expected_hashes={k: hashlib.sha256(v).hexdigest() for k, v in fake_assets.items()})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        mgr.install(client=client, on_progress=updates.append, max_attempts=3, backoff_base_s=0.0)
    assert mgr.is_installed() is True and calls["pyodide.js"] == 2 and any(u.get("phase") == "retrying" for u in updates)


def test_hf_progress_tqdm_supports_full_hf_api_avoids_double_count_and_cancels() -> None:
    events, cancel_ev = [], threading.Event()
    Tqdm = make_hf_progress_tqdm_class(events.append, approx_total_bytes=100_000, cancel_event=cancel_ev, throttle_s=0.0)
    with (
        Tqdm(total=100_000, unit="B", desc="Downloading bytes", name="huggingface_hub.snapshot_download.transfer") as tbar,
        Tqdm(total=100_000, unit="B", desc="Reconstructing (incomplete total...)", name="huggingface_hub.snapshot_download") as rbar,
    ):
        tbar.set_description_str("Fetching 2 files: 100%")
        tbar.set_postfix_str("xet")
        _ = tbar.format_dict
        tbar.update(40_000)
        rbar.update(40_000)
        assert events[-1]["bytes_done"] == 40_000 and events[-1]["percent"] == pytest.approx(40.0, abs=0.5)
        tbar.reset(total=100_000)
        tbar.update(10_000)
        assert events[-1]["bytes_done"] == 10_000
        cancel_ev.set()
        with pytest.raises(DownloadCancelledError):
            tbar.update(10_000)


def test_background_install_cancel_and_ws_terminal_error_events(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    gate, fail_mode, installed = threading.Event(), {"on": False}, {"on": False}
    def _fake_install(*, on_progress=None, cancel_event=None) -> bool:
        if on_progress is not None:
            on_progress({"phase": "downloading", "bytes_done": 30_000_000, "bytes_total": 62_000_000, "percent": 48.4})
        deadline = time.monotonic() + 3.0
        while not gate.is_set() and time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")
            time.sleep(0.01)
        if fail_mode["on"]:
            raise RuntimeError("Download failed (HTTP 502 Bad Gateway from us.aws.cdn.hf.co) — please retry.")
        installed["on"] = True
        return True
    app.state.runtime.addons.register_pack_handler(
        "phonon_tts", is_installed=lambda: installed["on"],
        install=lambda on_progress=None, cancel_event=None: asyncio.to_thread(_fake_install, on_progress=on_progress, cancel_event=cancel_event),
        uninstall=lambda: (installed.__setitem__("on", False) or True), available=True,
    )
    try:
        with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
            init = _ws_recv(ws)
            assert init["type"] == "session_state" and isinstance(init["addons"]["revision"], int) and isinstance(init["addons"]["server_epoch"], str)
            _ws_recv(ws)  # asr_status
            r_start = client.post("/api/addons/phonon_tts/install?background=true")
            body = r_start.json()
            assert r_start.status_code == 202 and body["background"] is True and "profile" not in body and _pack(body["addons"])["state"] == "installing"
            assert client.post("/api/addons/phonon_tts/cancel").status_code == 200
            c_msg = _ws_wait_addon_event(ws, "cancelled")
            assert c_msg["addons"]["revision"] > body["addons"]["revision"] and _pack(c_msg["addons"])["state"] == "not_installed" and "error" not in _pack(c_msg["addons"])
            fail_mode["on"] = True
            gate.set()
            assert client.post("/api/addons/phonon_tts/install?background=true").status_code == 202
            e_msg = _ws_wait_addon_event(ws, "error")
            assert _pack(e_msg["addons"])["state"] == "error" and "502" in _pack(e_msg["addons"])["error"]
            fail_mode["on"] = False
            assert client.post("/api/addons/phonon_tts/install?background=true").status_code == 202
            ok_msg = _ws_wait_addon_event(ws, "installed")
            assert ok_msg["addons"]["revision"] > e_msg["addons"]["revision"] and _pack(ok_msg["addons"])["state"] == "installed" and _pack(ok_msg["addons"])["installed"] is True
    finally:
        gate.set()


def test_addon_early_cancel_and_incomplete_uninstall_error(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt, invoked = app.state.runtime, {"n": 0}
    rt.addons.register_pack_handler("phonon_tts", is_installed=lambda: False, install=lambda **_: (invoked.__setitem__("n", invoked["n"] + 1) or True), uninstall=lambda: True, available=True)
    async def _early_cancel() -> None:
        rt.addons.start_install_pack("phonon_tts")
        rt.addons.cancel_install("phonon_tts")
        if task := rt.addons._install_tasks.get("phonon_tts"):
            await task
        pk = rt.addons.get_pack_spec("phonon_tts")
        assert pk is not None and pk["state"] == "not_installed" and invoked["n"] == 0
    asyncio.run(_early_cancel())

    rt.addons.register_pack_handler("phonon_tts", is_installed=lambda: True, install=lambda: True, uninstall=lambda: False, available=True)
    with pytest.raises(RuntimeError, match="Could not completely remove"):
        asyncio.run(rt.addons.uninstall_pack("phonon_tts"))
    pk = rt.addons.get_pack_spec("phonon_tts")
    assert pk is not None and pk["state"] == "error"


def test_rampart_install_hook_preserves_concurrent_user_privacy_prefs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(project_root=tmp_path, preload_asr=False)
    rt = app.state.runtime
    rt.profiles.set_resume(filename="resume.txt", raw_text="Jordan Rivera\njordan@example.com\nSenior Engineer at Acme Corp\n")
    def _fake_download(*, on_progress=None, cancel_event=None) -> dict[str, Any]:
        cur = rt.profiles.state.resume
        assert cur is not None
        rt.profiles.update_redaction_prefs(cur.prefs.model_copy(update={"custom_terms": ["Acme Corp"]}))
        return {"installed": True}
    monkeypatch.setattr(rt.redactor, "ensure_downloaded", _fake_download)
    asyncio.run(rt.addons.install_pack("rampart_pii"))
    final = rt.profiles.state.resume
    assert final is not None and "Acme Corp" in final.prefs.custom_terms and "Acme Corp" not in final.redacted_text
