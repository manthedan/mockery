"""Shared verified asset downloader with retries, HTTP Range resume, progress tracking, and cancellation."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import logging
import math
import os
import random
import re
import shutil
import stat
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

logger = logging.getLogger("mockery.downloads")
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_MAX_ATTEMPTS, DEFAULT_BACKOFF_BASE_S, MAX_RETRY_AFTER_S = 4, 1.0, 30.0
_TRUSTED_HF_ORIGINS = frozenset(
    {("https", "huggingface.co", 443), ("https", "www.huggingface.co", 443), ("https", "hf.co", 443)}
)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_CONTENT_RANGE_RE = re.compile(r"(?i)^bytes\s+(\d+)-(\d+)/(\d+|\*)$")
_CONTENT_RANGE_UNSAT_RE = re.compile(r"(?i)^bytes\s+\*/(\d+)$")


class DownloadCancelledError(Exception):
    """Raised when an in-flight download is cancelled by the user."""

class _RetryAttempt(Exception):
    pass

def raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("Download cancelled.")

def filter_supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    with contextlib.suppress(TypeError, ValueError):
        ps = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ps.values()):
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in ps}
    return {}

def hf_hub_dir() -> Path:
    hub = os.getenv("HUGGINGFACE_HUB_CACHE")
    return Path(hub) if hub else Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"

def hf_repo_delete(repo_id: str) -> bool:
    hub_dir = hf_hub_dir()
    try:
        from huggingface_hub import scan_cache_dir
        cache = scan_cache_dir(cache_dir=hub_dir)
        if revs := [r.commit_hash for repo in cache.repos if repo.repo_id == repo_id for r in repo.revisions]:
            cache.delete_revisions(*revs).execute()
            return True
    except Exception as exc:
        logger.warning("Failed to delete HF repo %s via scan_cache_dir: %s", repo_id, exc)
    if (repo_dir := hub_dir / f"models--{repo_id.replace('/', '--')}").exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        return True
    return False


@dataclass
class DownloadProgress:
    phase: str = "downloading"
    bytes_done: int = 0
    bytes_total: int | None = None
    percent: float | None = None
    speed_bps: float | None = None
    eta_seconds: float | None = None
    file_index: int = 1
    file_count: int = 1
    current_file: str = ""
    attempt: int = 1
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    retry_note: str | None = None
    cancellable: bool = True

    def to_dict(self) -> dict[str, Any]:
        eta = self.eta_seconds
        return {
            **asdict(self), "bytes_done": int(max(0, self.bytes_done)), "cancellable": bool(self.cancellable),
            "bytes_total": int(self.bytes_total) if self.bytes_total and self.bytes_total > 0 else None,
            "percent": round(max(0.0, min(100.0, float(self.percent))), 1) if self.percent is not None else None,
            "speed_bps": int(round(self.speed_bps)) if self.speed_bps and self.speed_bps > 0 else None,
            "eta_seconds": int(round(eta)) if eta is not None and eta >= 0 else None,
        }


def sanitize_error_text(text: str) -> str:
    cleaned = re.sub(r"(?i)\s*For more information check:\s*https?://\S+\s*", " ", str(text or ""))
    return re.sub(r"\s+", " ", re.sub(r"(https?://[^\s'\"<>?#]+)\?[^\s'\"<>]+", r"\1", cleaned)).strip()

def format_download_error(exc: BaseException, *, label: str = "") -> str:
    target = f" for {label}" if label else ""
    if isinstance(exc, DownloadCancelledError):
        return "Download cancelled."
    if isinstance(exc, httpx.HTTPStatusError):
        st = f"HTTP {exc.response.status_code} {(exc.response.reason_phrase or '').strip()}".strip()
        return f"Download failed{target} ({st} from {urlparse(str(exc.request.url)).hostname or 'remote server'}) — please retry."
    if isinstance(exc, httpx.TimeoutException):
        return f"Download timed out{target} — check your connection and retry."
    if isinstance(exc, httpx.TransportError):
        return f"Network error while downloading{f' {label}' if label else ''} — check your connection and retry."
    return sanitize_error_text(str(exc)) or f"Download failed{target} — please retry."

def _origin(url: str) -> tuple[str, str, int] | None:
    with contextlib.suppress(Exception):
        p = urlparse(url)
        s, h = (p.scheme or "").lower(), (p.hostname or "").lower()
        if s and h and (port := p.port or (443 if s == "https" else 80 if s == "http" else 0)) > 0:
            return s, h, port
    return None

def _hf_auth_headers_for_url(url: str) -> dict[str, str]:
    origin = _origin(url)
    if not origin or origin[0] != "https" or (
        origin not in _TRUSTED_HF_ORIGINS and _origin((os.getenv("HF_ENDPOINT") or "").strip()) != origin
    ) or (os.getenv("HF_HUB_DISABLE_IMPLICIT_TOKEN") or "").strip().lower() in ("1", "true", "yes", "on"):
        return {}
    token = (os.getenv("HF_TOKEN") or "").strip()
    with contextlib.suppress(Exception):
        from huggingface_hub import constants, get_token
        if getattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False):
            return {}
        token = token or (get_token() or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}

def _sha256_file(path: Path) -> tuple[str, int]:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest(), f.tell()

def _parse_retry_after(header_val: str | None, *, now_epoch: float | None = None) -> float | None:
    if not (val := (header_val or "").strip()):
        return None
    with contextlib.suppress(ValueError):
        return secs if math.isfinite(secs := float(val)) and secs >= 0 else None
    with contextlib.suppress(Exception):
        dt = parsedate_to_datetime(val)
        ts = (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt).timestamp()
        return max(0.0, ts - (time.time() if now_epoch is None else now_epoch))
    return None

def _open_staging_nofollow(path: Path, *, append: bool) -> Any:
    fd = os.open(path, os.O_WRONLY | _O_NOFOLLOW | (os.O_APPEND if append else os.O_TRUNC), 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError(f"Refusing to write to non-regular staging path: {path.name}")
        return os.fdopen(fd, "ab" if append else "wb")
    except Exception:
        os.close(fd)
        raise

def download_verified_file(
    url: str, dest: Path, expected_sha256: str, *, client: httpx.Client | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS, backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    max_bytes: int | None = None, progress_cb: Callable[[int, int | None], None] | None = None,
    retry_cb: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None, sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Path, int]:
    """Stream an HTTPS asset with retries, Range resume, cancellation, and SHA-256 verification."""
    raise_if_cancelled(cancel_event)
    if dest.is_symlink():
        raise RuntimeError(f"Refusing to download into symlinked path: {dest.name}")

    def _limit(sz: int | None) -> None:
        if max_bytes is not None and sz is not None and sz > max_bytes:
            raise RuntimeError(f"Download exceeded safety size limit on {dest.name}.")

    if dest.is_file() and (hit := _sha256_file(dest))[0] == expected_sha256:
        _limit(hit[1])
        if progress_cb:
            progress_cb(hit[1], hit[1])
        return dest, hit[1]

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part", delete=False) as tf:
        tmp_path = Path(tf.name)
    attempts, base_hdrs = max(1, int(max_attempts)), {"Accept-Encoding": "identity", **_hf_auth_headers_for_url(url)}

    def _backoff(att: int) -> float:
        jit = random.uniform(0.0, max(0.05, backoff_base_s * 0.25)) if backoff_base_s > 0 else 0.0
        return backoff_base_s * (2 ** (att - 1)) + jit

    def _reset_or_fail(can_retry: bool, reason: str, err: str | None = None) -> None:
        _open_staging_nofollow(tmp_path, append=False).close()
        if can_retry:
            raise _RetryAttempt(reason, 0.05)
        if err is not None:
            raise RuntimeError(err)

    def _commit(size_bytes: int) -> tuple[Path, int]:
        raise_if_cancelled(cancel_event)
        if dest.is_symlink():
            raise RuntimeError(f"Refusing to overwrite symlinked path: {dest.name}")
        _limit(size_bytes)
        os.replace(tmp_path, dest)
        if progress_cb:
            progress_cb(size_bytes, size_bytes)
        return dest, size_bytes

    http_cm = contextlib.nullcontext(client) if client is not None else httpx.Client(
        follow_redirects=True, timeout=httpx.Timeout(20.0, read=120.0)
    )
    try:
        with http_cm as http:
            for attempt in range(1, attempts + 1):
                raise_if_cancelled(cancel_event)
                offset = 0
                with contextlib.suppress(OSError):
                    st = tmp_path.lstat()
                    if not stat.S_ISREG(st.st_mode):
                        raise RuntimeError(f"Staging file changed to non-regular file for {dest.name}.")
                    offset = st.st_size
                if max_bytes is not None and offset > max_bytes:
                    _open_staging_nofollow(tmp_path, append=False).close()
                    offset = 0
                hdrs, can_retry = {**base_hdrs, **({"Range": f"bytes={offset}-"} if offset else {})}, attempt < attempts
                try:
                    with http.stream("GET", url, headers=hdrs) as resp:
                        status = resp.status_code
                        if status == 416 and offset > 0:
                            m = _CONTENT_RANGE_UNSAT_RE.match((resp.headers.get("content-range") or "").strip())
                            if m and offset == int(m[1]) and _sha256_file(tmp_path)[0] == expected_sha256:
                                return _commit(offset)
                            _reset_or_fail(can_retry, "Restarting partial download")
                            resp.raise_for_status()
                        if status in RETRYABLE_STATUS_CODES:
                            ra = _parse_retry_after(resp.headers.get("retry-after"))
                            if ra is not None and ra > MAX_RETRY_AFTER_S:
                                raise RuntimeError(
                                    f"Server asked to wait {int(round(ra))}s before retrying {dest.name}"
                                    f" (HTTP {status}) — please retry shortly."
                                )
                            if not can_retry:
                                resp.raise_for_status()
                            rp = (resp.reason_phrase or "").strip()
                            jit = random.uniform(0.0, min(0.5, MAX_RETRY_AFTER_S - ra)) if (ra is not None and backoff_base_s > 0) else 0.0
                            delay = (ra + jit) if ra is not None else _backoff(attempt)
                            raise _RetryAttempt(f"CDN hiccup (HTTP {status}{f' {rp}' if rp else ''})", delay)
                        resp.raise_for_status()
                        cl, expected_len = resp.headers.get("content-length"), None
                        if status == 206:
                            enc = (resp.headers.get("content-encoding") or "").strip().lower()
                            m = _CONTENT_RANGE_RE.match((resp.headers.get("content-range") or "").strip())
                            s, e, tot = (int(m[1]), int(m[2]), None if m[3] == "*" else int(m[3])) if m else (-1, -2, None)
                            expected_len, total_size = e - s + 1, tot if tot is not None else e + 1
                            bad_r = (enc and enc != "identity") or not m or e < s or s != offset or (tot is not None and e + 1 != tot)
                            bad_l = bool(cl and cl.isdigit() and int(cl) != expected_len)
                            if bad_r or bad_l:
                                kind = ("invalid byte range" if offset else "unexpected partial response") if bad_r else "inconsistent partial length"
                                _reset_or_fail(can_retry, f"Invalid resume response ({kind}) — restarting", f"Server returned {kind} for {dest.name}.")
                            is_resumed, bytes_done = offset > 0, offset
                        else:
                            total_size, is_resumed, bytes_done = int(cl) if (cl and cl.isdigit()) else None, False, 0
                        _limit(max(bytes_done, total_size or 0))
                        hasher, received = (None if is_resumed else hashlib.sha256()), 0
                        if progress_cb:
                            progress_cb(bytes_done, total_size)
                        with _open_staging_nofollow(tmp_path, append=is_resumed) as out:
                            for chunk in resp.iter_bytes():
                                raise_if_cancelled(cancel_event)
                                if chunk:
                                    received, bytes_done = received + len(chunk), bytes_done + len(chunk)
                                    _limit(bytes_done)
                                    out.write(chunk)
                                    if hasher:
                                        hasher.update(chunk)
                                    if progress_cb:
                                        progress_cb(bytes_done, total_size)
                        if expected_len is not None and received != expected_len:
                            _reset_or_fail(can_retry, "Truncated partial response — restarting from 0", f"Truncated response while resuming {dest.name}.")
                        if bytes_done <= 0:
                            raise RuntimeError(f"Downloaded file {dest.name} was empty.")
                        digest, verified_size = (hasher.hexdigest(), bytes_done) if hasher else _sha256_file(tmp_path)
                        if digest != expected_sha256:
                            _reset_or_fail(
                                is_resumed and can_retry, "Resumed partial checksum mismatch — restarting from 0",
                                f"Checksum mismatch for {dest.name}: expected {expected_sha256[:12]}…, got {digest[:12]}…",
                            )
                        return _commit(verified_size)
                except _RetryAttempt as r:
                    reason, delay = r.args
                except (httpx.TransportError, httpx.TimeoutException, httpx.StreamError) as exc:
                    if not can_retry:
                        raise RuntimeError(format_download_error(exc, label=dest.name)) from exc
                    reason, delay = "Connection interrupted", _backoff(attempt)
                except httpx.HTTPStatusError as exc:
                    raise RuntimeError(format_download_error(exc, label=dest.name)) from exc
                note = f"{reason} — retrying ({attempt + 1}/{attempts})…"
                logger.info("Download retry for %s: %s (sleep %.2fs)", dest.name, note, delay)
                if retry_cb:
                    retry_cb(attempt + 1, attempts, note)
                if delay > 0 and (cancel_event.wait(delay) if cancel_event is not None else sleep_fn(delay)):
                    raise DownloadCancelledError("Download cancelled.")
        raise RuntimeError(f"Failed to download {dest.name} after {attempts} attempts.")
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


class _RateMeter:
    def __init__(self, on_update: Callable[[dict[str, Any]], None] | None, throttle_s: float) -> None:
        self.lock, self._on_update, self._throttle_s = threading.Lock(), on_update, throttle_s
        self._last_emit, self._last_t, self._last_bytes, self.speed_bps = 0.0, time.monotonic(), 0, None

    def make_progress(
        self, now: float, done: int, total: int | None, *, cap: float = 99.5, require_done: bool = False, **kw: Any
    ) -> dict[str, Any]:
        if (dt := now - self._last_t) >= 0.4 and done >= self._last_bytes:
            inst = (done - self._last_bytes) / dt
            self.speed_bps = inst if self.speed_bps is None else (0.65 * self.speed_bps + 0.35 * inst)
            self._last_t, self._last_bytes = now, done
        speed = self.speed_bps
        eta = (total - done) / speed if (total and speed and speed > 1024 and done < total) else None
        pct = min(cap, (done / total) * 100.0) if (total and total > 0 and (done > 0 or not require_done)) else None
        return DownloadProgress(
            bytes_done=done, bytes_total=total, percent=pct, speed_bps=speed, eta_seconds=eta, **kw
        ).to_dict()

    def emit(self, build: Callable[[float], dict[str, Any]], *, force: bool = False) -> None:
        if self._on_update is None:
            return
        now = time.monotonic()
        with self.lock:
            if not force and (now - self._last_emit) < self._throttle_s:
                return
            self._last_emit, snap = now, build(now)
        with contextlib.suppress(Exception):
            self._on_update(snap)


class MultiFileProgressTracker:
    """Aggregates byte progress, smoothed transfer rate, and ETA across multi-file pack installs."""

    def __init__(
        self, *, file_count: int, approx_total_bytes: int | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None, throttle_s: float = 0.2,
    ) -> None:
        self.file_count = max(1, int(file_count))
        self.approx_total_bytes = approx_total_bytes if (approx_total_bytes and approx_total_bytes > 0) else None
        self._meter, self._done_bytes, self._done_files, self._cur_done, self._cur_total = (
            _RateMeter(on_update, throttle_s), 0, 0, 0, None
        )
        self._meta: dict[str, Any] = {
            "phase": "downloading", "current_file": "", "attempt": 1,
            "max_attempts": DEFAULT_MAX_ATTEMPTS, "retry_note": None, "cancellable": True,
        }

    def _snapshot(self, now: float) -> dict[str, Any]:
        done = self._done_bytes + self._cur_done
        if self._done_files + 1 >= self.file_count and self._cur_total:
            total: int | None = self._done_bytes + self._cur_total
        elif self.approx_total_bytes:
            total = max(self.approx_total_bytes, self._done_bytes + (self._cur_total or self._cur_done))
        else:
            total = self._cur_total if self.file_count == 1 else None
        return self._meter.make_progress(
            now, done, total, cap=99.5 if self._meta["phase"] == "downloading" else 100.0,
            file_index=min(self.file_count, self._done_files + 1), file_count=self.file_count, **self._meta,
        )

    def _set(self, **meta: Any) -> None:
        with self._meter.lock:
            self._meta.update(meta)
        self._meter.emit(self._snapshot, force=True)

    def start_file(self, filename: str) -> None:
        self._cur_done, self._cur_total = 0, None
        self._set(phase="downloading", current_file=filename, attempt=1, retry_note=None, cancellable=True)

    def on_file_progress(self, done: int, total: int | None) -> None:
        with self._meter.lock:
            self._cur_done = max(0, int(done))
            if total and total > 0:
                self._cur_total = int(total)
            if self._meta["phase"] == "retrying":
                self._meta.update(phase="downloading", retry_note=None)
        self._meter.emit(self._snapshot)

    def on_file_retry(self, attempt: int, max_attempts: int, note: str) -> None:
        self._set(phase="retrying", attempt=attempt, max_attempts=max_attempts, retry_note=note)

    def finish_file(self, size_bytes: int) -> None:
        with self._meter.lock:
            self._done_bytes, self._done_files = self._done_bytes + max(0, int(size_bytes)), self._done_files + 1
            self._cur_done, self._cur_total, self._meta["retry_note"] = 0, None, None
        self._meter.emit(self._snapshot, force=True)

    def set_phase(self, phase: str, *, note: str | None = None, cancellable: bool = False) -> None:
        self._set(phase=phase, retry_note=note, cancellable=cancellable)


def make_hf_progress_tqdm_class(
    on_update: Callable[[dict[str, Any]], None] | None, *, approx_total_bytes: int | None = None,
    cancel_event: threading.Event | None = None, throttle_s: float = 0.25,
) -> type:
    """Create a `huggingface_hub.utils.tqdm` subclass reporting DownloadProgress with cooperative cancel."""
    from huggingface_hub.utils import tqdm as hf_tqdm_base
    meter, bars, current = _RateMeter(on_update, throttle_s), [], [""]

    def _snapshot(now: float) -> dict[str, Any]:
        done, known = sum(b[0] for b in bars), sum(b[1] for b in bars if b[1] > 0)
        total = max(approx_total_bytes or 0, known) if (approx_total_bytes or known) else None
        return meter.make_progress(now, done, total, require_done=True, phase="downloading", current_file=current[0])

    class _HFProgressTqdm(hf_tqdm_base):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._tracked_total, self._tracked_n, self._bar = kwargs.get("total"), int(kwargs.get("initial") or 0), None
            unit, desc, name = str(kwargs.get("unit") or ""), str(kwargs.get("desc") or ""), str(kwargs.get("name") or "")
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)
            is_recon = name == "huggingface_hub.snapshot_download" or desc.lower().startswith("reconstructing")
            if not is_recon and (unit == "B" or (isinstance(self._tracked_total, (int, float)) and self._tracked_total > 10_000)):
                with meter.lock:
                    self._bar = [self._tracked_n, int(self._tracked_total or 0)]
                    bars.append(self._bar)
                    if desc:
                        current[0] = desc
                meter.emit(_snapshot, force=True)

        def __iter__(self):
            for item in self.iterable or ():
                raise_if_cancelled(cancel_event)
                yield item
                self.update(1)

        def update(self, n: int | float | None = 1) -> bool | None:
            raise_if_cancelled(cancel_event)
            self._tracked_n = self.n = max(0, self._tracked_n + int(n or 0))
            if self._bar is not None:
                with meter.lock:
                    self._bar[0], self._bar[1] = self._tracked_n, max(self._bar[1], int(self.total or self._tracked_total or 0))
                meter.emit(_snapshot)
            return super().update(n)

        def reset(self, total: int | float | None = None) -> None:
            self._tracked_n, self._tracked_total = 0, self._tracked_total if total is None else total
            if self._bar is not None:
                with meter.lock:
                    self._bar[0] = 0
                    if total is not None and int(total) > 0:
                        self._bar[1] = int(total)
            super().reset(total=total)

        def _set_desc(self, desc: str | None) -> None:
            if desc and self._bar is not None:
                with meter.lock:
                    current[0] = str(desc)

        def set_description(self, desc: str | None = None, refresh: bool | None = True) -> None:
            self._set_desc(desc)
            super().set_description(desc=desc, refresh=refresh)

        def set_description_str(self, desc: str | None = None, refresh: bool | None = True) -> None:
            self._set_desc(desc)
            super().set_description_str(desc=desc, refresh=refresh)

        def close(self) -> None:
            if self._bar is not None:
                meter.emit(_snapshot, force=True)
            super().close()

    return _HFProgressTqdm
