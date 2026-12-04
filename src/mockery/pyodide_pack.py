from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import threading
from pathlib import Path
from typing import Any, BinaryIO

import httpx

from .downloads import (
    DEFAULT_BACKOFF_BASE_S, DEFAULT_MAX_ATTEMPTS, MultiFileProgressTracker,
    _O_NOFOLLOW, _sha256_file, download_verified_file, raise_if_cancelled,
)

PYODIDE_VERSION, MANIFEST_FILENAME = "0.27.5", "manifest.json"
PYODIDE_BASE_URL = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full"
PYODIDE_FILE_SHA256: dict[str, str] = {
    "pyodide.js": "7fdbe66e53f68f6a4e93c295a667371759be093d2bd402bb44545514584039b6",
    "pyodide.asm.js": "3a889f073e628c2196c705b42fa0e955ba2e25c034b1e3dd589c35be675bc01b",
    "pyodide.asm.wasm": "f7fefe563134714a17abd65516d94960e8dbd96fe6778a7a842947fc9686b3a1",
    "python_stdlib.zip": "6030964967e447c887abc46c5f0967c55688644d759496de82a3ef09f49f5cba",
    "pyodide-lock.json": "be1807745da93daa09d360b109c17a0e526e74d664d1f1b9870aafcce98ce426",
}
PYODIDE_CORE_FILES: tuple[str, ...] = tuple(PYODIDE_FILE_SHA256)
MAX_SINGLE_FILE_BYTES, MAX_TOTAL_PACK_BYTES = 64 << 20, 100 << 20
MIME_BY_EXT: dict[str, str] = {
    **dict.fromkeys((".js", ".mjs"), "application/javascript; charset=utf-8"), ".wasm": "application/wasm",
    ".zip": "application/zip", ".json": "application/json; charset=utf-8", ".data": "application/octet-stream",
}
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)

def _open_nofollow(path: Any, is_dir: bool = False, dir_fd: int | None = None) -> tuple[int, os.stat_result] | None:
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | (_O_DIRECTORY if is_dir else 0), dir_fd=dir_fd)
        with contextlib.suppress(OSError):
            if (stat.S_ISDIR if is_dir else stat.S_ISREG)((st := os.fstat(fd)).st_mode):
                return fd, st
        os.close(fd)
    return None

class PyodidePackManager:
    """Opt-in offline Pyodide WASM runtime with pinned SHA-256 verification and symlink-safe serving."""

    def __init__(self, pack_dir: Path, base_url: str = PYODIDE_BASE_URL, *, expected_hashes: dict[str, str] | None = None) -> None:
        self.pack_dir, self.base_url, self._lock = pack_dir, base_url.rstrip("/"), threading.RLock()
        self.expected_hashes = dict(expected_hashes or PYODIDE_FILE_SHA256)

    def _verify_dir(self, keep: str | None = None) -> tuple[dict[str, Any], tuple[int, os.stat_result] | None] | None:
        if self.pack_dir.is_symlink() or not (d := _open_nofollow(self.pack_dir, True)):
            return None
        try:
            if not (mf := _open_nofollow(MANIFEST_FILENAME, dir_fd=d[0])):
                return None
            with os.fdopen(mf[0], "rb") as fh:
                raw = json.loads(fh.read()) if 0 < mf[1].st_size <= 65536 else None
            files = raw.get("files") if isinstance(raw, dict) and raw.get("version") == PYODIDE_VERSION else None
            if not isinstance(files, dict) or not all(
                isinstance(e := files.get(n), dict) and e.get("sha256") == sha and isinstance(sz := e.get("size"), int)
                and sz > 0 and stat.S_ISREG((st := os.stat(n, dir_fd=d[0], follow_symlinks=False)).st_mode)
                and st.st_size == sz for n, sha in self.expected_hashes.items()
            ):
                return None
            if keep is None:
                return raw, None
            if (kept := _open_nofollow(keep, dir_fd=d[0])) and kept[1].st_size == files[keep]["size"]:
                return raw, kept
            if kept:
                os.close(kept[0])
        except Exception:
            pass
        finally:
            os.close(d[0])
        return None

    def is_installed(self) -> bool:
        with self._lock:
            return self._verify_dir() is not None

    def open_asset(self, rel_path: str) -> tuple[BinaryIO, int, str, str] | None:
        raw = str(rel_path or "")
        if not raw or any(ch in raw for ch in ("\x00", "/", "\\")) or raw not in self.expected_hashes:
            raise ValueError(f"Unsupported or invalid Pyodide asset '{raw}'.")
        with self._lock:
            res = self._verify_dir(keep=raw)
        if not res or not res[1]:
            return None
        manifest, (fd, st) = res
        try:
            mime = MIME_BY_EXT.get(Path(raw).suffix.lower(), "application/octet-stream")
            etag = f'"{PYODIDE_VERSION}-{manifest["files"][raw]["sha256"][:16]}"'
            return os.fdopen(fd, "rb"), int(st.st_size), mime, etag
        except Exception:
            os.close(fd)
            raise

    def write_verified_manifest(self, target_dir: Path | None = None) -> dict[str, Any]:
        dest, meta = target_dir or self.pack_dir, {}
        for name, sha in self.expected_hashes.items():
            if (fp := dest / name).is_symlink() or not fp.is_file():
                raise RuntimeError(f"Missing required Pyodide core file: {name}")
            actual_sha, size = _sha256_file(fp)
            if size <= 0 or actual_sha != sha:
                raise RuntimeError(f"Checksum mismatch for Pyodide core file {name}.")
            meta[name] = {"sha256": actual_sha, "size": size}
        manifest = {"version": PYODIDE_VERSION, "files": meta}
        (dest / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    def install(
        self, *, client: httpx.Client | None = None, on_progress: Any = None,
        cancel_event: threading.Event | None = None, max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    ) -> Path:
        if self.pack_dir.is_symlink():
            raise RuntimeError("Refusing to install Pyodide into a symlinked directory.")
        parent, tag, total = self.pack_dir.parent, os.urandom(6).hex(), 0
        staging, backup = parent / f".pyodide_staging_{tag}", parent / f".pyodide_backup_{tag}"
        tracker = MultiFileProgressTracker(file_count=len(self.expected_hashes), approx_total_bytes=14 << 20, on_update=on_progress)
        http_cm = contextlib.nullcontext(client) if client else httpx.Client(
            follow_redirects=True, timeout=httpx.Timeout(15.0, read=120.0, write=30.0)
        )
        try:
            staging.mkdir(parents=True, exist_ok=True)
            with http_cm as http:
                for name, sha in self.expected_hashes.items():
                    tracker.start_file(name)
                    _, n = download_verified_file(
                        f"{self.base_url}/{name}", staging / name, sha, client=http, max_attempts=max_attempts,
                        backoff_base_s=backoff_base_s, max_bytes=min(MAX_SINGLE_FILE_BYTES, max(0, MAX_TOTAL_PACK_BYTES - total)),
                        progress_cb=tracker.on_file_progress, retry_cb=tracker.on_file_retry, cancel_event=cancel_event,
                    )
                    total += n
                    tracker.finish_file(n)
            raise_if_cancelled(cancel_event)
            tracker.set_phase("verifying", cancellable=False)
            self.write_verified_manifest(staging)
            with self._lock:
                raise_if_cancelled(cancel_event)
                if self.pack_dir.is_symlink():
                    raise RuntimeError("Refusing to overwrite symlinked Pyodide pack directory.")
                if had := self.pack_dir.exists():
                    self.pack_dir.rename(backup)
                try:
                    staging.rename(self.pack_dir)
                except Exception:
                    if had and backup.exists() and not self.pack_dir.exists():
                        backup.rename(self.pack_dir)
                    raise
            shutil.rmtree(backup, ignore_errors=True)
            return self.pack_dir
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def uninstall(self) -> bool:
        with self._lock:
            if not self.pack_dir.is_symlink() and not self.pack_dir.exists():
                return False
            self.pack_dir.unlink() if self.pack_dir.is_symlink() else shutil.rmtree(self.pack_dir)
            return True
