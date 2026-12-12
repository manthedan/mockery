from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .asr import PARAKEET_WEIGHT_BYTES, parakeet_snapshot_is_complete
from .downloads import (
    DownloadCancelledError, DownloadProgress, filter_supported_kwargs, format_download_error,
    hf_hub_dir, hf_repo_delete, make_hf_progress_tqdm_class, raise_if_cancelled,
)
from .redactor import RAMPART_APPROX_MB, RAMPART_REPO_ID, RampartRedactor
from .state_machines import AddonPackState, compute_allowed_addon_pack_events, derive_addon_pack_state
from .tts import KOKORO_APPROX_MB, KOKORO_REPO_ID, PHONON_APPROX_MB, PHONON_REPO_ID

logger = logging.getLogger("mockery.addons")
_HF_CACHE_TTL_SECONDS, _hf_hub_dir = 2.0, hf_hub_dir
_hf_repo_status_cache: dict[tuple[str, str], tuple[float, bool]] = {}
MODULE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    k: {"label": lbl, "description": desc}
    for k, lbl, desc in (
        ("practice_mode", "AI Mock Practice", "Solo mock interviews shaped by your resume and target job,"
         " with a supportive coach that leads with your strengths."),
        ("system_design_studio", "System Design Whiteboard", "Sketch your architecture while you talk."
         " Your interviewer sees the diagram and asks about what you actually drew."),
        ("coding_studio", "Coding Studio", "Write and run JavaScript or Python against real tests,"
         " with friendly step-by-step coaching when you want it."),
    )
}
DEFAULT_MODULES: dict[str, bool] = dict.fromkeys(MODULE_DESCRIPTIONS, True)
_PACK_KEYS = ("id", "name", "model", "category", "size_mb", "description", "repo_id")
_PACK_CATALOG: tuple[tuple[str, str, str, str, int, str, str], ...] = (
    ("rampart_pii", "Resume Privacy Scrubber", "Rampart", "privacy", RAMPART_APPROX_MB,
     "Finds names, employers, and contact details on this Mac,"
     " so they are hidden before anything reaches a cloud AI.", RAMPART_REPO_ID),
    ("parakeet_v2", "English Speech Recognition", "Parakeet TDT 0.6B v2", "speech", round(PARAKEET_WEIGHT_BYTES["v2"] / 2**20),
     "Offline speech recognition for English. Turns what you say into text without leaving this Mac.",
     "mlx-community/parakeet-tdt-0.6b-v2"),
    ("parakeet_v3", "Multilingual Speech Recognition", "Parakeet TDT 0.6B v3", "speech", round(PARAKEET_WEIGHT_BYTES["v3"] / 2**20),
     "Offline speech recognition for 25 European languages.", "mlx-community/parakeet-tdt-0.6b-v3"),
    ("phonon_tts", "Phonon Fast Voice", "Phonon-31M", "voice", PHONON_APPROX_MB,
     "A lightweight interviewer voice that answers instantly, fully offline.", PHONON_REPO_ID),
    ("kokoro_tts", "Kokoro Studio Voice", "Kokoro-82M", "voice", KOKORO_APPROX_MB,
     "A warm, natural interviewer voice with US and UK accents."
     " Interrupt it any time, just like a real conversation.", KOKORO_REPO_ID),
    ("pyodide_python", "Python for Coding Rounds", "Pyodide", "coding", 14,
     "Runs your Python tests safely on this Mac during coding practice. No internet needed.", ""),
)
_STATIC_STATUS_DETAILS = {
    AddonPackState.INSTALLED: "Installed", AddonPackState.ERROR: "Failed",
    AddonPackState.COMING_SOON: "Not enabled in this build", AddonPackState.NOT_INSTALLED: "Not installed",
}

def _invalidate_hf_repo_cache(repo_id: str | None = None) -> None:
    for k in list(_hf_repo_status_cache):
        if repo_id is None or k[1] == repo_id or k[1].startswith(f"{repo_id}:"):
            _hf_repo_status_cache.pop(k, None)

def _has_file(path: str | Path) -> bool:
    with contextlib.suppress(OSError), os.scandir(path) as it:
        for e in it:
            with contextlib.suppress(OSError):
                if e.is_file(follow_symlinks=True) and e.stat(follow_symlinks=True).st_size > 0:
                    return True
    return False

def _hf_repo_has_files(repo_dir: Path, *, snapshot_validator: Callable[[Path], bool] | None = None) -> bool:
    if not repo_dir.is_dir():
        return False
    check = snapshot_validator or _has_file
    if not (snaps := repo_dir / "snapshots").is_dir():
        return check(repo_dir)
    with contextlib.suppress(OSError):
        if snapshot_validator and (rev := (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()):
            return snapshot_validator(snaps / rev)
    with contextlib.suppress(OSError), os.scandir(snaps) as it:
        return any(s.is_dir() and check(Path(s.path)) for s in it)
    return False

def _hf_repo_cached(
    repo_id: str, *, bypass_cache: bool = False, snapshot_validator: Callable[[Path], bool] | None = None
) -> bool:
    hub_dir, now = _hf_hub_dir(), time.monotonic()
    key = (str(hub_dir), f"{repo_id}:{getattr(snapshot_validator, '__name__', '') if snapshot_validator else ''}")
    if not bypass_cache and (cached := _hf_repo_status_cache.get(key)) and (now - cached[0]) < _HF_CACHE_TTL_SECONDS:
        return cached[1]
    res = _hf_repo_has_files(hub_dir / f"models--{repo_id.replace('/', '--')}", snapshot_validator=snapshot_validator)
    _hf_repo_status_cache[key] = (now, res)
    return res

def _hf_repo_delete(repo_id: str) -> bool:
    _invalidate_hf_repo_cache(repo_id)
    try:
        return hf_repo_delete(repo_id)
    finally:
        _invalidate_hf_repo_cache()

def _progress_label(prog: dict[str, Any], cancelled: bool) -> str:
    if cancelled and prog.get("cancellable", True):
        return "Cancelling…"
    phase, pct = prog.get("phase"), prog.get("percent")
    if phase == "retrying" and prog.get("retry_note"):
        return str(prog["retry_note"])
    return {"verifying": "Verifying…", "loading": "Initializing…"}.get(
        phase, f"Downloading {int(round(pct))}%…" if isinstance(pct, (int, float)) and pct > 0 else "Downloading…"
    )

def _download_parakeet(repo_id: str, approx_mb: int, on_prog: Any, cancel_event: threading.Event) -> None:
    from huggingface_hub import snapshot_download
    try:
        tqdm_cls = make_hf_progress_tqdm_class(on_prog, approx_total_bytes=approx_mb << 20, cancel_event=cancel_event)
        kw = filter_supported_kwargs(
            snapshot_download, {"allow_patterns": ["config.json", "model.safetensors"], "tqdm_class": tqdm_cls}
        )
        snapshot_download(repo_id, **kw)
        raise_if_cancelled(cancel_event)
        on_prog(DownloadProgress(phase="verifying", percent=100.0, cancellable=False).to_dict())
    finally:
        _invalidate_hf_repo_cache()

def _parakeet_handler(repo: str, mb: int) -> dict[str, Callable[..., Any]]:
    val = parakeet_snapshot_is_complete
    return {
        "is_installed": lambda b=False: _hf_repo_cached(repo, bypass_cache=b, snapshot_validator=val),
        "install": lambda on_progress=None, cancel_event=None: asyncio.to_thread(
            _download_parakeet, repo, mb, on_progress, cancel_event
        ),
        "uninstall": lambda: asyncio.to_thread(_hf_repo_delete, repo), "available": lambda: True,
    }


class AddonManager:
    """Manages UI module toggles and downloadable local AI packs."""

    def __init__(
        self, data_root: Path, redactor: RampartRedactor, *,
        extra_pack_handlers: dict[str, dict[str, Callable[..., Any]]] | None = None,
    ) -> None:
        self.data_root, self.config_path, self.redactor = data_root, data_root / "addons.json", redactor
        self.extra_handlers: dict[str, dict[str, Callable[..., Any]]] = extra_pack_handlers or {}
        self._installing, self._uninstalling, self._errors, self._progress = {}, {}, {}, {}
        self._cancel_events, self._active_op_ids, self._pack_locks, self._install_tasks = {}, {}, {}, {}
        self._op_seq, self._revision, self._server_epoch = 0, 0, secrets.token_hex(6)
        self._modules, self._on_change, self._post_install_hook = self._load_modules(), None, None
        self._builtins: dict[str, dict[str, Callable[..., Any]]] = {
            "rampart_pii": {
                "is_installed": lambda _b=False: bool(self.redactor.is_downloaded()),
                "install": lambda on_progress=None, cancel_event=None: asyncio.to_thread(
                    self.redactor.ensure_downloaded, on_progress=on_progress, cancel_event=cancel_event
                ),
                "uninstall": lambda: asyncio.to_thread(self.redactor.delete_cache), "available": lambda: True,
            },
            **{r[0]: _parakeet_handler(r[6], r[4]) for r in _PACK_CATALOG if r[0].startswith("parakeet_")},
        }

    def set_change_listener(self, listener: Callable[[str | None, str | None], Any] | None) -> None:
        self._on_change = listener
    def set_post_install_hook(self, hook: Callable[[str], Any] | None) -> None:
        self._post_install_hook = hook
    def _handler(self, pack_id: str) -> dict[str, Callable[..., Any]] | None:
        return self.extra_handlers.get(pack_id) or self._builtins.get(pack_id)

    def _notify(self, pack_id: str | None = None, event: str | None = None) -> None:
        self._revision += 1
        with contextlib.suppress(Exception):
            if self._on_change and asyncio.iscoroutine(res := self._on_change(pack_id, event)):
                try:
                    asyncio.get_running_loop().create_task(res).add_done_callback(
                        lambda d: None if d.cancelled() else d.exception()
                    )
                except RuntimeError:
                    res.close()

    def register_pack_handler(
        self, pack_id: str, *, is_installed: Callable[[], bool],
        install: Callable[[], Any], uninstall: Callable[[], bool], available: bool = True,
    ) -> None:
        self.extra_handlers[pack_id] = {
            "is_installed": is_installed, "install": install, "uninstall": uninstall, "available": lambda: available,
        }

    def _load_modules(self) -> dict[str, bool]:
        mods = dict(DEFAULT_MODULES)
        with contextlib.suppress(Exception):
            if isinstance(saved := json.loads(self.config_path.read_text(encoding="utf-8")).get("modules"), dict):
                mods.update({k: bool(saved[k]) for k in DEFAULT_MODULES if k in saved})
        return mods

    def update_modules(self, updates: dict[str, bool]) -> dict[str, bool]:
        self._modules.update({k: bool(v) for k, v in updates.items() if k in DEFAULT_MODULES})
        self.data_root.mkdir(parents=True, exist_ok=True)
        (tmp := self.config_path.with_suffix(".json.tmp")).write_text(
            json.dumps({"modules": self._modules}, indent=2) + "\n", encoding="utf-8"
        )
        tmp.replace(self.config_path)
        self._revision += 1
        return dict(self._modules)

    def _is_pack_installed(self, pack_id: str, *, bypass_cache: bool = True) -> bool:
        if not (h := self._handler(pack_id)):
            return False
        return bool(h["is_installed"]() if pack_id in self.extra_handlers else h["is_installed"](bypass_cache))

    def _require_handler(self, pack_id: str, *, installable: bool = False) -> dict[str, Callable[..., Any]]:
        h = self._handler(pack_id)
        if not h or (installable and not h["available"]()):
            raise ValueError(f"Unknown{' or unavailable' if installable else ''} add-on pack '{pack_id}'")
        return h

    def _pack_spec(self, row: tuple[Any, ...]) -> dict[str, Any]:
        pid, h, err = row[0], self._handler(row[0]), self._errors.get(row[0])
        inst, avail = self._is_pack_installed(pid, bypass_cache=False), bool(h and h["available"]())
        st = derive_addon_pack_state(
            installed=inst, available=avail, installing=pid in self._installing,
            uninstalling=pid in self._uninstalling, error=err,
        )
        allowed, blocked = compute_allowed_addon_pack_events(st, installed=inst, available=avail)
        detail = self._installing[pid] if st == AddonPackState.INSTALLING else self._uninstalling.get(
            pid, _STATIC_STATUS_DETAILS.get(st, "")
        )
        prog = self._progress.get(pid) if st == AddonPackState.INSTALLING else None
        return {
            **dict(zip(_PACK_KEYS, row)), "installed": inst, "available": avail, "state": st.value,
            "allowed_events": allowed, "blocked_reasons": blocked, "status_detail": detail,
            **({"progress": dict(prog)} if prog is not None else {}), **({"error": err} if err else {}),
        }

    def get_pack_spec(self, pack_id: str) -> dict[str, Any] | None:
        return next((self._pack_spec(r) for r in _PACK_CATALOG if r[0] == pack_id), None)

    def status_dict(self) -> dict[str, Any]:
        mods = [{"id": k, "enabled": bool(self._modules.get(k, True)), **m} for k, m in MODULE_DESCRIPTIONS.items()]
        return {
            "server_epoch": self._server_epoch, "revision": self._revision,
            "modules": mods, "modules_map": dict(self._modules), "packs": [self._pack_spec(r) for r in _PACK_CATALOG],
        }

    @staticmethod
    async def _await_uninterruptible(awaitable: Any) -> Any:
        if not (asyncio.iscoroutine(awaitable) or asyncio.isfuture(awaitable)):
            return awaitable
        task, cancelled = asyncio.ensure_future(awaitable), False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            if not task.cancelled():
                task.exception()
            raise asyncio.CancelledError
        return task.result()

    @staticmethod
    def _call_install_handler(fn: Callable[..., Any], *, on_progress: Any, cancel_event: threading.Event) -> Any:
        return fn(**filter_supported_kwargs(fn, {"on_progress": on_progress, "cancel_event": cancel_event}))

    def _seed_installing(self, pack_id: str) -> None:
        self._errors.pop(pack_id, None)
        self._installing[pack_id] = "Downloading…"
        self._progress[pack_id] = DownloadProgress(phase="downloading").to_dict()

    async def _run_install_locked(self, pack_id: str, *, op_id: int, cancel_event: threading.Event) -> None:
        h, loop, terminal = self._require_handler(pack_id, installable=True), asyncio.get_running_loop(), "installed"

        def _apply(prog: dict[str, Any]) -> None:
            if self._active_op_ids.get(pack_id) == op_id and pack_id in self._installing:
                self._progress[pack_id] = dict(prog)
                self._installing[pack_id] = _progress_label(prog, cancel_event.is_set())
                self._notify(pack_id, "progress")

        def _on_prog(prog: dict[str, Any]) -> None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_apply, prog)

        async with self._pack_locks.setdefault(pack_id, asyncio.Lock()):
            try:
                raise_if_cancelled(cancel_event)
                self._seed_installing(pack_id)
                self._notify(pack_id, "started")
                res = self._call_install_handler(h["install"], on_progress=_on_prog, cancel_event=cancel_event)
                await self._await_uninterruptible(res)
                raise_if_cancelled(cancel_event)
                if self._post_install_hook:
                    await self._await_uninterruptible(self._post_install_hook(pack_id))
            except DownloadCancelledError:
                terminal = "cancelled"
                self._errors.pop(pack_id, None)
                logger.info("Cancelled add-on pack install: %s", pack_id)
            except asyncio.CancelledError:
                terminal = "cancelled"
                raise
            except Exception as exc:
                terminal, clean_err = "error", format_download_error(exc)
                self._errors[pack_id] = clean_err
                raise RuntimeError(clean_err) from exc
            finally:
                if self._active_op_ids.get(pack_id) == op_id:
                    for store in (self._active_op_ids, self._installing, self._progress):
                        store.pop(pack_id, None)
                if self._cancel_events.get(pack_id) is cancel_event:
                    self._cancel_events.pop(pack_id, None)
                self._notify(pack_id, terminal)

    def _ensure_install_task(self, pack_id: str) -> asyncio.Task[Any]:
        self._require_handler(pack_id, installable=True)
        if (existing := self._install_tasks.get(pack_id)) is not None and not existing.done():
            return existing
        self._op_seq += 1
        op_id, cancel_event = self._op_seq, threading.Event()
        self._seed_installing(pack_id)
        self._active_op_ids[pack_id], self._cancel_events[pack_id] = op_id, cancel_event
        self._revision += 1
        task = asyncio.create_task(self._run_install_locked(pack_id, op_id=op_id, cancel_event=cancel_event))
        self._install_tasks[pack_id] = task
        def _cleanup(done: asyncio.Task[Any]) -> None:
            if self._install_tasks.get(pack_id) is done:
                self._install_tasks.pop(pack_id, None)
            if not done.cancelled() and (exc := done.exception()) is not None:
                logger.warning("Background install for %s failed: %s", pack_id, exc)
        task.add_done_callback(_cleanup)
        return task

    def start_install_pack(self, pack_id: str) -> dict[str, Any]:
        self._ensure_install_task(pack_id)
        return self.status_dict()

    async def install_pack(self, pack_id: str) -> dict[str, Any]:
        await asyncio.shield(self._ensure_install_task(pack_id))
        return self.status_dict()

    def cancel_install(self, pack_id: str) -> dict[str, Any]:
        self._require_handler(pack_id)
        if (ev := self._cancel_events.get(pack_id)) is not None and (
            (prog := self._progress.get(pack_id)) is None or prog.get("cancellable") is not False
        ):
            ev.set()
            if pack_id in self._installing:
                self._installing[pack_id] = "Cancelling…"
            self._notify(pack_id, "cancelling")
        return self.status_dict()

    async def uninstall_pack(self, pack_id: str) -> dict[str, Any]:
        h, terminal = self._require_handler(pack_id), "uninstalled"
        async with self._pack_locks.setdefault(pack_id, asyncio.Lock()):
            self._errors.pop(pack_id, None)
            self._uninstalling[pack_id] = "Removing…"
            self._notify(pack_id, "uninstalling")
            try:
                await self._await_uninterruptible(h["uninstall"]())
                if self._is_pack_installed(pack_id):
                    raise RuntimeError(f"Could not completely remove {pack_id} from disk.")
            except asyncio.CancelledError:
                terminal = "cancelled"
                raise
            except Exception as exc:
                terminal, self._errors[pack_id] = "error", format_download_error(exc)
                raise
            finally:
                self._uninstalling.pop(pack_id, None)
                self._notify(pack_id, terminal)
        return self.status_dict()
