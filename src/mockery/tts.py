from __future__ import annotations

import asyncio
import contextlib
import functools
import importlib.util
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .downloads import (
    DEFAULT_BACKOFF_BASE_S, DEFAULT_MAX_ATTEMPTS, MultiFileProgressTracker, download_verified_file, raise_if_cancelled,
)
from .speech_text import speak_text

logger = logging.getLogger("mockery.tts")

KOKORO_REPO_ID, KOKORO_RELEASE_TAG, KOKORO_APPROX_MB = "thewh1teagle/kokoro-onnx", "model-files-v1.1", 183
KOKORO_MODEL_FILENAME, KOKORO_VOICES_FILENAME = "kokoro-v1.0.fp16.onnx", "voices-v1.0.bin"
KOKORO_MODEL_CANDIDATES = (KOKORO_MODEL_FILENAME, "kokoro-v1.0.onnx", "kokoro-v1.0.int8.onnx")
KOKORO_ASSETS: tuple[tuple[str, str, str], ...] = tuple(
    (fn, f"https://github.com/{KOKORO_REPO_ID}/releases/download/{KOKORO_RELEASE_TAG}/{fn}", sha)
    for fn, sha in (
        (KOKORO_MODEL_FILENAME, "f3a290d384fbb27966d462905c71a46cef9e5fd00516b40df32a0b4afe77ac96"),
        (KOKORO_VOICES_FILENAME, "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
    )
)
KOKORO_PREFERRED_VOICES = ("af_heart", "af_bella", "af_sarah", "am_michael", "am_fenrir", "bf_emma", "bm_george")

PHONON_REPO_ID, PHONON_REVISION = "gradium/phonon-31m-en", "92741c5b07d085ff840e26fea8ce43110b87852f"
PHONON_APPROX_MB, PHONON_MODEL_FILENAME = 62, "model.q8.gguf"
PHONON_ASSETS: tuple[tuple[str, str, str], ...] = tuple(
    (fn, f"https://huggingface.co/{PHONON_REPO_ID}/resolve/{PHONON_REVISION}/{fn}", sha)
    for fn, sha in (
        ("config.json", "b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85"),
        ("tokenizer.json", "691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936"),
        ("default-voice.safetensors", "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a"),
        (PHONON_MODEL_FILENAME, "a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae"),
    )
)
PHONON_REQUIRED_FILES = tuple(fn for fn, _, _ in PHONON_ASSETS)
PHONON_PREFERRED_VOICES = ("Harper", "Hadley", "Easton", "Juniper", "Trevor", "Maeve", "Miles", "default")
MAX_TTS_CHARS, MAX_TTS_CACHE_ENTRIES, MAX_TTS_CACHE_BYTES = 1600, 32, 16 * 1024 * 1024
KOKORO_INTER_SENTENCE_SILENCE_MS = 140
MACOS_PREFERRED_VOICES = ("Samantha", "Daniel", "Karen", "Moira", "Tessa", "Alex")

_PACK_META = {
    "kokoro": ("kokoro-onnx", "Kokoro-82M", "Kokoro", "local neural voice synthesis", KOKORO_APPROX_MB),
    "phonon": ("ptts", "Phonon-31M", "Phonon-31M", "Phonon-31M neural voice synthesis", PHONON_APPROX_MB),
}
_CLEAN_SUBS = tuple((re.compile(p, f), r) for p, r, f in (
    (r"\*\*([^*]+)\*\*", r"\1", 0), (r"\*([^*]+)\*", r"\1", 0),
    (r"\[([^\]]+)\]\([^)]+\)", r"\1", 0), (r"^\s*#+\s*", "", re.MULTILINE), (r"\s+", " ", 0),
))
_SENTENCE_SPLIT_RE, _CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+"), re.compile(r"(?<=[,;:])\s+")
_KOKORO_VOICE_RE, _PHONON_VOICE_RE = re.compile(r"[ab][fm]_[a-z]{2,16}"), re.compile(r"[A-Za-z][A-Za-z0-9_\-]{1,31}")


@functools.lru_cache(maxsize=1)
def optimal_ort_threads() -> int:
    total = os.cpu_count() or 4
    if sys.platform == "darwin":
        with contextlib.suppress(Exception):
            proc = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, timeout=1.0, check=False
            )
            if 1 <= (p := int((proc.stdout or "").strip())) <= 16:
                return max(1, min(8, max(p, min(6, max(1, total - 2)))))
    return max(1, min(6, total))


def _clean_text_for_speech(text: str) -> str:
    cleaned = speak_text(re.sub(r"```[\s\S]*?```", " ", text or ""))
    for pat, repl in _CLEAN_SUBS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned.strip()[:MAX_TTS_CHARS]


def _split_speech_sentences(text: str, *, min_chunk_chars: int = 24, max_chunk_chars: int = 220) -> list[str]:
    if not (clean := (text or "").strip()):
        return []
    expanded: list[str] = []
    for part in [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()] or [clean]:
        cls = (
            [part] if len(part) <= max_chunk_chars else [c.strip() for c in _CLAUSE_SPLIT_RE.split(part) if c.strip()]
        )
        for i, cl in enumerate(cls):
            if i and len(expanded[-1]) + 1 + len(cl) <= max_chunk_chars:
                expanded[-1] += f" {cl}"
            else:
                expanded.append(cl)
    merged: list[str] = []
    for chunk in expanded:
        if merged and len(merged[-1]) < min_chunk_chars:
            merged[-1] += f" {chunk}"
        else:
            merged.append(chunk)
    if len(merged) > 1 and len(merged[-1]) < min_chunk_chars:
        merged[-2] += f" {merged.pop()}"
    return merged


def _float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    arr = np.asarray(samples, np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0, out=arr if arr.flags.writeable else None)
    return (clipped * 32767.0).astype("<i2").tobytes() if arr.size else b""


async def _single_chunk_iter(pcm: bytes) -> AsyncIterator[bytes]:
    yield pcm


async def _run_subprocess(cmd: list[str], timeout: float, timeout_msg: str, err_prefix: str) -> None:
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(timeout_msg)
    if proc.returncode != 0:
        raise RuntimeError(f"{err_prefix}: {stderr.decode('utf-8', errors='ignore').strip()}")


class LocalTTSEngine:
    """Local-first TTS: Kokoro-82M ONNX, Gradium Phonon-31M GGUF, macOS `say`, or browser fallback."""

    def __init__(self, models_dir: Path) -> None:
        self.models_root, self.models_dir, self.phonon_dir = models_dir, models_dir / "kokoro", models_dir / "phonon"
        self._kokoro: Any = None
        self._kokoro_error = self._phonon = self._phonon_error = None
        self._kokoro_lock, self._phonon_lock, self._cache_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self._cached_macos_voices: list[str] | None = None
        self._pcm_cache: OrderedDict[tuple[str, str, int, str], tuple[bytes, int]] = OrderedDict()
        self._pcm_cache_bytes = 0

    def _cache_get(self, key: tuple[str, str, int, str]) -> tuple[bytes, int] | None:
        with self._cache_lock:
            if (hit := self._pcm_cache.get(key)) is not None:
                self._pcm_cache.move_to_end(key)
            return hit

    def _cache_put(self, key: tuple[str, str, int, str], pcm_bytes: bytes, sample_rate: int) -> None:
        if not (0 < (size := len(pcm_bytes)) <= MAX_TTS_CACHE_BYTES // 2):
            return
        with self._cache_lock:
            self._pcm_cache_bytes -= len(old[0]) if (old := self._pcm_cache.pop(key, None)) else 0
            self._pcm_cache[key], self._pcm_cache_bytes = (pcm_bytes, sample_rate), self._pcm_cache_bytes + size
            while len(self._pcm_cache) > MAX_TTS_CACHE_ENTRIES or self._pcm_cache_bytes > MAX_TTS_CACHE_BYTES:
                self._pcm_cache_bytes -= len(self._pcm_cache.popitem(last=False)[1][0])

    def _cache_clear_engine(self, engine_name: str) -> None:
        with self._cache_lock:
            for k in [k for k in self._pcm_cache if k[0] == engine_name]:
                self._pcm_cache_bytes -= len(self._pcm_cache.pop(k)[0])

    def _has_kokoro_runtime(self) -> bool:
        return importlib.util.find_spec("kokoro_onnx") is not None

    def _has_phonon_runtime(self) -> bool:
        return importlib.util.find_spec("ptts") is not None

    def _resolve_model_path(self) -> Path | None:
        return next((p for f in KOKORO_MODEL_CANDIDATES if (p := self.models_dir / f).is_file() and p.stat().st_size > 0), None)

    def is_kokoro_installed(self) -> bool:
        vp = self.models_dir / KOKORO_VOICES_FILENAME
        return self._resolve_model_path() is not None and vp.is_file() and vp.stat().st_size > 0

    def is_kokoro_available(self) -> bool:
        return self._has_kokoro_runtime()

    def is_phonon_installed(self) -> bool:
        return all((p := self.phonon_dir / f).is_file() and p.stat().st_size > 0 for f in PHONON_REQUIRED_FILES)

    def is_phonon_available(self) -> bool:
        return self._has_phonon_runtime()

    def _install_pack(
        self, pack: str, *, client: httpx.Client | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None, cancel_event: threading.Event | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS, backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
    ) -> bool:
        pkg, label, dl_label, desc, mb = _PACK_META[pack]
        dest_dir, assets = (self.models_dir, KOKORO_ASSETS) if pack == "kokoro" else (self.phonon_dir, PHONON_ASSETS)
        if not getattr(self, f"_has_{pack}_runtime")():
            raise RuntimeError(f"Package '{pkg}' is not installed in this environment. Run `uv sync` to enable {desc}.")
        dest_dir.mkdir(parents=True, exist_ok=True)
        tr = MultiFileProgressTracker(file_count=len(assets), approx_total_bytes=mb << 20, on_update=on_progress)
        for fn, url, sha in assets:
            tr.start_file(fn)
            dest = dest_dir / fn
            download_verified_file(
                url, dest, sha, client=client, max_attempts=max_attempts, backoff_base_s=backoff_base_s,
                progress_cb=tr.on_file_progress, retry_cb=tr.on_file_retry, cancel_event=cancel_event,
            )
            tr.finish_file(dest.stat().st_size if dest.is_file() else 0)
        raise_if_cancelled(cancel_event)
        if not getattr(self, f"is_{pack}_installed")():
            raise RuntimeError(f"{dl_label} model files failed to download.")
        tr.set_phase("loading", cancellable=False)
        if not getattr(self, f"_ensure_{pack}_loaded")():
            raise RuntimeError(getattr(self, f"_{pack}_error") or f"{label} failed to initialize after download.")
        return True

    def _uninstall_pack(self, name: str) -> bool:
        self._cache_clear_engine(name)
        dest = self.models_dir if name == "kokoro" else self.phonon_dir
        with getattr(self, f"_{name}_lock"):
            setattr(self, f"_{name}", None)
            setattr(self, f"_{name}_error", None)
            if existed := dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            return existed

    install_kokoro = functools.partialmethod(_install_pack, "kokoro")
    uninstall_kokoro = functools.partialmethod(_uninstall_pack, "kokoro")
    install_phonon = functools.partialmethod(_install_pack, "phonon")
    uninstall_phonon = functools.partialmethod(_uninstall_pack, "phonon")

    def _ensure_kokoro_loaded(self) -> bool:
        with self._kokoro_lock:
            if self._kokoro is not None:
                return True
            mp, vp = self._resolve_model_path(), self.models_dir / KOKORO_VOICES_FILENAME
            if mp is None or not vp.is_file() or not self._has_kokoro_runtime():
                return False
            try:
                import onnxruntime as ort
                from kokoro_onnx import Kokoro
                ort.set_default_logger_severity(3)
                if hasattr(Kokoro, "from_session"):
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads, opts.inter_op_num_threads = optimal_ort_threads(), 1
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(str(mp), sess_options=opts, providers=["CPUExecutionProvider"])
                    kokoro = Kokoro.from_session(sess, str(vp))
                else:
                    kokoro = Kokoro(str(mp), str(vp))
                with contextlib.suppress(Exception):
                    kokoro.tokenizer.phonemize("Ready.", lang="en-us")
                self._kokoro, self._kokoro_error = kokoro, None
                return True
            except Exception as exc:
                self._kokoro_error = str(exc)
                logger.warning("Failed to initialize Kokoro-82M TTS: %s", exc)
                return False

    def _ensure_phonon_loaded(self) -> bool:
        with self._phonon_lock:
            if self._phonon is not None:
                return True
            if not self.is_phonon_installed() or not self._has_phonon_runtime():
                return False
            try:
                import ptts
                self._phonon, self._phonon_error = ptts.TTS(model=str(self.phonon_dir), quant="q8_0", lang="en"), None
                return True
            except Exception as exc:
                self._phonon_error = str(exc)
                logger.warning("Failed to initialize Phonon-31M TTS: %s", exc)
                return False

    def warm_up_installed(self) -> list[str]:
        return [
            n for n in ("phonon", "kokoro")
            if getattr(self, f"is_{n}_installed")() and getattr(self, f"_has_{n}_runtime")()
            and getattr(self, f"_ensure_{n}_loaded")()
        ]

    def list_macos_voices(self) -> list[str]:
        if sys.platform != "darwin" or not shutil.which("say"):
            return []
        if self._cached_macos_voices is None:
            try:
                out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=3.0, check=False).stdout
                pat = re.compile(r"^([A-Za-z][A-Za-z0-9 _\-]{1,28}?)\s+[a-z]{2}_[A-Z]{2}\b")
                found = {m[1].strip() for ln in out.splitlines() if (m := pat.match(ln))}
                self._cached_macos_voices = (
                    [v for v in MACOS_PREFERRED_VOICES if v in found] or sorted(found)[:6] or ["Samantha"]
                )
            except Exception:
                self._cached_macos_voices = ["Samantha"]
        return list(self._cached_macos_voices)

    def status_dict(self) -> dict[str, Any]:
        from .state_machines import derive_tts_backend_state
        k_i, k_rt = self.is_kokoro_installed(), self._has_kokoro_runtime()
        p_i, p_rt = self.is_phonon_installed(), self._has_phonon_runtime()
        k_ok, p_ok = k_i and k_rt and not self._kokoro_error, p_i and p_rt and not self._phonon_error
        mac_ok = sys.platform == "darwin" and bool(shutil.which("say")) and bool(shutil.which("afconvert"))
        engine = "kokoro" if k_ok else "phonon" if p_ok else "macos_say" if mac_ok else "browser"
        state = derive_tts_backend_state(
            kokoro_installed=k_i, kokoro_runtime=k_rt, kokoro_error=self._kokoro_error,
            phonon_installed=p_i, phonon_runtime=p_rt, phonon_error=self._phonon_error, macos_say_available=mac_ok,
        )
        mac_v = MACOS_PREFERRED_VOICES if self._cached_macos_voices is None else self._cached_macos_voices
        voices = list({"kokoro": KOKORO_PREFERRED_VOICES, "phonon": PHONON_PREFERRED_VOICES, "macos_say": mac_v}.get(engine, ()))
        engines = {
            n: {
                "installed": i, "available": rt, "ready": ok, "size_mb": mb,
                "voices": list(vs) if ok else [], "error": err,
            }
            for n, i, rt, ok, mb, vs, err in (
                ("kokoro", k_i, k_rt, k_ok, KOKORO_APPROX_MB, KOKORO_PREFERRED_VOICES, self._kokoro_error),
                ("phonon", p_i, p_rt, p_ok, PHONON_APPROX_MB, PHONON_PREFERRED_VOICES, self._phonon_error),
            )
        }
        return {
            "engine": engine, "max_chars": MAX_TTS_CHARS, "backend_state": state.value,
            "kokoro_installed": k_i, "kokoro_available": k_rt, "phonon_installed": p_i, "phonon_available": p_rt,
            "neural_installed": k_ok or p_ok, "macos_say_available": mac_ok, "engines": engines,
            "voices": voices, "default_voice": voices[0] if voices else "",
            "error": self._kokoro_error or self._phonon_error,
        }

    @staticmethod
    def _parse_request(
        text: str, *, voice: str | None, rate: float, engine: str | None
    ) -> tuple[str, float, str | None, tuple[str, str]]:
        if not (speech := _clean_text_for_speech(text)):
            raise ValueError("Cannot synthesize empty text.")
        clamped = max(0.75, min(1.35, float(rate or 1.0)))
        req, cv = (engine or "").strip().lower(), (voice or "").strip() or None
        if cv and ":" in cv and (p := cv.split(":", 1))[0].lower() in ("kokoro", "phonon") and p[1].strip():
            req, cv = req or p[0].lower(), p[1].strip()
        if not req and cv:
            req = (
                "phonon" if cv in PHONON_PREFERRED_VOICES
                else "kokoro" if cv in KOKORO_PREFERRED_VOICES or _KOKORO_VOICE_RE.fullmatch(cv) else ""
            )
        return speech, clamped, cv, (("phonon", "kokoro") if req == "phonon" else ("kokoro", "phonon"))

    def _fail_engine(self, eng: str, exc: Exception, msg: str) -> None:
        with getattr(self, f"_{eng}_lock"):
            setattr(self, f"_{eng}_error", str(exc))
            setattr(self, f"_{eng}", None)
        logger.warning(msg, exc)

    async def _prep_neural(
        self, eng: str, speech: str, voice: str | None, rate: float
    ) -> tuple[tuple[str, str, int, str], str, str, tuple[bytes, int] | None] | None:
        ok = (
            getattr(self, f"is_{eng}_installed")() and getattr(self, f"_has_{eng}_runtime")()
            and not getattr(self, f"_{eng}_error")
        )
        if not (ok and await asyncio.to_thread(getattr(self, f"_ensure_{eng}_loaded"))):
            return None
        is_k = eng == "kokoro"
        if is_k:
            v_ok = bool(voice and (voice in KOKORO_PREFERRED_VOICES or _KOKORO_VOICE_RE.fullmatch(voice)))
        else:
            v_ok = bool(
                voice and not _KOKORO_VOICE_RE.fullmatch(voice)
                and (voice in PHONON_PREFERRED_VOICES or _PHONON_VOICE_RE.fullmatch(voice))
            )
        v = voice if (v_ok and voice) else (KOKORO_PREFERRED_VOICES if is_k else PHONON_PREFERRED_VOICES)[0]
        lang = ("en-gb" if v.startswith(("bf_", "bm_")) else "en-us") if is_k else ""
        key = (eng, v, int(round(rate * 100)) if is_k else 100, speech)
        return key, v, lang, self._cache_get(key)

    def _kokoro_synth_one(self, text: str, voice: str, speed: float, lang: str) -> tuple[bytes, int]:
        with self._kokoro_lock:
            if self._kokoro is None:
                raise RuntimeError("Kokoro-82M engine was unloaded.")
            samples, sr = self._kokoro.create(text, voice=voice, speed=speed, lang=lang)
        return _float32_to_pcm16_bytes(samples), int(sr)

    def _iter_phonon_pcm(
        self, speech: str, pv: str, *, stream: bool, stop: threading.Event | None = None
    ) -> Iterator[bytes]:
        if self._phonon is None:
            raise RuntimeError("Phonon-31M engine was unloaded.")
        use_stream, yielded = stream and callable(getattr(self._phonon, "stream", None)), False
        for v in (pv, "default") if pv != "default" else (pv,):
            try:
                it = self._phonon.stream(speech, voice=v) if use_stream else (self._phonon.synth(speech, voice=v),)
                for arr in it:
                    if stop and stop.is_set():
                        return
                    if pcm := _float32_to_pcm16_bytes(arr):
                        yielded = True
                        yield pcm
                return
            except Exception as exc:
                if yielded or v == "default" or (stop and stop.is_set()):
                    raise
                logger.info("Phonon voice %r unavailable (%s); falling back to bundled 'default' voice.", pv, exc)

    async def _try_kokoro_stream(
        self, speech: str, *, voice: str | None, clamped_rate: float
    ) -> tuple[int, AsyncIterator[bytes]] | None:
        if (prep := await self._prep_neural("kokoro", speech, voice, clamped_rate)) is None:
            return None
        key, kv, lang, cached = prep
        if cached is not None:
            return cached[1], _single_chunk_iter(cached[0])
        sentences = _split_speech_sentences(speech) or [speech]
        try:
            first_pcm, sr = await asyncio.to_thread(self._kokoro_synth_one, sentences[0], kv, clamped_rate, lang)
        except Exception as exc:
            self._fail_engine("kokoro", exc, "Kokoro-82M stream failed on first sentence; falling back: %s")
            return None
        gap = b"\x00\x00" * int(sr * KOKORO_INTER_SENTENCE_SILENCE_MS / 1000)
        async def _sentence_gen() -> AsyncIterator[bytes]:
            collected = [first_pcm]
            yield first_pcm
            try:
                for sent in sentences[1:]:
                    if chunk := (await asyncio.to_thread(self._kokoro_synth_one, sent, kv, clamped_rate, lang))[0]:
                        for part in ((gap, chunk) if gap else (chunk,)):
                            collected.append(part)
                            yield part
            except Exception as exc:
                logger.warning("Kokoro-82M stream aborted mid-utterance: %s", exc)
                return
            self._cache_put(key, b"".join(collected), sr)
        return sr, _sentence_gen()

    async def _try_phonon_stream(self, speech: str, *, voice: str | None) -> tuple[int, AsyncIterator[bytes]] | None:
        if (prep := await self._prep_neural("phonon", speech, voice, 1.0)) is None:
            return None
        key, pv, _, cached = prep
        if cached is not None:
            return cached[1], _single_chunk_iter(cached[0])
        loop, queue, stop = asyncio.get_running_loop(), asyncio.Queue(maxsize=6), threading.Event()
        sr = int(getattr(self._phonon, "sample_rate", 24000))

        def _put_sync(item: tuple[str, Any]) -> bool:
            if stop.is_set():
                return False
            fut = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
            while not stop.is_set():
                try:
                    fut.result(timeout=0.05)
                    return True
                except TimeoutError:
                    continue
                except Exception:
                    return False
            fut.cancel()
            return False

        def _producer() -> None:
            try:
                with self._phonon_lock:
                    for pcm in self._iter_phonon_pcm(speech, pv, stream=True, stop=stop):
                        if stop.is_set() or not _put_sync(("chunk", pcm)):
                            return
                _put_sync(("done", None))
            except Exception as exc:
                _put_sync(("error", exc))

        threading.Thread(target=_producer, name="phonon-tts-stream", daemon=True).start()
        try:
            kind, payload = await queue.get()
        except BaseException:
            stop.set()
            raise
        if kind != "chunk":
            stop.set()
            if kind == "error":
                msg = "Phonon-31M stream failed on first chunk; falling back: %s"
                await asyncio.to_thread(self._fail_engine, "phonon", payload, msg)
            return None

        engine_ref = self

        class _ManagedPhononStream:
            def __init__(self) -> None:
                self._closed, self._first, self._collected = False, payload, [payload]

            def close(self) -> None:
                if not self._closed:
                    self._closed = True
                    stop.set()

            async def aclose(self) -> None:
                self.close()

            def __aiter__(self) -> AsyncIterator[bytes]:
                return self

            async def __anext__(self) -> bytes:
                if self._closed:
                    raise StopAsyncIteration
                if self._first is not None:
                    chunk, self._first = self._first, None
                    return chunk
                try:
                    k, val = await queue.get()
                except BaseException:
                    self.close()
                    raise
                if k == "chunk":
                    self._collected.append(val)
                    return val
                self.close()
                if k == "done":
                    engine_ref._cache_put(key, b"".join(self._collected), sr)
                else:
                    logger.warning("Phonon-31M stream errored mid-utterance: %s", val)
                raise StopAsyncIteration

            def __del__(self) -> None:
                self.close()

        return sr, _ManagedPhononStream()

    async def open_pcm_stream(
        self, text: str, *, voice: str | None = None, rate: float = 1.0, engine: str | None = None
    ) -> tuple[str, int, AsyncIterator[bytes]]:
        speech, clamped, clean_voice, order = self._parse_request(text, voice=voice, rate=rate, engine=engine)
        for eng in order:
            res = (
                await self._try_phonon_stream(speech, voice=clean_voice) if eng == "phonon"
                else await self._try_kokoro_stream(speech, voice=clean_voice, clamped_rate=clamped)
            )
            if res is not None:
                return eng, res[0], res[1]
        wav_bytes, used = await self._synthesize_macos_wav(speech, voice=voice, clamped_rate=clamped)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            return used, wf.getframerate(), _single_chunk_iter(wf.readframes(wf.getnframes()))

    async def _synthesize_macos_wav(self, speech: str, *, voice: str | None, clamped_rate: float) -> tuple[bytes, str]:
        if not (sys.platform == "darwin" and shutil.which("say") and shutil.which("afconvert")):
            raise RuntimeError(
                "No server-side local TTS backend available on this platform; use browser speech synthesis."
            )
        voices = await asyncio.to_thread(self.list_macos_voices)
        chosen = voice if voice in set(voices) else (voices[0] if voices else None)
        with tempfile.TemporaryDirectory(prefix="mockery_tts_") as td:
            aiff, wav = os.path.join(td, "speech.aiff"), os.path.join(td, "speech.wav")
            wpm = str(int(round(185 * clamped_rate)))
            cmd = ["say", "-r", wpm, "-o", aiff, *(["-v", chosen] if chosen else []), "--", speech]
            await _run_subprocess(cmd, 15.0, "Local speech synthesis timed out.", "macOS say failed")
            await _run_subprocess(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", aiff, wav],
                10.0, "Audio conversion timed out.", "afconvert failed",
            )
            if not os.path.isfile(wav):
                raise RuntimeError("afconvert failed: ")
            return Path(wav).read_bytes(), "macos_say"

    async def synthesize_wav(
        self, text: str, *, voice: str | None = None, rate: float = 1.0, engine: str | None = None
    ) -> tuple[bytes, str]:
        speech, clamped, clean_voice, order = self._parse_request(text, voice=voice, rate=rate, engine=engine)
        for eng in order:
            if (prep := await self._prep_neural(eng, speech, clean_voice, clamped)) is None:
                continue
            key, v, lang, cached = prep
            if cached is not None:
                pcm, sr = cached
            else:
                def _synth() -> tuple[bytes, int]:
                    if eng == "kokoro":
                        return self._kokoro_synth_one(speech, v, clamped, lang)
                    with self._phonon_lock:
                        return b"".join(self._iter_phonon_pcm(speech, v, stream=False)), int(
                            getattr(self._phonon, "sample_rate", 24000)
                        )
                try:
                    pcm, sr = await asyncio.to_thread(_synth)
                    self._cache_put(key, pcm, sr)
                except Exception as exc:
                    msg = f"{_PACK_META[eng][1]} synthesis failed; falling back to next voice engine: %s"
                    self._fail_engine(eng, exc, msg)
                    continue
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setparams((1, 2, sr, 0, "NONE", "not compressed"))
                wf.writeframes(pcm)
            return buf.getvalue(), eng
        return await self._synthesize_macos_wav(speech, voice=voice, clamped_rate=clamped)
