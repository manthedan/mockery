"""Add-On Packs, Pyodide Assets, Local TTS, and Local ASR HTTP router."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from typing import Any, Literal

import numpy as np

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ..downloads import format_download_error
from ..state_machines import InvalidStateTransitionError
from ..vad import FRAME_SAMPLES, SAMPLE_RATE, ChannelVADSegmenter

MAX_ASR_AUDIO_BYTES = 4 * 1024 * 1024


class AddonModulesUpdateRequest(BaseModel):
    modules: dict[str, bool]


class TTSSpeakRequest(BaseModel):
    text: str
    voice: str | None = None
    rate: float = 1.0
    engine: str | None = Field(default=None, max_length=24)


def _pack_conflict(pack: dict[str, Any], pack_id: str, event: str, verb: str) -> HTTPException:
    return HTTPException(
        409,
        detail=InvalidStateTransitionError(
            machine="addon_pack", current_state=pack["state"], event=event, allowed_events=pack["allowed_events"],
            remediation=pack["blocked_reasons"].get(event, f"Cannot {verb} '{pack_id}' while in state '{pack['state']}'."),
        ).to_dict(),
    )


async def _acquire_sem(sem: asyncio.Semaphore, busy_detail: str) -> None:
    try:
        await asyncio.wait_for(sem.acquire(), timeout=0.05)
    except TimeoutError as exc:
        raise HTTPException(429, detail=busy_detail) from exc


def build_addons_router(runtime: Any, *, decode_audio_fn: Callable[[bytes, str], Any]) -> APIRouter:
    router = APIRouter()

    @router.get("/api/addons")
    async def get_addons_status() -> dict[str, Any]:
        return runtime.addons.status_dict()

    @router.post("/api/addons/modules")
    async def update_addon_modules(body: AddonModulesUpdateRequest) -> dict[str, Any]:
        runtime.addons.update_modules(body.modules)
        return runtime.addons.status_dict()

    async def _run_pack_action(pack_id: str, event: str, verb: str, op_fn: Callable[[str], Any]) -> dict[str, Any]:
        pack = runtime.addons.get_pack_spec(pack_id)
        if pack is not None and event not in pack["allowed_events"]:
            raise _pack_conflict(pack, pack_id, event, verb)
        try:
            status = await op_fn(pack_id)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        except Exception as exc:
            if event == "install":
                raise HTTPException(500, detail=f"Failed to install {pack_id}: {format_download_error(exc)}") from exc
            raise
        return {"addons": status, "profile": runtime.profiles.public_dict(), "tts": runtime.tts.status_dict()}

    @router.post("/api/addons/{pack_id}/install")
    async def install_addon_pack(pack_id: str, background: bool = Query(default=False)) -> Any:
        if not background:
            return await _run_pack_action(pack_id, "install", "install", runtime.addons.install_pack)
        pack = runtime.addons.get_pack_spec(pack_id)
        if pack is not None and "install" not in pack["allowed_events"]:
            if pack["state"] == "installing":
                return JSONResponse(status_code=202, content={"addons": runtime.addons.status_dict(), "tts": runtime.tts.status_dict(), "background": True})
            raise _pack_conflict(pack, pack_id, "install", "install")
        try:
            status = runtime.addons.start_install_pack(pack_id)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        return JSONResponse(status_code=202, content={"addons": status, "tts": runtime.tts.status_dict(), "background": True})

    @router.post("/api/addons/{pack_id}/cancel")
    async def cancel_addon_pack(pack_id: str) -> dict[str, Any]:
        try:
            status = runtime.addons.cancel_install(pack_id)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        return {"addons": status, "tts": runtime.tts.status_dict()}

    @router.delete("/api/addons/{pack_id}")
    async def uninstall_addon_pack(pack_id: str) -> dict[str, Any]:
        return await _run_pack_action(pack_id, "uninstall", "remove", runtime.addons.uninstall_pack)

    @router.get("/api/addons/pyodide/{asset_path:path}")
    async def serve_pyodide_asset(asset_path: str, request: Request) -> Response:
        try:
            opened = runtime.pyodide.open_asset(asset_path)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        if opened is None:
            raise HTTPException(404, detail="Offline Python runner (Pyodide) is not installed or asset not found.")
        file_obj, size_bytes, media_type, etag = opened
        hdrs = {"ETag": etag, "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"}
        if (request.headers.get("if-none-match") or "").strip() == etag:
            file_obj.close()
            return Response(status_code=304, headers=hdrs)

        def _stream():
            try:
                while chunk := file_obj.read(65536):
                    yield chunk
            finally:
                file_obj.close()

        return StreamingResponse(_stream(), media_type=media_type, headers={**hdrs, "Content-Length": str(size_bytes)})

    @router.get("/api/tts/status")
    async def get_tts_status() -> dict[str, Any]:
        if runtime.tts._cached_macos_voices is None:
            await asyncio.to_thread(runtime.tts.list_macos_voices)
        return runtime.tts.status_dict()

    async def _tts_invoke(body: TTSSpeakRequest, method: Any, *, release_on_ok: bool) -> Any:
        if not (body.text or "").strip():
            raise HTTPException(400, detail="Text to speak cannot be empty.")
        await _acquire_sem(runtime._tts_sem, "Local voice synthesis is busy — try again in a moment.")
        try:
            res = await method(body.text, voice=body.voice, rate=body.rate, engine=body.engine)
        except ValueError as exc:
            runtime._tts_sem.release()
            raise HTTPException(400, detail=str(exc)) from exc
        except RuntimeError as exc:
            runtime._tts_sem.release()
            raise HTTPException(503, detail=str(exc)) from exc
        except BaseException:
            runtime._tts_sem.release()
            raise
        if release_on_ok:
            runtime._tts_sem.release()
        return res

    @router.post("/api/tts/speak")
    async def synthesize_tts(body: TTSSpeakRequest) -> Response:
        wav_bytes, engine = await _tts_invoke(body, runtime.tts.synthesize_wav, release_on_ok=True)
        return Response(content=wav_bytes, media_type="audio/wav", headers={"X-TTS-Engine": engine, "Cache-Control": "no-store"})

    @router.post("/api/tts/stream")
    async def stream_tts(body: TTSSpeakRequest) -> StreamingResponse:
        engine, sample_rate, chunk_iter = await _tts_invoke(body, runtime.tts.open_pcm_stream, release_on_ok=False)
        cleaned = False

        async def _cleanup() -> None:
            nonlocal cleaned
            if cleaned:
                return
            cleaned = True
            try:
                with suppress(BaseException):
                    if callable(close_fn := getattr(chunk_iter, "close", None)):
                        close_fn()
                    elif callable(aclose := getattr(chunk_iter, "aclose", None)):
                        await aclose()
            finally:
                runtime._tts_sem.release()

        async def _gen():
            try:
                async for chunk in chunk_iter:
                    if chunk:
                        yield chunk
            finally:
                await _cleanup()

        class _GuardedStream(StreamingResponse):
            async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    await _cleanup()

        return _GuardedStream(
            _gen(), media_type="application/octet-stream",
            headers={"X-TTS-Engine": engine, "X-TTS-Sample-Rate": str(sample_rate), "X-TTS-Channels": "1",
                     "X-TTS-Sample-Format": "pcm_s16le", "Cache-Control": "no-store"},
        )

    @router.post("/api/asr/check")
    async def check_local_speech(mode: Literal["remote_meet", "in_person"]) -> dict[str, Any]:
        if runtime.is_capturing or not runtime.speech_status()["offline_ready"][mode]:
            raise HTTPException(409, detail="Wait for speech setup to finish and stop recording before checking.")
        await _acquire_sem(runtime._asr_http_sem, "Transcription is busy. Try again shortly.")
        try:
            def run_check() -> None:
                clip = np.zeros(SAMPLE_RATE, dtype=np.float32)
                ChannelVADSegmenter(runtime.vad_runtime).push_float32(clip[:FRAME_SAMPLES])
                runtime.asr.transcribe_pcm(clip)
                if mode == "in_person" and runtime.active_session.config.auto_diarize:
                    runtime.voice_embedder.embed_one(clip)
            await asyncio.to_thread(run_check)
            return {"ok": True, "mode": mode}
        except Exception as exc:
            raise HTTPException(503, detail="Local speech check failed. Check installed speech packs and restart Mockery.") from exc
        finally:
            runtime._asr_http_sem.release()

    @router.post("/api/asr/transcribe")
    async def transcribe_local_audio(request: Request) -> dict[str, Any]:
        await _acquire_sem(runtime._asr_http_sem, "Local transcription is already running — wait for the previous clip to finish.")
        try:
            chunks, total = [], 0
            async for chunk in request.stream():
                if chunk:
                    total += len(chunk)
                    if total > MAX_ASR_AUDIO_BYTES:
                        raise HTTPException(413, detail="Audio upload exceeds 4 MB limit.")
                    chunks.append(chunk)
            if not (raw := b"".join(chunks)):
                raise HTTPException(400, detail="Audio payload is empty.")
            try:
                pcm = await asyncio.to_thread(decode_audio_fn, raw, request.headers.get("content-type", ""))
            except ValueError as exc:
                raise HTTPException(400, detail=str(exc)) from exc
            try:
                res = await asyncio.to_thread(runtime.asr.transcribe_pcm, pcm)
            except Exception as exc:
                raise HTTPException(503, detail=f"Local speech transcription unavailable: {exc}") from exc
            return {"text": res.text, "inference_ms": round(res.inference_ms, 1), "audio_duration_ms": round(res.audio_duration_ms, 1)}
        finally:
            runtime._asr_http_sem.release()

    return router
