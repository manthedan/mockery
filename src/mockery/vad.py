from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from .models import short_id
from .state_machines import VAD_TURN_TRANSITIONS, VADTurnState

SAMPLE_RATE, FRAME_SAMPLES, CONTEXT_SAMPLES, FRAME_MS = 16000, 512, 64, 32
_EMPTY_F32 = np.empty(0, dtype=np.float32)


@dataclass
class VADEvent:
    utterance_id: str
    rev: int
    kind: Literal["partial", "final"]
    audio: np.ndarray
    start_ms: int
    end_ms: int


class SileroVADRuntime:
    def __init__(
        self, repo_id: str = "onnx-community/silero-vad", filename: str = "onnx/model.onnx", *, eager: bool = False
    ) -> None:
        self._repo_id, self._filename, self._lock = repo_id, filename, threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._error, self._sr = None, np.array(SAMPLE_RATE, dtype=np.int64)
        if eager:
            self.ensure_loaded()

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    @property
    def error_message(self) -> str | None:
        return self._error

    def status_dict(self) -> dict[str, object]:
        return {"ready": self._session is not None, "error": self._error}

    def ensure_loaded(self) -> ort.InferenceSession:
        with self._lock:
            if self._session is None:
                try:
                    try:
                        path = hf_hub_download(repo_id=self._repo_id, filename=self._filename, local_files_only=True)
                    except Exception:
                        path = hf_hub_download(repo_id=self._repo_id, filename=self._filename)
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
                    sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
                    self._session, self._error = sess, None
                except Exception as exc:
                    self._error = str(exc)
                    raise
            return self._session

    def step(self, frame_with_context: np.ndarray, state: np.ndarray) -> tuple[float, np.ndarray]:
        sess = self._session or self.ensure_loaded()
        out, nxt = sess.run(None, {"input": frame_with_context, "state": state, "sr": self._sr})
        return float(out[0, 0]), nxt


class ChannelVADSegmenter:
    def __init__(
        self, runtime: SileroVADRuntime, *, speech_threshold: float = 0.50, silence_threshold: float = 0.35,
        pre_roll_frames: int = 10, min_speech_ms: int = 280, min_silence_ms: int = 700,
        partial_interval_ms: int = 1250, first_partial_ms: int = 750, soft_segment_ms: int = 14000, soft_silence_ms: int = 280,
        max_segment_ms: int = 24000, initial_offset_ms: int = 0,
    ) -> None:
        f = FRAME_MS
        self._rt, self.speech_threshold, self.silence_threshold = runtime, speech_threshold, silence_threshold
        self.min_speech_frames, self.min_silence_frames = max(1, min_speech_ms // f), max(1, min_silence_ms // f)
        self.soft_silence_frames, self.soft_segment_frames = max(1, soft_silence_ms // f), max(50, soft_segment_ms // f)
        self.partial_interval_frames = max(8, partial_interval_ms // f)
        self.first_partial_frames = min(self.partial_interval_frames, max(8, first_partial_ms // f))
        self.max_segment_frames = max(100, max_segment_ms // f)
        self._onnx_state = np.zeros((2, 1, 128), np.float32)
        self._frame_inp = np.zeros((1, CONTEXT_SAMPLES + FRAME_SAMPLES), np.float32)
        self._pending, self._pre_roll = _EMPTY_F32, deque(maxlen=max(0, pre_roll_frames))
        self._turn_state, self._total_frames = VADTurnState.SILENCE, max(0, initial_offset_ms // f)
        self._reset_turn()

    @property
    def state(self) -> VADTurnState:
        return self._turn_state

    def _reset_turn(self, utt_id: str = "", onset_idx: int = 0) -> None:
        self._active_utt_id, self._seg_frames = utt_id, (list(self._pre_roll) if utt_id else [])
        self._speech_frames, self._active_rev, self._trailing_silence, self._since_partial = 1 if utt_id else 0, 0, 0, 0
        self._start_frame = max(0, onset_idx - len(self._seg_frames) + 1) if utt_id else 0
        if utt_id:
            self._pre_roll.clear()

    def _transition(self, target: VADTurnState) -> None:
        if target != self._turn_state and target not in VAD_TURN_TRANSITIONS[self._turn_state]:
            raise RuntimeError(f"Illegal VADTurnState transition: {self._turn_state} -> {target}")
        self._turn_state = target

    def push_pcm_int16(self, pcm_bytes: bytes) -> list[VADEvent]:
        return self.push_float32(np.frombuffer(pcm_bytes, np.int16).astype(np.float32) / np.float32(32768.0))

    def push_float32(self, samples: np.ndarray) -> list[VADEvent]:
        arr = samples.astype(np.float32, copy=False)
        buf = np.concatenate([self._pending, arr]) if self._pending.size else arr
        n, fs = buf.size // FRAME_SAMPLES, FRAME_SAMPLES
        self._pending = buf[n * fs :].copy() if n * fs < buf.size else _EMPTY_F32
        return [ev for i in range(n) if (ev := self._process_frame(buf[i * fs : (i + 1) * fs]))]

    def _process_frame(self, frame: np.ndarray) -> VADEvent | None:
        self._frame_inp[0, CONTEXT_SAMPLES:] = frame
        prob, self._onnx_state = self._rt.step(self._frame_inp, self._onnx_state)
        self._frame_inp[0, :CONTEXT_SAMPLES] = frame[-CONTEXT_SAMPLES:]
        idx, self._total_frames = self._total_frames, self._total_frames + 1
        if self._turn_state == VADTurnState.SILENCE:
            self._pre_roll.append(frame.copy())
            if prob >= self.speech_threshold:
                self._transition(VADTurnState.ONSET)
                self._reset_turn(short_id("utt"), idx)
                if self._speech_frames >= self.min_speech_frames:
                    self._transition(VADTurnState.SPEAKING)
            return None
        self._seg_frames.append(frame.copy())
        self._since_partial += 1
        if prob >= self.silence_threshold:
            self._speech_frames, self._trailing_silence = self._speech_frames + 1, 0
            if self._speech_frames >= self.min_speech_frames:
                self._transition(VADTurnState.SPEAKING)
        else:
            self._trailing_silence += 1
            self._transition(VADTurnState.TRAILING_PAUSE)
        seg_n, sil = len(self._seg_frames), self._trailing_silence
        soft_hit = seg_n >= self.soft_segment_frames and sil >= self.soft_silence_frames
        if sil >= self.min_silence_frames or seg_n >= self.max_segment_frames or soft_hit:
            return self._finalize(idx + 1)
        interval = self.partial_interval_frames if self._active_rev else self.first_partial_frames
        if self._turn_state == VADTurnState.SPEAKING and self._since_partial >= interval:
            self._since_partial, self._active_rev = 0, self._active_rev + 1
            return VADEvent(
                self._active_utt_id, self._active_rev, "partial", np.concatenate(self._seg_frames),
                self._start_frame * FRAME_MS, (idx + 1) * FRAME_MS,
            )
        return None

    def flush(self) -> VADEvent | None:
        return None if self._turn_state == VADTurnState.SILENCE else self._finalize(self._total_frames)

    def _finalize(self, end_frame: int) -> VADEvent | None:
        frames, speech, utt_id, rev = self._seg_frames, self._speech_frames, self._active_utt_id, self._active_rev + 1
        start_ms = self._start_frame * FRAME_MS
        self._transition(VADTurnState.SILENCE)
        self._reset_turn()
        if speech < self.min_speech_frames or not frames:
            return None
        audio = np.concatenate(frames)
        ev = VADEvent(utt_id, rev, "final", audio, start_ms, end_frame * FRAME_MS)
        return ev if float(np.dot(audio, audio)) >= 1e-8 * audio.size else None
