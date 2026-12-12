from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from .models import CaptureMode, SpeakerRole
from .vad import ChannelVADSegmenter, SileroVADRuntime, VADEvent

CHANNEL_INTERVIEWER, CHANNEL_CANDIDATE, CHANNEL_ROOM_MIC = 0x01, 0x02, 0x03
WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass
class SegmentedSpeech:
    utterance_id: str
    rev: int
    kind: Literal["partial", "final"]
    speaker: SpeakerRole
    audio: np.ndarray
    start_ms: int
    end_ms: int


class SpeakerDiarizer(Protocol):
    def identify_speaker(self, audio: np.ndarray, start_ms: int, end_ms: int) -> SpeakerRole: ...


class ToggleSpeakerDiarizer:
    def __init__(self, initial_speaker: SpeakerRole = "interviewer") -> None:
        self.active_speaker: SpeakerRole = initial_speaker

    def set_speaker(self, speaker: SpeakerRole) -> None:
        self.active_speaker = speaker

    def identify_speaker(self, audio: np.ndarray, start_ms: int, end_ms: int) -> SpeakerRole:
        return self.active_speaker


class CrossChannelBleedFilter:
    def __init__(self, window_ms: int = 12000) -> None:
        self.window_ms, self._recent_candidate = window_ms, deque[tuple[int, int, set[str]]]()

    def record_candidate_text(self, start_ms: int, end_ms: int, text: str) -> None:
        if tokens := set(WORD_RE.findall(text.lower())):
            self._recent_candidate.append((start_ms, end_ms, tokens))
            while self._recent_candidate and self._recent_candidate[0][1] < end_ms - self.window_ms:
                self._recent_candidate.popleft()

    def is_echo_bleed(self, start_ms: int, end_ms: int, mic_text: str) -> bool:
        if len(toks := WORD_RE.findall(mic_text.lower())) < 3:
            return False
        mic_set = set(toks)
        for cs, ce, tokens in self._recent_candidate:
            overlap = min(end_ms, ce) - max(start_ms, cs)
            if overlap <= 0:
                if len(toks) <= 6 or mic_text.rstrip().endswith(("?", "？", "؟")):
                    continue
                if overlap < -500 or mic_set != tokens:
                    continue
            if len(mic_set & tokens) / len(mic_set) >= 0.70:
                return True
        return False


class SessionAudioRouter:
    def __init__(
        self, vad_runtime: SileroVADRuntime, mode: CaptureMode = "remote_meet",
        diarizer: SpeakerDiarizer | None = None, initial_offset_ms: int = 0,
    ) -> None:
        self.mode, self._toggle_diarizer, self.bleed_filter = mode, ToggleSpeakerDiarizer(), CrossChannelBleedFilter()
        self._diarizer: SpeakerDiarizer = diarizer or self._toggle_diarizer
        specs = ((CHANNEL_INTERVIEWER, "interviewer"), (CHANNEL_CANDIDATE, "candidate"), (CHANNEL_ROOM_MIC, None))
        self._channels: dict[int, tuple[ChannelVADSegmenter, SpeakerRole | None]] = {
            ch: (ChannelVADSegmenter(vad_runtime, initial_offset_ms=initial_offset_ms), role) for ch, role in specs
        }

    def set_manual_speaker(self, speaker: SpeakerRole) -> list[SegmentedSpeech]:
        prev = self._toggle_diarizer.active_speaker
        ev = self._channels[CHANNEL_ROOM_MIC][0].flush() if speaker != prev else None
        self._toggle_diarizer.set_speaker(speaker)
        return self._route([ev], prev, "final") if ev is not None else []

    @property
    def manual_speaker(self) -> SpeakerRole:
        return self._toggle_diarizer.active_speaker

    def _route(
        self, events: list[VADEvent], role: SpeakerRole | None, kind: Literal["partial", "final"] | None = None
    ) -> list[SegmentedSpeech]:
        return [
            SegmentedSpeech(
                e.utterance_id, e.rev, kind or e.kind,
                role or self._diarizer.identify_speaker(e.audio, e.start_ms, e.end_ms), e.audio, e.start_ms, e.end_ms,
            )
            for e in events
        ]

    def ingest_binary_frame(self, payload: bytes) -> list[SegmentedSpeech]:
        if len(payload) < 3 or (target := self._channels.get(payload[0])) is None:
            return []
        seg, role = target
        return self._route(seg.push_pcm_int16(payload[1 : len(payload) - ((len(payload) - 1) & 1)]), role)

    def flush_all(self) -> list[SegmentedSpeech]:
        flushed = [
            sp for seg, role in self._channels.values()
            if (ev := seg.flush()) is not None for sp in self._route([ev], role, "final")
        ]
        return sorted(flushed, key=lambda s: s.start_ms)
