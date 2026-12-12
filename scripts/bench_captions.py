"""Replay pairs of synthetic 16 kHz WAVs through the live VAD in 100 ms packets.

This measures draft scheduling, excluding ASR inference, transport and rendering.
"""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np

from mockery.vad import FRAME_MS, SAMPLE_RATE, ChannelVADSegmenter, SileroVADRuntime

PACKET_MS = 100
PACKET_BYTES = SAMPLE_RATE * 2 * PACKET_MS // 1000


class Meter:
    def __init__(self, runtime):
        self.runtime = runtime
        self.frame = self.last_voice = 0
        self.onset = None

    def step(self, audio, state):
        prob, nxt = self.runtime.step(audio, state)
        if self.onset is None and prob >= 0.50:
            self.onset = self.frame * FRAME_MS
        self.frame += 1
        if prob >= 0.35:
            self.last_voice = self.frame * FRAME_MS
        return prob, nxt


def read_clip(path):
    with wave.open(str(path)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"Expected mono PCM16 at 16 kHz for {path}")
        return f.readframes(f.getnframes()) + bytes(PACKET_BYTES * 10)


def replay(runtime, paths, first, interval, realtime):
    delays, tails, finals, drafts = [], [], [], 0
    for i in range(0, len(paths), 2):
        channels = []
        for path in paths[i:i + 2]:
            meter = Meter(runtime)
            segmenter = ChannelVADSegmenter(meter, partial_interval_ms=interval, first_partial_ms=first)
            channels.append((meter, segmenter, read_clip(path)))
        start = time.monotonic()
        for offset in range(0, max(len(c[2]) for c in channels), PACKET_BYTES):
            packet_end = (offset // PACKET_BYTES + 1) * PACKET_MS
            if realtime:
                time.sleep(max(0, start + packet_end / 1000 - time.monotonic()))
            for meter, segmenter, clip in channels:
                for event in segmenter.push_pcm_int16(clip[offset:offset + PACKET_BYTES]):
                    if event.kind == "partial":
                        drafts += 1
                        if event.rev == 1:
                            delays.append(packet_end - meter.onset)
                    else:
                        tails.append(packet_end - meter.last_voice)
                        finals.append((i, event.start_ms, event.end_ms, hashlib.sha256(event.audio).hexdigest()))
                        meter.onset = None
                if segmenter.state.value == "silence":
                    meter.onset = None
    print(json.dumps({
        "first_ms": first, "interval_ms": interval, "drafts": drafts, "segments_with_draft": len(delays),
        "finals": len(finals), "first_p50_p95_ms": np.percentile(delays, [50, 95]).tolist() if delays else [],
        "tail_p50_p95_ms": np.percentile(tails, [50, 95]).tolist() if tails else [],
    }))
    return finals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    runtime = SileroVADRuntime(eager=True)
    baseline = replay(runtime, args.clips, 1250, 1250, args.realtime)
    if not baseline:
        raise ValueError("No speech detected")
    for first, interval in [(750, 1250), (500, 1250), (750, 750), (500, 500)]:
        if replay(runtime, args.clips, first, interval, args.realtime) != baseline:
            raise RuntimeError("Final audio changed")


if __name__ == "__main__":
    main()
