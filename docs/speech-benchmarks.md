# Speech performance and model choice

Mockery uses English Parakeet v2 by default. Choose v3 for multilingual interviews. Fluid Speech Pro merits a follow-up for degraded call recordings. It improved simulated-call accuracy, but the tested implementation only decoded completed clips. It has no validated live draft path in Mockery.

## Completed clips on an M5 Max

The benchmark used MLX Metal on an Apple M5 Max with 128 GiB RAM, macOS 26.5.1 and Python 3.12.16. The synthetic set contained 32 English prompts, each rendered clean, with noise and through simulated call degradation. Each condition had 567 reference words. The 864 sequential timed decodes covered three passes over all 96 clips with each model. Each model produced identical text on all three passes.

| Model | Word error rate | Clean | Noise | Call | Median | p95 | Peak MLX memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parakeet v2 | 6.23% | 1.41% | 1.59% | 15.70% | 23.43 ms | 29.92 ms | 884.8 MiB |
| Parakeet v3 | 7.29% | 1.94% | 2.12% | 17.81% | 26.92 ms | 30.66 ms | 902.3 MiB |
| Fluid Speech Pro | 5.47% | 1.76% | 1.76% | 12.87% | 44.09 ms | 49.20 ms | 1,016.3 MiB |

Fluid made 16 fewer errors on simulated calls than v2, and three more across clean and noisy audio combined. The small sample and synthetic voices limit how confidently these figures predict performance in real meetings. A decision to offer Fluid for recorded calls should include a held-out evaluation of technical vocabulary and long turns, distribution terms, and an implementation test of partial and final decoding.

The Mac regenerated the audio from the same recipe. Its waveform hash differed and the total duration was 585.881 seconds versus 586.001 seconds for the original set. The table compares models on the same Mac audio. Peak MLX memory measures runtime allocation. The v2 and v3 weight files downloaded before quantization are about 2.47 GB and 2.51 GB respectively.

## First draft scheduling

The local replay used the original 96 synthetic WAVs, the cached Silero model, two interleaved channels and 100 ms packets. Time starts at the first speech frame detected by Silero and ends at the packet boundary that releases the first draft for recognition. The table uses audio time. It excludes inference, WebSocket delivery and browser rendering.

| First draft target | Later interval | Median wait | p95 wait | Draft requests |
|---:|---:|---:|---:|---:|
| 1,250 ms | 1,250 ms | 1,344 ms | 1,376 ms | 371 |
| **750 ms** | **1,250 ms** | **818 ms** | **848 ms** | **395** |
| 500 ms | 1,250 ms | 544 ms | 580 ms | 421 |
| 750 ms | 750 ms | 818 ms | 848 ms | 641 |
| 500 ms | 500 ms | 544 ms | 580 ms | 996 |

The selected cadence saved 526 ms at the median and increased scheduled draft requests by 6.5%. The 500 ms setting provides less speech context and needs a first-draft accuracy check. All five schedules produced 96 identical final audio segments and timings. The median delay from the last detected voice frame to final release was 718 ms. A wall-clock replay of two clean clips confirmed that the selected schedule advanced their median release by 500 ms.

Run with synthetic mono 16-bit PCM WAVs at 16 kHz. The optional wall-clock mode takes roughly five times the duration of the longer clip per pair.

```bash
uv run python scripts/bench_captions.py path/to/synthetic/*.wav
uv run python scripts/bench_captions.py --realtime path/to/synthetic/00_clean.wav path/to/synthetic/01_clean.wav
```

For the next Mac measurement, record time to the first nonempty rendered draft, corrections, final queue age, dropped frames and battery impact under concurrent speech. The replay only measures when Mockery schedules recognition.

## WebSocket payload

On a Linux CPU, a synthetic 600-utterance, 30-card session serialized to roughly 289 KB in the default format and 150 KB in the browser's compact format, a 48% reduction before transport compression. Construction and JSON encoding took a few milliseconds in both formats. Run-to-run variability makes the timing difference inconclusive. The fixture in `tests/test_live_speech.py` checks the size reduction and compatibility. HTTP clients and WebSocket clients without `?compact=1` still receive fully resolved cards.
