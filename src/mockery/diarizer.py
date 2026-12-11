from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import SpeakerRole

logger = logging.getLogger("mockery.diarizer")
SAMPLE_RATE = 16000
DEFAULT_WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
DEFAULT_WESPEAKER_FILE = "voxceleb_resnet34_LM.onnx"
_FBANK_FRAME_LEN, _FBANK_FRAME_SHIFT = 400, 160
_HAMMING_WIN_400 = np.hamming(400).astype(np.float32)[None, :]
_FBANK_EPS = np.float32(np.finfo(np.float32).eps)


@dataclass
class DiarizedSubSegment:
    speaker: SpeakerRole
    audio: np.ndarray
    start_ms: int
    end_ms: int
    confidence: float
    embedding: np.ndarray | None = None


def _flip(role: SpeakerRole) -> SpeakerRole:
    return "candidate" if role == "interviewer" else "interviewer"


def _build_kaldi_mel_filterbank(
    *, sr: int = SAMPLE_RATE, n_fft: int = 512, n_mels: int = 80, low_freq: float = 20.0, high_freq: float = 8000.0
) -> np.ndarray:
    mels = np.linspace(1127.0 * np.log(1.0 + low_freq / 700.0), 1127.0 * np.log(1.0 + high_freq / 700.0), n_mels + 2)
    fm = (1127.0 * np.log(1.0 + np.linspace(0.0, sr / 2.0, n_fft // 2 + 1) / 700.0))[:, None]
    up = (fm - mels[:-2]) / np.maximum(1e-6, mels[1:-1] - mels[:-2])
    down = (mels[2:] - fm) / np.maximum(1e-6, mels[2:] - mels[1:-1])
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


_MEL_FB_80 = _build_kaldi_mel_filterbank()


def _extract_kaldi_fbank80_raw(audio_f32: np.ndarray) -> np.ndarray:
    sig = np.asarray(audio_f32, np.float32)
    sig = sig.mean(axis=-1) if sig.ndim > 1 else sig
    sig = np.pad(sig, (0, _FBANK_FRAME_LEN - len(sig))) if len(sig) < _FBANK_FRAME_LEN else sig
    frames = np.lib.stride_tricks.sliding_window_view(sig, _FBANK_FRAME_LEN)[::_FBANK_FRAME_SHIFT] * np.float32(32768.0)
    frames -= frames.mean(axis=1, keepdims=True)
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * np.float32(0.03)
    np.subtract(frames[:, 1:], frames[:, :-1] * np.float32(0.97), out=pre[:, 1:])
    spec = np.fft.rfft(pre * _HAMMING_WIN_400, n=512, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    return np.log(np.maximum(power @ _MEL_FB_80, _FBANK_EPS)).astype(np.float32)


def extract_kaldi_fbank80(audio_f32: np.ndarray) -> np.ndarray:
    feats = _extract_kaldi_fbank80_raw(audio_f32)
    return feats - feats.mean(axis=0, keepdims=True)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm if norm >= 1e-8 else vec).astype(np.float32)


class WeSpeakerEmbedder:
    """Local ONNX WeSpeaker ResNet34-LM voice embedding extractor (256-d L2-normalized vectors)."""

    def __init__(self, repo_id: str = DEFAULT_WESPEAKER_REPO, filename: str = DEFAULT_WESPEAKER_FILE) -> None:
        self.repo_id, self.filename, self._session, self._active_provider = repo_id, filename, None, "unloaded"
        self._load_lock, self._infer_lock = threading.Lock(), threading.Lock()
        self._loading, self._error, self.last_inference_ms = False, None, 0.0

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    @property
    def error(self) -> str | None:
        return self._error

    def start_background_load(self) -> None:
        if self._session is not None or self._loading:
            return
        self._loading = True
        def _worker() -> None:
            try:
                self.ensure_loaded()
            except Exception as exc:
                self._error = str(exc)
                logger.warning("WeSpeaker background load failed: %s", exc)
            finally:
                self._loading = False
        threading.Thread(target=_worker, daemon=True, name="wespeaker-loader").start()

    def ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._load_lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            t0 = time.perf_counter()
            try:
                path = hf_hub_download(self.repo_id, self.filename, local_files_only=True)
            except Exception:
                path = hf_hub_download(self.repo_id, self.filename)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads, opts.inter_op_num_threads, opts.log_severity_level = 4, 1, 3
            ov = os.getenv("WESPEAKER_PROVIDERS", "").strip()
            has_cm = "CoreMLExecutionProvider" in set(ort.get_available_providers())
            provs = (
                [p.strip() for p in ov.split(",") if p.strip()] if ov
                else (["CoreMLExecutionProvider", "CPUExecutionProvider"] if has_cm else ["CPUExecutionProvider"])
            )
            try:
                sess = ort.InferenceSession(path, sess_options=opts, providers=provs)
            except Exception as exc:
                if provs == ["CPUExecutionProvider"]:
                    raise
                logger.warning("WeSpeaker CoreML init failed (%s); falling back to CPUExecutionProvider", exc)
                sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
            self._session, self._error = sess, None
            self._active_provider = (sess.get_providers() or ["CPUExecutionProvider"])[0]
            ms = (time.perf_counter() - t0) * 1000.0
            logger.info("Loaded WeSpeaker ONNX (%s, provider=%s) in %.0fms", self.filename, self._active_provider, ms)

    def embed_one(self, audio_f32: np.ndarray) -> np.ndarray:
        return self.embed_batch([audio_f32])[0]

    def _run_batch_feats(self, batch: np.ndarray) -> np.ndarray:
        assert self._session is not None
        t0 = time.perf_counter()
        with self._infer_lock:
            embs = self._session.run(["embs"], {"feats": batch})[0]
        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return (embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    def embed_sliding_windows(self, audio_f32: np.ndarray, starts: list[int], win_n: int) -> np.ndarray:
        if not starts:
            return np.zeros((0, 256), np.float32)
        self.ensure_loaded()
        wf = 1 + (max(win_n, _FBANK_FRAME_LEN) - _FBANK_FRAME_LEN) // _FBANK_FRAME_SHIFT
        raw, batch = _extract_kaldi_fbank80_raw(audio_f32), np.empty((len(starts), wf, 80), np.float32)
        for i, st in enumerate(starts):
            f0 = st // _FBANK_FRAME_SHIFT
            w = raw[f0 : f0 + wf] if st % _FBANK_FRAME_SHIFT == 0 and f0 + wf <= raw.shape[0] else None
            batch[i] = (
                w - w.mean(axis=0, keepdims=True) if w is not None else extract_kaldi_fbank80(audio_f32[st : st + win_n])
            )
        return self._run_batch_feats(batch)

    def embed_batch(self, chunks: list[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.zeros((0, 256), np.float32)
        self.ensure_loaded()
        feats = [extract_kaldi_fbank80(c) for c in chunks]
        batch = np.zeros((len(feats), max(f.shape[0] for f in feats), 80), np.float32)
        for i, f in enumerate(feats):
            batch[i, : f.shape[0], :] = f
        return self._run_batch_feats(batch)

    def status_dict(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready, "loading": self._loading, "model": self.repo_id,
            "provider": self._active_provider, "last_inference_ms": self.last_inference_ms, "error": self._error,
        }


def _active_speech_sec(audio_f32: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    arr = np.asarray(audio_f32, np.float32)
    if arr.size == 0 or (rms_all := float(np.sqrt(np.mean(arr * arr) + 1e-12))) < 0.003:
        return 0.0
    fn = int(0.02 * sr)
    if (nf := len(arr) // fn) <= 0:
        return len(arr) / float(sr) if rms_all >= 0.005 else 0.0
    frms = np.sqrt(np.mean(arr[: nf * fn].reshape(nf, fn) ** 2, axis=1) + 1e-12)
    p90 = float(np.percentile(frms, 90))
    return 0.0 if p90 < 0.004 else float(np.sum(frms >= max(0.003, 0.20 * p90))) * 0.02


def _farthest_pair_kmeans2(embs: np.ndarray, *, iters: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    i0, i1 = divmod(int(np.argmin(embs @ embs.T)), len(embs))
    c0, c1, labels = embs[i0].copy(), embs[i1].copy(), np.zeros(len(embs), np.int32)
    for it in range(iters):
        nxt = ((embs @ c1) > (embs @ c0)).astype(np.int32)
        if it > 0 and np.array_equal(nxt, labels):
            break
        labels = nxt
        c0 = _l2_normalize(embs[labels == 0].mean(axis=0)) if np.any(labels == 0) else c0
        c1 = _l2_normalize(embs[labels == 1].mean(axis=0)) if np.any(labels == 1) else c1
    return labels, c0, c1, float(c0 @ c1)


def _smooth_runs(speakers: list[SpeakerRole]) -> list[tuple[SpeakerRole, int, int]]:
    sm = list(speakers)
    for k in range(1, len(sm) - 1):
        if sm[k] != sm[k - 1] and sm[k] != sm[k + 1]:
            sm[k] = sm[k - 1]
    runs, start = [], 0
    for k in range(1, len(sm)):
        if sm[k] != sm[start]:
            runs.append((sm[start], start, k - 1))
            start = k
    return [*runs, (sm[start], start, len(sm) - 1)]


class OnlineTwoSpeakerDiarizer:
    """Zero-enrollment online 2-speaker acoustic voice classifier + mid-segment handoff splitter."""

    def __init__(
        self, embedder: WeSpeakerEmbedder, *, new_speaker_sim_threshold: float = 0.34, switch_margin: float = 0.14,
        window_sec: float = 1.5, hop_sec: float = 0.6, min_split_segment_sec: float = 2.8,
        min_update_dur_sec: float = 1.0, min_window_voiced_sec: float = 0.55, min_seed_voiced_sec: float = 0.65,
    ) -> None:
        self.embedder, self._lock = embedder, threading.Lock()
        self.new_speaker_sim_threshold, self.switch_margin = new_speaker_sim_threshold, switch_margin
        self.window_sec, self.hop_sec = window_sec, hop_sec
        self.min_split_segment_sec, self.min_update_dur_sec = min_split_segment_sec, min_update_dur_sec
        self.min_window_voiced_sec, self.min_seed_voiced_sec = min_window_voiced_sec, min_seed_voiced_sec
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._centroids: dict[SpeakerRole, np.ndarray | None] = {"interviewer": None, "candidate": None}
            self._counts: dict[SpeakerRole, int] = {"interviewer": 0, "candidate": 0}
            self._last_speaker: SpeakerRole = "interviewer"
            self._first_speaker: SpeakerRole = "interviewer"
            self._manual_override = False
            self._voiced_samples: list[tuple[np.ndarray, float, SpeakerRole]] = []
            self._utt_history: dict[str, tuple[np.ndarray, float, SpeakerRole]] = {}

    @property
    def has_manual_override(self) -> bool:
        with self._lock:
            return self._manual_override

    def _enroll_locked(self, role: SpeakerRole, emb: np.ndarray, count: int = 1) -> None:
        self._centroids[role], self._counts[role] = emb, count

    def swap_roles(self, *, mark_manual: bool = False) -> bool:
        with self._lock:
            has_any = any(v is not None for v in self._centroids.values())
            self._centroids = {"interviewer": self._centroids["candidate"], "candidate": self._centroids["interviewer"]}
            self._counts = {"interviewer": self._counts["candidate"], "candidate": self._counts["interviewer"]}
            self._last_speaker, self._first_speaker = _flip(self._last_speaker), _flip(self._first_speaker)
            self._voiced_samples = [(e, v, _flip(s)) for e, v, s in self._voiced_samples]
            self._utt_history = {uid: (e, d, _flip(s)) for uid, (e, d, s) in self._utt_history.items()}
            self._manual_override = self._manual_override or mark_manual
            logger.info("Swapped diarizer speaker roles (manual=%s, counts=%s)", mark_manual, dict(self._counts))
            return has_any

    def status_dict(self) -> dict[str, Any]:
        from .state_machines import compute_allowed_diarizer_events, derive_diarizer_enrollment_state
        with self._lock:
            enrolled = [k for k, v in self._centroids.items() if v is not None]
            ci, cc = self._centroids["interviewer"], self._centroids["candidate"]
            sep = round(float(ci @ cc), 3) if ci is not None and cc is not None else None
            info = self.embedder.status_dict()
            state = derive_diarizer_enrollment_state(
                embedder_ready=bool(info.get("ready")), enrolled_count=len(enrolled),
                manual_override=self._manual_override,
            )
            allowed, blocked = compute_allowed_diarizer_events(state, has_utterance_history=bool(self._utt_history))
            return {
                **info, "enrolled_speakers": enrolled, "centroid_cosine_sim": sep,
                "manual_override": self._manual_override, "utterance_history_count": len(self._utt_history),
                "enrollment_state": state.value, "allowed_events": allowed, "blocked_reasons": blocked,
            }

    def classify_partial(self, audio_f32: np.ndarray, *, default_speaker: SpeakerRole = "interviewer") -> SpeakerRole:
        if not self.embedder.is_ready or len(audio_f32) < int(0.45 * SAMPLE_RATE):
            return default_speaker
        tail = audio_f32[-int(2.0 * SAMPLE_RATE) :]
        if _active_speech_sec(tail) < 0.35:
            with self._lock:
                return self._last_speaker
        try:
            emb = self.embedder.embed_one(tail)
        except Exception:
            return default_speaker
        with self._lock:
            return self._score_embedding_locked(emb, default_speaker=default_speaker, allow_seed=False)[0]

    def diarize_segment(
        self, audio_f32: np.ndarray, start_ms: int, end_ms: int, *, default_speaker: SpeakerRole = "interviewer"
    ) -> list[DiarizedSubSegment]:
        arr = np.asarray(audio_f32, np.float32)
        if arr.size == 0:
            return []
        dur_s, voiced_s = len(arr) / float(SAMPLE_RATE), _active_speech_sec(arr)
        is_short = dur_s < self.min_split_segment_sec
        if is_short:
            short_emb = self.embedder.embed_one(arr if len(arr) >= 4000 else np.pad(arr, (0, 4000 - len(arr))))
        else:
            win_n, hop_n = int(self.window_sec * SAMPLE_RATE), int(self.hop_sec * SAMPLE_RATE)
            starts = list(range(0, max(1, len(arr) - win_n + 1), hop_n))
            if len(arr) - (starts[-1] + win_n) > int(0.45 * SAMPLE_RATE):
                starts.append(len(arr) - win_n)
            win_active = [_active_speech_sec(arr[st : st + win_n]) for st in starts]
            win_embs = (
                self.embedder.embed_sliding_windows(arr, starts, win_n)
                if hasattr(self.embedder, "embed_sliding_windows")
                else self.embedder.embed_batch([arr[st : st + win_n] for st in starts])
            )
        with self._lock:
            if not self._voiced_samples and all(v is None for v in self._centroids.values()):
                self._first_speaker = default_speaker
            items: list[tuple[SpeakerRole, np.ndarray, int, int, float, np.ndarray, float, float]] = []
            if is_short:
                spk, conf = self._score_embedding_locked(
                    short_emb, default_speaker=default_speaker, allow_seed=(voiced_s >= self.min_seed_voiced_sec)
                )
                items.append((spk, arr, start_ms, end_ms, conf, short_emb, dur_s, voiced_s))
            else:
                win_spks, win_confs = self._label_window_sequence_locked(
                    win_embs, win_active, default_speaker=default_speaker
                )
                runs, splits = _smooth_runs(win_spks), [0]
                for r_i in range(len(runs) - 1):
                    lo = starts[runs[r_i][2]] + int(0.35 * win_n)
                    hi = min(len(arr) - 1, starts[runs[r_i + 1][1]] + int(0.65 * win_n))
                    if (b := self._find_energy_trough(arr, lo, hi)) - splits[-1] >= int(0.4 * SAMPLE_RATE):
                        splits.append(b)
                splits.append(len(arr))
                for idx in range(len(splits) - 1):
                    s0, s1 = splits[idx], splits[idx + 1]
                    if len(runs) > 1 and len(arr[s0:s1]) < int(0.25 * SAMPLE_RATE):
                        continue
                    sub_a = arr if len(runs) == 1 else arr[s0:s1]
                    run_spk, w_lo, w_hi = runs[min(idx, len(runs) - 1)]
                    rv = [wi for wi in range(w_lo, w_hi + 1) if win_active[wi] >= self.min_window_voiced_sec]
                    sub_emb = _l2_normalize((win_embs[rv] if rv else win_embs[w_lo : w_hi + 1]).mean(axis=0))
                    c_idx = rv if (len(runs) == 1 and rv) else range(w_lo, w_hi + 1)
                    sub_conf = float(np.mean([win_confs[i] for i in c_idx]))
                    t0_ms = start_ms + int(round(s0 / SAMPLE_RATE * 1000.0))
                    t1_est = start_ms + int(round(s1 / SAMPLE_RATE * 1000.0))
                    t1_ms = end_ms if len(runs) == 1 else (max(t0_ms, end_ms) if idx == len(splits) - 2 else t1_est)
                    d_s = dur_s if len(runs) == 1 else len(sub_a) / float(SAMPLE_RATE)
                    v_s = voiced_s if len(runs) == 1 else _active_speech_sec(sub_a)
                    items.append((run_spk, sub_a, t0_ms, t1_ms, sub_conf, sub_emb, d_s, v_s))
            out: list[DiarizedSubSegment] = []
            for spk, seg_a, t0_ms, t1_ms, conf, emb, d_s, v_s in items:
                self._commit_sample_locked(spk, emb, d_s, v_s, conf)
                out.append(DiarizedSubSegment(spk, seg_a, t0_ms, t1_ms, round(conf, 3), emb))
            self._maybe_recluster_history_locked()
            if out:
                self._last_speaker = out[-1].speaker
            summary = ",".join(f"{s.speaker}({(s.end_ms - s.start_ms) / 1000.0:.1f}s)" for s in out)
            logger.info(
                "Diarized %d..%dms (%.2fs, voiced=%.2fs) -> splits=%d (%s)",
                start_ms, end_ms, dur_s, voiced_s, len(out), summary,
            )
            return out

    def bind_utterance(self, utterance_id: str, sub: DiarizedSubSegment) -> None:
        if sub.embedding is None:
            return
        with self._lock:
            dur = max(0.1, (sub.end_ms - sub.start_ms) / 1000.0)
            self._utt_history[utterance_id] = (sub.embedding.copy(), dur, sub.speaker)
            if len(self._utt_history) > 250:
                self._utt_history.pop(next(iter(self._utt_history)), None)

    def record_manual_correction(self, utterance_id: str, new_speaker: SpeakerRole) -> bool:
        with self._lock:
            if (entry := self._utt_history.get(utterance_id)) is None:
                return False
            self._utt_history[utterance_id], self._manual_override = (entry[0], entry[1], new_speaker), True
            for role in ("interviewer", "candidate"):
                items = [(e, min(6.0, d)) for e, d, spk in self._utt_history.values() if spk == role and d >= 0.4]
                self._centroids[role] = _l2_normalize(sum(e * w for e, w in items)) if items else None
                self._counts[role] = len(items)
            return True

    def _single_known_locked(self) -> tuple[SpeakerRole, SpeakerRole, np.ndarray] | None:
        enrolled = [(r, v) for r, v in self._centroids.items() if v is not None]
        return (enrolled[0][0], _flip(enrolled[0][0]), enrolled[0][1]) if len(enrolled) == 1 else None

    def _score_embedding_locked(
        self, emb: np.ndarray, *, default_speaker: SpeakerRole, allow_seed: bool
    ) -> tuple[SpeakerRole, float]:
        ci, cc = self._centroids["interviewer"], self._centroids["candidate"]
        if ci is None and cc is None:
            if allow_seed:
                self._enroll_locked(default_speaker, emb.copy())
            return default_speaker, 1.0
        if single := self._single_known_locked():
            known, unknown, vec = single
            if (sim := float(emb @ vec)) < self.new_speaker_sim_threshold:
                if allow_seed:
                    self._enroll_locked(unknown, emb.copy())
                    return unknown, round(min(1.0, self.new_speaker_sim_threshold - sim + 0.5), 3)
                return self._last_speaker, 0.0
            return known, round(max(0.0, sim), 3)
        assert ci is not None and cc is not None
        si, sc = float(emb @ ci), float(emb @ cc)
        margin = abs(si - sc)
        chosen: SpeakerRole = (
            self._last_speaker if max(si, sc) < 0.25 or margin < 0.04 else ("interviewer" if si >= sc else "candidate")
        )
        return chosen, round(margin, 3)

    def _label_window_sequence_locked(
        self, win_embs: np.ndarray, win_active: list[float], *, default_speaker: SpeakerRole
    ) -> tuple[list[SpeakerRole], list[float]]:
        ci, cc, n_w = self._centroids["interviewer"], self._centroids["candidate"], len(win_embs)
        voiced = [i for i, a in enumerate(win_active) if a >= self.min_window_voiced_sec]
        if ci is None and cc is None:
            if len(voiced) <= 1:
                if voiced and win_active[voiced[0]] >= self.min_seed_voiced_sec:
                    self._enroll_locked(default_speaker, win_embs[voiced[0]].copy())
                return [default_speaker] * n_w, [1.0 if voiced else 0.5] * n_w
            labels, c0, c1, c_sim = _farthest_pair_kmeans2(win_embs[voiced])
            p0 = [voiced[k] for k, lbl in enumerate(labels) if lbl == 0]
            p1 = [voiced[k] for k, lbl in enumerate(labels) if lbl == 1]
            if p0 and p1 and min(p1) < min(p0):
                c0, c1, p0, p1 = c1, c0, p1, p0
            c0_ok = len(p0) >= 2 or (len(p0) == 1 and win_active[p0[0]] >= 0.85)
            if c0_ok and len(p1) >= 2 and c_sim < self.new_speaker_sim_threshold:
                self._enroll_locked(default_speaker, c0)
                self._enroll_locked(_flip(default_speaker), c1)
                return self._decode_hysteresis_locked(win_embs, win_active, voiced)
            dom = p0 if len(p0) >= len(p1) else p1
            self._enroll_locked(default_speaker, _l2_normalize(win_embs[dom].mean(axis=0)))
            return [default_speaker] * n_w, [1.0] * n_w
        if single := self._single_known_locked():
            known, unknown, vec = single
            sims = win_embs @ vec
            new_idx = [i for i in voiced if float(sims[i]) < self.new_speaker_sim_threshold]
            one_strong = (
                len(new_idx) == 1 and win_active[new_idx[0]] >= 0.85
                and float(sims[new_idx[0]]) < self.new_speaker_sim_threshold - 0.05
            )
            if len(new_idx) >= 2 or one_strong:
                self._enroll_locked(unknown, _l2_normalize(win_embs[new_idx].mean(axis=0)))
                return self._decode_hysteresis_locked(win_embs, win_active, voiced)
            return [known] * n_w, [max(0.0, float(s)) for s in sims]
        return self._decode_hysteresis_locked(win_embs, win_active, voiced)

    def _decode_hysteresis_locked(
        self, win_embs: np.ndarray, win_active: list[float], voiced: list[int]
    ) -> tuple[list[SpeakerRole], list[float]]:
        ci, cc = self._centroids["interviewer"], self._centroids["candidate"]
        assert ci is not None and cc is not None
        si, sc = (win_embs @ ci).tolist(), (win_embs @ cc).tolist()
        i0 = voiced[0] if voiced else 0
        cur: SpeakerRole = "interviewer" if si[i0] >= sc[i0] else "candidate"
        spks: list[SpeakerRole] = []
        for k, (fa, fb) in enumerate(zip(si, sc)):
            if win_active[k] >= self.min_window_voiced_sec * 0.8 and (
                (fb - fa if cur == "interviewer" else fa - fb) > self.switch_margin
            ):
                cur = _flip(cur)
            spks.append(cur)
        return spks, [abs(a - b) for a, b in zip(si, sc)]

    def _commit_sample_locked(
        self, speaker: SpeakerRole, emb: np.ndarray, dur_s: float, voiced_s: float, confidence: float
    ) -> None:
        if voiced_s < self.min_seed_voiced_sec:
            return
        if dur_s >= self.min_update_dur_sec:
            if (ex := self._centroids[speaker]) is None:
                self._enroll_locked(speaker, emb.copy())
            elif confidence >= 0.08:
                cnt, a = self._counts[speaker], (0.25 if self._counts[speaker] < 4 else 0.10)
                self._enroll_locked(speaker, _l2_normalize((1.0 - a) * ex + a * emb), cnt + 1)
        self._voiced_samples = [*self._voiced_samples[-39:], (emb.copy(), voiced_s, speaker)]

    def _maybe_recluster_history_locked(self) -> None:
        if self._manual_override or not (4 <= len(self._voiced_samples) <= 24):
            return
        roles: tuple[SpeakerRole, SpeakerRole] = ("interviewer", "candidate")
        by_role = {r: [e for e, _, s in self._voiced_samples if s == r] for r in roles}
        dur = {r: sum(v for _, v, s in self._voiced_samples if s == r) for r in roles}
        if not any((len(by_role[s]) <= 1 or dur[s] < 1.8) and len(by_role[b]) >= 4 for s, b in (roles, roles[::-1])):
            return
        crowded = "candidate" if len(by_role["candidate"]) >= len(by_role["interviewer"]) else "interviewer"
        c_mat = np.stack(by_role[crowded], axis=0)
        if float(np.min(c_mat @ c_mat.T)) >= self.new_speaker_sim_threshold:
            return
        labels, c0, c1, c_sim = _farthest_pair_kmeans2(np.stack([e for e, _, _ in self._voiced_samples], axis=0))
        n0, n1 = int(np.sum(labels == 0)), int(np.sum(labels == 1))
        if n0 < 2 or n1 < 2 or c_sim >= self.new_speaker_sim_threshold:
            return
        r0, r1 = (self._first_speaker, _flip(self._first_speaker))[
            :: 1 if int(np.argmax(labels == 0)) <= int(np.argmax(labels == 1)) else -1
        ]
        self._enroll_locked(r0, c0, n0)
        self._enroll_locked(r1, c1, n1)
        self._voiced_samples = [
            (e, v, r0 if int(lbl) == 0 else r1) for (e, v, _), lbl in zip(self._voiced_samples, labels)
        ]
        logger.info(
            "Diarizer self-healed lopsided centroids (%d samples, c_sim=%.3f, counts=%s)",
            len(self._voiced_samples), c_sim, dict(self._counts),
        )

    @staticmethod
    def _find_energy_trough(arr: np.ndarray, lo: int, hi: int) -> int:
        lo = max(0, min(lo, len(arr) - 1))
        hi = max(lo + 1, min(hi, len(arr)))
        win, step = int(0.04 * SAMPLE_RATE), int(0.02 * SAMPLE_RATE)
        if hi - lo <= win:
            return (lo + hi) // 2
        best = min(range(lo, hi - win + 1, step), key=lambda p: float(np.dot(arr[p : p + win], arr[p : p + win])))
        return best + win // 2
