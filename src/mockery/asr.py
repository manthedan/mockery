from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from parakeet_mlx import BaseParakeet, ParakeetTDT, from_pretrained, tokenizer
from parakeet_mlx.attention import RelPositionMultiHeadAttention
from parakeet_mlx.audio import get_logmel
from parakeet_mlx.cache import RotatingConformerCache
from parakeet_mlx.conformer import DwStridingSubsampling

from .downloads import DownloadProgress, filter_supported_kwargs, format_download_error, make_hf_progress_tqdm_class
from .models import DEFAULT_PARAKEET_MODEL, PARAKEET_CHECKPOINTS
from .state_machines import ASR_MODEL_TRANSITIONS, ASRModelState

logger = logging.getLogger(__name__)

PARAKEET_WEIGHT_BYTES = {"v2": 2_471_559_904, "v3": 2_508_288_736}
CONTROL_TOKEN_RE, WHITESPACE_RE = re.compile(r"<unk>|<pad>|<\|[^|>]*\|>"), re.compile(r"\s+")
DEFAULT_MLX_CACHE_LIMIT_MB, LONG_UTTERANCE_CACHE_CLEAR_SEC = 64, 10.0
STREAM_WARM_START_SEC, STREAM_CACHE_CAPACITY = 3.0, 512
STREAM_DROP_ENC_FRAMES, STREAM_HALO_ENC_FRAMES, MAX_ACTIVE_STREAMS = 12, 2, 3


@dataclass
class ASRTranscription:
    text: str
    inference_ms: float
    audio_duration_ms: float


def _f32(arr: mx.array) -> np.ndarray:
    return np.ascontiguousarray(np.array(arr.astype(mx.float32)))


def _bias_f32(mod: Any, size: int) -> np.ndarray:
    return _f32(mod.bias) if ("bias" in mod and mod.bias is not None) else np.zeros(size, np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _pad_pcm(pcm: np.ndarray, pad: int, *, right: bool = False) -> np.ndarray:
    return np.pad(pcm.astype(np.float32, copy=False), (pad, pad if right else 0))


def parakeet_snapshot_is_complete(snapshot_dir: Path) -> bool:
    try:
        if not snapshot_dir.is_dir():
            return False
        for name in ("config.json", "model.safetensors"):
            p = snapshot_dir / name
            if not (p.is_file() and p.stat().st_size > 0):
                return False
            with p.open("rb") as fh:
                if not fh.read(1):
                    return False
        return True
    except OSError:
        return False


class _FusedRelPositionMultiHeadAttention(nn.Module):
    def __init__(self, orig: RelPositionMultiHeadAttention) -> None:
        super().__init__()
        for attr in ("n_head", "head_dim", "scale", "pos_bias_u", "pos_bias_v", "linear_pos", "linear_out"):
            setattr(self, attr, getattr(orig, attr))
        d, qkv = self.n_head * self.head_dim, (orig.linear_q, orig.linear_k, orig.linear_v)
        hb = "bias" in orig.linear_q and orig.linear_q.bias is not None
        self.linear_qkv = nn.Linear(d, 3 * d, bias=hb)
        self.linear_qkv.weight = mx.concatenate([m.weight for m in qkv], axis=0)
        if hb:
            self.linear_qkv.bias = mx.concatenate([m.bias for m in qkv], axis=0)

    def __call__(
        self, q: mx.array, k: mx.array, v: mx.array, pos_emb: mx.array | None = None,
        mask: mx.array | None = None, cache: Any = None,
    ) -> mx.array:
        if pos_emb is None:
            raise ValueError("pos_emb is necessary!")
        q, k, v = mx.split(self.linear_qkv(q), 3, axis=-1)
        p = self.linear_pos(pos_emb)
        b, tq, tk, pl = q.shape[0], q.shape[1], k.shape[1], p.shape[1]
        p = mx.broadcast_to(p, (b, pl, p.shape[-1])) if p.shape[0] == 1 and b > 1 else p
        q = q.reshape(b, tq, self.n_head, self.head_dim)
        q_u, q_v = (q + self.pos_bias_u).transpose(0, 2, 1, 3), (q + self.pos_bias_v).transpose(0, 2, 1, 3)
        k, v, p = (
            x.reshape(b, s, self.n_head, self.head_dim).transpose(0, 2, 1, 3) for x, s in ((k, tk), (v, tk), (p, pl))
        )
        if cache is not None:
            k, v = cache.update_and_fetch_kv(k, v)
        bd = mx.matmul(q_v, p.swapaxes(-2, -1))
        bd = mx.pad(bd, [(0, 0)] * (bd.ndim - 1) + [(1, 0)]).reshape(b, self.n_head, pl + 1, tq)[:, :, 1:, :]
        bd = bd.reshape(b, self.n_head, tq, pl)[:, :, :, : k.shape[-2]] * self.scale
        bd = mx.where(mx.expand_dims(mask, 0), -mx.inf, bd) if mask is not None else bd
        o = mx.fast.scaled_dot_product_attention(q_u, k, v, scale=self.scale, mask=bd)
        return self.linear_out(o.transpose(0, 2, 1, 3).reshape(b, tq, -1))


def _optimize_parakeet_model(model: BaseParakeet) -> str:
    encoder = getattr(model, "encoder", None)
    for blk in getattr(encoder, "layers", None) or ():
        if (conv := getattr(blk, "conv", None)) is not None:
            for attr in ("pointwise_conv1", "pointwise_conv2"):
                if isinstance(ly := getattr(conv, attr, None), nn.Conv1d) and ly.weight.shape[1] == 1:
                    w, b = ly.weight[:, 0, :], (ly.bias if "bias" in ly else None)
                    lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
                    lin.weight = w
                    if b is not None:
                        lin.bias = b
                    setattr(conv, attr, lin)
            dw, bn = getattr(conv, "depthwise_conv", None), getattr(conv, "batch_norm", None)
            if isinstance(dw, nn.Conv1d) and isinstance(bn, nn.BatchNorm):
                bn.eval()
                inv_s = (bn.running_var.astype(mx.float32) + bn.eps) ** -0.5
                sc = bn.weight.astype(mx.float32) * inv_s if ("weight" in bn and bn.weight is not None) else inv_s
                sh = bn.bias.astype(mx.float32) if ("bias" in bn and bn.bias is not None) else mx.zeros_like(sc)
                ob = dw.bias.astype(mx.float32) if ("bias" in dw and dw.bias is not None) else mx.zeros_like(sc)
                dt = dw.weight.dtype
                dw.weight = (dw.weight.astype(mx.float32) * sc[:, None, None]).astype(dt)
                dw.bias = ((ob - bn.running_mean.astype(mx.float32)) * sc + sh).astype(dt)
                conv.batch_norm = nn.Identity()
        if type(attn := getattr(blk, "self_attn", None)) is RelPositionMultiHeadAttention:
            blk.self_attn = _FusedRelPositionMultiHeadAttention(attn)
    if quant := os.getenv("PARAKEET_QUANTIZE", "8").strip().lower() in ("8", "int8", "q8") and encoder is not None:
        nn.quantize(encoder, group_size=64, bits=8)
    mx.eval(model.parameters())
    return "enc-q8-fused" if quant else "bf16-fused"


_TDTDecodeState = NamedTuple("_TDTDecodeState", [
    ("h_list", list[np.ndarray]), ("c_list", list[np.ndarray]),
    ("pred_proj", np.ndarray), ("tokens", list[int]), ("step_offset", int),
])


class FastTDTGreedyDecoder:
    def __init__(self, model: ParakeetTDT) -> None:
        self.vocab: list[str] = list(model.vocabulary)
        self.blank_id, self.durations = len(self.vocab), tuple(int(d) for d in model.durations)
        self.max_symbols = int(model.max_symbols) if model.max_symbols is not None else 10
        dec = model.decoder
        self.hidden_size, self.embed_w = (hs := int(dec.pred_hidden)), _f32(dec.prediction["embed"].weight)
        self._wxh_layers = [
            (np.ascontiguousarray(np.hstack([wx := _f32(ly.Wx), _f32(ly.Wh)])), _bias_f32(ly, wx.shape[0]))
            for ly in dec.prediction["dec_rnn"].lstm
        ]
        self.n_layers = len(self._wxh_layers)
        self._pred_w, self._pred_b = (pw := _f32(model.joint.pred.weight)), _bias_f32(model.joint.pred, pw.shape[0])
        act, out_lin = model.joint.joint_net[0], model.joint.joint_net[2]
        acts = (
            (nn.ReLU, lambda x: np.maximum(x, 0.0, out=x)),
            (nn.Tanh, lambda x: np.tanh(x, out=x)),
            (nn.Sigmoid, lambda x: np.divide(1.0, 1.0 + np.exp(-x), out=x)),
        )
        self._act = next((fn for cls, fn in acts if isinstance(act, cls)), None)
        if self._act is None:
            raise ValueError(f"Unsupported TDT joint activation: {type(act)}")
        self._j_w, self._j_b = _f32(out_lin.weight), _bias_f32(out_lin, out_lin.weight.shape[0])
        self._zero_embed, self._xh_buf = np.zeros(hs, np.float32), np.empty(2 * hs, np.float32)
        self._gates_buf, self._pred_out_buf = np.empty(4 * hs, np.float32), np.empty(pw.shape[0], np.float32)
        self._joint_in_buf, self._logits_buf = (
            np.empty(self._j_w.shape[1], np.float32), np.empty(self._j_w.shape[0], np.float32),
        )

    @classmethod
    def try_build(cls, model: BaseParakeet) -> FastTDTGreedyDecoder | None:
        try:
            return cls(model) if isinstance(model, ParakeetTDT) else None
        except Exception as exc:
            logger.warning("FastTDTGreedyDecoder unavailable (%s); falling back to MLX decoder", exc)
            return None

    def _lstm_and_pred_step(self, token: int | None, h_list: list[np.ndarray], c_list: list[np.ndarray]) -> np.ndarray:
        hs, xh, gates = self.hidden_size, self._xh_buf, self._gates_buf
        x = self.embed_w[token] if token is not None else self._zero_embed
        for i, (wxh, bias) in enumerate(self._wxh_layers):
            xh[:hs], xh[hs:] = x, h_list[i]
            np.dot(wxh, xh, out=gates)
            gates += bias
            c_new = _sigmoid(gates[hs : 2 * hs]) * c_list[i] + _sigmoid(gates[:hs]) * np.tanh(gates[2 * hs : 3 * hs])
            h_list[i], c_list[i] = (x := _sigmoid(gates[3 * hs :]) * np.tanh(c_new)), c_new
        np.dot(self._pred_w, x, out=self._pred_out_buf)
        self._pred_out_buf += self._pred_b
        return self._pred_out_buf

    def decode_enc_proj(self, enc_proj_np: np.ndarray) -> str:
        tokens = self.decode_enc_proj_stateful(enc_proj_np)[0] if enc_proj_np.shape[0] else []
        return tokenizer.decode(tokens, self.vocab) if tokens else ""

    def decode_enc_proj_stateful(
        self, enc_proj_np: np.ndarray, state: _TDTDecodeState | None = None
    ) -> tuple[list[int], _TDTDecodeState]:
        if state is None:
            h_list, c_list = ([np.zeros(self.hidden_size, np.float32) for _ in range(self.n_layers)] for _ in (0, 1))
            pred_proj, tokens, step = self._lstm_and_pred_step(None, h_list, c_list).copy(), [], 0
        else:
            h_list, c_list = [h.copy() for h in state.h_list], [c.copy() for c in state.c_list]
            pred_proj, tokens, step = state.pred_proj.copy(), list(state.tokens), state.step_offset
        n_frames, new_sym, blank = enc_proj_np.shape[0], 0, self.blank_id
        joint_in, logits = self._joint_in_buf, self._logits_buf
        while step < n_frames:
            np.add(enc_proj_np[step], pred_proj, out=joint_in)
            self._act(joint_in)
            np.dot(self._j_w, joint_in, out=logits)
            logits += self._j_b
            pred_tok, dur_idx = int(np.argmax(logits[: blank + 1])), int(np.argmax(logits[blank + 1 :]))
            if pred_tok != blank:
                tokens.append(pred_tok)
                pred_proj = self._lstm_and_pred_step(pred_tok, h_list, c_list).copy()
            step += (jump := self.durations[dur_idx])
            if jump:
                new_sym = 0
            elif (new_sym := new_sym + 1) >= self.max_symbols:
                step, new_sym = step + 1, 0
        return tokens, _TDTDecodeState(h_list, c_list, pred_proj, tokens, max(0, step - n_frames))


class _FixedRotatingConformerCache(RotatingConformerCache):
    def update_and_fetch_conv(self, x: mx.array, padding: int = 0) -> mx.array:
        if padding == 0:
            return x
        b, s, d = x.shape
        self.conv = mx.zeros((b, padding, d), x.dtype) if self.conv is None else self.conv
        result = mx.pad(mx.concatenate([self.conv, x], axis=1), [(0, 0), (0, padding), (0, 0)])
        if (committed := s - self.cache_drop_size) > 0:
            take = min(padding, committed)
            upd = x[:, committed - take : committed, :]
            self.conv = mx.concatenate([self.conv[:, take:, :], upd], axis=1) if take < padding else upd
        return result


@dataclass
class _UtteranceStreamState:
    caches: list[_FixedRotatingConformerCache]
    committed_enc: int = 0
    dec_state: _TDTDecodeState | None = None
    last_samples: int = 0


class ParakeetEngine:
    """Thread-safe local Apple Silicon STT engine powered by NVIDIA Parakeet TDT on MLX."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.getenv("PARAKEET_MODEL", DEFAULT_PARAKEET_MODEL)
        self._model: BaseParakeet | None = None
        self._fast_decoder: FastTDTGreedyDecoder | None = None
        self._optimization_mode, self._streams = "unloaded", OrderedDict()
        self._streams_lock, self._lock, self._state_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self._streams_gen, self._load_gen, self.last_inference_ms = 0, 0, 0.0
        self.state, self.error_message, self._download_progress = ASRModelState.IDLE, None, None

    def _set_state_locked(self, next_state: ASRModelState) -> None:
        if next_state != self.state and next_state not in ASR_MODEL_TRANSITIONS[self.state]:
            raise RuntimeError(f"Illegal ASRModelState transition: {self.state} -> {next_state}")
        self.state = next_state

    def _begin_load(self, new_model_id: str | None = None) -> None:
        st = ASRModelState
        with self._state_lock:
            if (new_model_id is None or new_model_id == self.model_id) and self.state in (
                st.LOADING, st.SWITCHING, st.READY
            ):
                return
            self._load_gen += 1
            gen, self.error_message = self._load_gen, None
            if new_model_id is not None:
                self.model_id = new_model_id
            self._set_state_locked(st.SWITCHING if new_model_id and self.state != st.IDLE else st.LOADING)
            target_id = self.model_id
        if new_model_id is not None:
            self.clear_streams()
            with self._lock:
                self._model = self._fast_decoder = None
                mx.clear_cache()
        t = threading.Thread(target=self._load_sync, args=(gen, target_id), name=f"parakeet-loader-{gen}", daemon=True)
        t.start()

    def switch_model(self, new_model_id: str) -> None:
        if clean_id := new_model_id.strip():
            self._begin_load(clean_id)

    def start_background_load(self) -> None:
        self._begin_load(None)

    def _load_sync(self, expected_gen: int, target_id: str) -> None:
        try:
            logger.info("Loading Parakeet MLX model: %s (gen=%d) ...", target_id, expected_gen)
            t0, limit_mb = time.perf_counter(), DEFAULT_MLX_CACHE_LIMIT_MB
            with contextlib.suppress(ValueError):
                limit_mb = max(0, int(os.getenv("PARAKEET_MLX_CACHE_MB", str(limit_mb)).strip()))
            if limit_mb > 0:
                mx.set_cache_limit(limit_mb * 1024 * 1024)
            source = target_id
            if not Path(target_id).exists():
                with contextlib.suppress(Exception):
                    c = snapshot_download(target_id, local_files_only=True)
                    if parakeet_snapshot_is_complete(Path(c)):
                        source = c
                    else:
                        logger.warning("Local Parakeet cache for %s at %s is incomplete; downloading.", target_id, c)
                if source == target_id:
                    approx_b = PARAKEET_WEIGHT_BYTES["v3" if "v3" in target_id else "v2"]
                    def _on_prog(prog: dict[str, Any]) -> None:
                        with self._state_lock:
                            if self._load_gen == expected_gen:
                                self._download_progress = prog
                    _on_prog(DownloadProgress(phase="downloading", bytes_done=0, bytes_total=approx_b).to_dict())
                    dl_kw = filter_supported_kwargs(snapshot_download, {
                        "allow_patterns": ["config.json", "model.safetensors"],
                        "tqdm_class": make_hf_progress_tqdm_class(_on_prog, approx_total_bytes=approx_b),
                    })
                    source = snapshot_download(target_id, **dl_kw)
                    _on_prog(DownloadProgress(phase="loading", percent=100.0, cancellable=False).to_dict())
            model = from_pretrained(source, dtype=mx.bfloat16)
            opt_mode, fast_dec = _optimize_parakeet_model(model), FastTDTGreedyDecoder.try_build(model)
            if self._load_gen != expected_gen:
                return
            with self._lock:
                mel = get_logmel(mx.zeros((8000,), dtype=mx.float32), model.preprocessor_config)
                self._infer_fast_locked(model, fast_dec, mel) if fast_dec is not None else mx.eval(model.generate(mel))
                mx.clear_cache()
                with self._state_lock:
                    if self._load_gen != expected_gen:
                        return
                    self._model, self._fast_decoder = model, fast_dec
                    self._optimization_mode = f"{opt_mode}+amx-tdt+kv-stream" if fast_dec is not None else opt_mode
                    self._download_progress = self.error_message = None
                    self._set_state_locked(ASRModelState.READY)
            dt = time.perf_counter() - t0
            logger.info("Parakeet MLX ready in %.2fs (%s, mode=%s)", dt, target_id, self._optimization_mode)
        except Exception as exc:  # pragma: no cover
            clean_err = format_download_error(exc, label=target_id)
            logger.error("Failed to load Parakeet MLX model (%s): %s", target_id, clean_err)
            with self._state_lock:
                if self._load_gen == expected_gen:
                    self._download_progress, self.error_message = None, clean_err
                    self._set_state_locked(ASRModelState.ERROR)

    @staticmethod
    def _infer_fast_locked(model: BaseParakeet, fast_decoder: FastTDTGreedyDecoder, mel: mx.array) -> str:
        features, lengths = model.encoder(mx.expand_dims(mel, 0) if mel.ndim == 2 else mel)
        if (valid_len := int(lengths[0].item())) <= 0:
            return ""
        enc_proj = model.joint.enc(features[:, :valid_len]).astype(mx.float32)[0]
        mx.eval(enc_proj)
        return fast_decoder.decode_enc_proj(np.array(enc_proj, copy=False))

    def drop_stream(self, utterance_id: str) -> None:
        if utterance_id:
            with self._streams_lock:
                self._streams.pop(utterance_id, None)

    def clear_streams(self) -> None:
        with self._streams_lock:
            self._streams_gen += 1
            self._streams.clear()

    def ensure_loaded(self) -> BaseParakeet:
        if self._model is None:
            if self.state in (ASRModelState.IDLE, ASRModelState.ERROR):
                self.start_background_load()
            while self.state in (ASRModelState.LOADING, ASRModelState.SWITCHING):
                time.sleep(0.05)
            if self._model is None:
                raise RuntimeError(f"Parakeet model unavailable: {self.error_message or 'unknown error'}")
        return self._model

    def _finish(self, raw_text: str, t0: float, audio_duration_ms: float) -> ASRTranscription:
        clean = WHITESPACE_RE.sub(" ", CONTROL_TOKEN_RE.sub("", raw_text)).strip()
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_inference_ms = round(ms, 1)
        return ASRTranscription(clean, ms, audio_duration_ms)

    def transcribe_pcm_partial(self, utterance_id: str, pcm_float32: np.ndarray) -> ASRTranscription:
        model = self.ensure_loaded()
        cfg, enc = model.preprocessor_config, getattr(model, "encoder", None)
        if pcm_float32.size < cfg.hop_length * 2:
            return ASRTranscription("", 0.0, 0.0)
        audio_s = pcm_float32.size / float(cfg.sample_rate)
        pre_enc, pos_enc = getattr(enc, "pre_encode", None), getattr(enc, "pos_enc", None)
        with self._streams_lock:
            has_stream = utterance_id in self._streams
        if (
            not utterance_id or self._fast_decoder is None or not isinstance(pre_enc, DwStridingSubsampling)
            or pos_enc is None or (audio_s < STREAM_WARM_START_SEC and not has_stream)
        ):
            return self.transcribe_pcm(pcm_float32)
        sub, t0, raw_text = int(model.encoder_config.subsampling_factor), time.perf_counter(), None
        with self._lock:
            if self._model is model and (fast_dec := self._fast_decoder) is not None:
                with self._streams_lock:
                    st = self._streams.get(utterance_id)
                    if st is None or pcm_float32.size < st.last_samples:
                        st = _UtteranceStreamState([
                            _FixedRotatingConformerCache(STREAM_CACHE_CAPACITY, cache_drop_size=STREAM_DROP_ENC_FRAMES)
                            for _ in enc.layers
                        ])
                    self._streams[utterance_id] = st
                    self._streams.move_to_end(utterance_id)
                    if len(self._streams) > MAX_ACTIVE_STREAMS:
                        self._streams.popitem(last=False)
                st.last_samples = int(pcm_float32.size)
                mel = get_logmel(mx.array(_pad_pcm(pcm_float32, int(cfg.sample_rate * 0.2))), cfg)
                mel = mx.expand_dims(mel, 0) if mel.ndim == 2 else mel
                halo = min(STREAM_HALO_ENC_FRAMES, st.committed_enc)
                start_mel = (st.committed_enc - halo) * sub
                feed_mel = ((mel.shape[1] - start_mel) // sub) * sub
                tokens = st.dec_state.tokens if st.dec_state is not None else []
                if feed_mel > halo * sub:
                    pe, pe_lens = pre_enc(mel[:, start_mel : start_mel + feed_mel, :], mx.array([feed_mel], mx.int64))
                    x_chunk = pe[:, halo : int(pe_lens[0].item()), :]
                    if (vl := int(x_chunk.shape[1])) > 0:
                        x_enc, pos_emb = pos_enc(x_chunk, offset=min(st.caches[0].offset, st.caches[0].capacity))
                        for layer, cache in zip(enc.layers, st.caches):
                            x_enc = layer(x_enc, pos_emb=pos_emb, cache=cache)
                        enc_proj = model.joint.enc(x_enc).astype(mx.float32)[0]
                        mx.eval(enc_proj)
                        enc_np = np.array(enc_proj, copy=False)
                        if (fl := max(0, vl - STREAM_DROP_ENC_FRAMES)) > 0:
                            _, st.dec_state = fast_dec.decode_enc_proj_stateful(enc_np[:fl], st.dec_state)
                            st.committed_enc += fl
                        tokens, _ = fast_dec.decode_enc_proj_stateful(enc_np[fl:], st.dec_state)
                raw_text = tokenizer.decode(tokens, fast_dec.vocab) if tokens else ""
        return self.transcribe_pcm(pcm_float32) if raw_text is None else self._finish(raw_text, t0, audio_s * 1000.0)

    def transcribe_pcm(self, pcm_float32: np.ndarray) -> ASRTranscription:
        self.ensure_loaded()
        t0 = time.perf_counter()
        with self._lock:
            model, fast_dec = self._model, self._fast_decoder
            if model is None or pcm_float32.size < model.preprocessor_config.hop_length * 2:
                return ASRTranscription("", 0.0, 0.0)
            cfg = model.preprocessor_config
            audio_ms = (pcm_float32.size / cfg.sample_rate) * 1000.0
            mel = get_logmel(mx.array(_pad_pcm(pcm_float32, int(cfg.sample_rate * 0.2), right=True)), cfg)
            raw = self._infer_fast_locked(model, fast_dec, mel) if fast_dec is not None else model.generate(mel)[0].text
            if audio_ms >= LONG_UTTERANCE_CACHE_CLEAR_SEC * 1000.0:
                mx.clear_cache()
        return self._finish(raw, t0, audio_ms)

    def status_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value, "generation": self._load_gen, "model_id": self.model_id,
            "optimization": self._optimization_mode, "checkpoints": PARAKEET_CHECKPOINTS,
            "last_inference_ms": self.last_inference_ms, "error": self.error_message,
            "download_progress": dict(self._download_progress) if self._download_progress else None,
        }
