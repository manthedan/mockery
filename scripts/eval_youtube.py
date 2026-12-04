#!/usr/bin/env python3
"""Reusable YouTube Mock-Interview Eval & Cached-Trace Replay Harness for mockery."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import re
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mockery.asr import ParakeetEngine
from mockery.grouper import QAGrouper
from mockery.llm import InterviewCopilotLLM, LLMRuntimeConfig
from mockery.models import LLM_PRESETS, InterviewSession, SessionConfig, TurnTriagePlan, Utterance, fmt_ms
from mockery.state_machines import validate_session_invariants
from mockery.vad import ChannelVADSegmenter, SileroVADRuntime

KNOWN_VIDEO_CHAPTERS: dict[str, dict[str, Any]] = {
    "-Y6YmuqGLpY": {
        "role_title": "Forward Deployed Engineer (Rippling Behavioral Mock)", "interview_type": "behavioral",
        "chapters": [
            {"ms": 0, "title": "Intro"}, {"ms": 45_000, "title": "Pushing back on clients"},
            {"ms": 373_000, "title": "Solving technical problems"}, {"ms": 654_000, "title": "Cross-functional collaboration"},
        ],
    }
}
_PRIMARY_Q_RE = re.compile(
    r"\b(tell me about a time|walk me through|can you introduce yourself|describe a complex|"
    r"next question|different question|last question|push back on|work across)\b", re.I,
)


def _slugify(val: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", val).strip("_") or "run"


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _rjson(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _wjson(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def ensure_audio_and_asr(*, video_id: str, cache_dir: Path, max_seconds: int, parakeet_model: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    seg_path, yt_path, wav_path = cache_dir / "parakeet_segments.json", cache_dir / "yt_transcript.json", cache_dir / "interview_16k.wav"
    yt_cues: list[dict[str, Any]] = []
    if yt_path.exists():
        yt_cues = _rjson(yt_path)
    else:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore

            yt_cues = [{"start": float(c.start), "duration": float(c.duration), "text": str(c.text)} for c in YouTubeTranscriptApi().fetch(video_id)]
            _wjson(yt_path, yt_cues)
        except Exception as exc:
            print(f"[eval] Warning: could not fetch YouTube captions ({exc}); continuing without captions.")
    if seg_path.exists():
        return _rjson(seg_path), yt_cues

    if not wav_path.exists():
        m4a_path = cache_dir / "video.m4a"
        if not m4a_path.exists():
            print(f"[eval] Downloading audio for {video_id}...")
            subprocess.run(["uvx", "yt-dlp", "-f", "bestaudio[ext=m4a]/bestaudio", "-o", str(m4a_path), f"https://www.youtube.com/watch?v={video_id}"], check=True)
        subprocess.run(["ffmpeg", "-y", "-i", str(m4a_path), "-ac", "1", "-ar", "16000", "-f", "wav", *(["-t", str(max_seconds)] if max_seconds > 0 else []), str(wav_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"[eval] Running Silero VAD + Parakeet ({parakeet_model}) on {wav_path}...")
    with wave.open(str(wav_path), "rb") as wf:
        raw_pcm, audio_sec = wf.readframes(wf.getnframes()), wf.getnframes() / float(wf.getframerate())
    vad, t0, final_segs, partials = ChannelVADSegmenter(SileroVADRuntime()), time.perf_counter(), [], 0
    for off in range(0, len(raw_pcm), 3200):
        for seg in vad.push_pcm_int16(raw_pcm[off : off + 3200]):
            partials += seg.kind == "partial"
            if seg.kind != "partial":
                final_segs.append(seg)
    final_segs.extend(vad.flush())
    vad_wall_ms, t_load = (time.perf_counter() - t0) * 1000.0, time.perf_counter()
    asr = ParakeetEngine(model_id=parakeet_model)
    asr.ensure_loaded()
    asr_load_ms, t_asr, records, lats = (time.perf_counter() - t_load) * 1000.0, time.perf_counter(), [], []
    for idx, seg in enumerate(final_segs):
        res = asr.transcribe_pcm(seg.audio)
        lats.append(res.inference_ms)
        records.append({"idx": idx, "utterance_id": seg.utterance_id, "start_ms": seg.start_ms, "end_ms": seg.end_ms,
                        "dur_sec": round((seg.end_ms - seg.start_ms) / 1000.0, 2), "inference_ms": round(res.inference_ms, 1), "text": res.text})
    asr_s = time.perf_counter() - t_asr
    asr_data = {
        "video_id": video_id, "audio_seconds": round(audio_sec, 1), "vad_wall_ms": round(vad_wall_ms, 1), "asr_load_ms": round(asr_load_ms, 1),
        "asr_model": parakeet_model, "asr_total_wall_sec": round(asr_s, 2), "realtime_factor": round(audio_sec / asr_s, 1) if asr_s > 0 else 0.0,
        "final_segment_count": len(records), "non_empty_segments": sum(bool(r["text"].strip()) for r in records), "partial_emissions": partials,
        "avg_inference_ms": round(sum(lats) / len(lats), 1) if lats else 0.0, "p95_inference_ms": round(float(np.percentile(lats, 95)) if lats else 0.0, 1),
        "parakeet_word_count": sum(len(r["text"].split()) for r in records), "segments": records,
    }
    _wjson(seg_path, asr_data)
    return asr_data, yt_cues


def compute_asr_match(asr_data: dict[str, Any], yt_cues: list[dict[str, Any]], max_seconds: int) -> dict[str, Any]:
    pk_words = _normalize_words(" ".join(s["text"] for s in asr_data["segments"]))
    if not yt_cues:
        return {"has_captions": False, "word_similarity": None, "pk_words": len(pk_words), "yt_words": 0}
    yt_words = _normalize_words(" ".join(str(c["text"]) for c in yt_cues if max_seconds <= 0 or float(c["start"]) < max_seconds))
    return {"has_captions": True, "word_similarity": round(difflib.SequenceMatcher(None, yt_words, pk_words, autojunk=False).ratio() * 100.0, 2), "pk_words": len(pk_words), "yt_words": len(yt_words)}


def score_run(*, session: InterviewSession, asr_data: dict[str, Any], asr_match: dict[str, Any], chapters: list[dict[str, Any]], triage_stats: dict[str, Any], probe_results: list[dict[str, Any]]) -> dict[str, Any]:
    sim_pct, rtf = asr_match.get("word_similarity"), float(asr_data.get("realtime_factor", 0.0))
    sim_pts = min(15.0, max(0.0, (sim_pct - 75.0) / 20.0 * 15.0)) if sim_pct is not None else 12.0
    asr_score = round(sim_pts + 5.0 * (asr_data.get("non_empty_segments", 0) / max(1, asr_data.get("final_segment_count", 1))) + (5.0 if rtf >= 15.0 else 3.0 if rtf >= 5.0 else 1.5), 1)

    metrics, invariants = session.compute_metrics(), validate_session_invariants(session)
    i_pct, primary_q = metrics.interviewer_talk_pct, [u for u in session.utterances if _PRIMARY_Q_RE.search(u.text)]
    q_hits, splits = sum(u.speaker == "interviewer" for u in primary_q), triage_stats.get("mixed_splits_applied", 0)
    diar_score = round(min(25.0, (5.0 if not invariants else 0.0) + (8.0 if 8.0 <= i_pct <= 38.0 else 5.0 if 4.0 <= i_pct <= 50.0 else 1.0)
                           + round(7.0 * (q_hits / len(primary_q) if primary_q else 1.0), 1) + (5.0 if splits >= 3 else 3.0 if splits >= 1 else 1.0)), 1)

    chapter_matches: list[dict[str, Any]] = []
    if chapters:
        gt_chapters, cards, hits = [c for c in chapters if int(c["ms"]) > 0], session.qa_groups, 0
        for ch in gt_chapters:
            t_ms = int(ch["ms"])
            best = min(cards, key=lambda qa: abs(qa.started_ms - t_ms), default=None)
            err = abs(best.started_ms - t_ms) if best else 10**9
            is_hit = best is not None and err <= 25_000
            hits += is_hit
            chapter_matches.append({"chapter": ch["title"], "target_mm_ss": fmt_ms(t_ms), "matched_card": f"{best.badge_prefix()}{best.index}: {best.title}" if best else "—",
                                    "card_mm_ss": fmt_ms(best.started_ms) if best else "—", "error_sec": round(err / 1000.0, 1) if best else None, "hit": is_hit})
        card_score = round(min(30.0, 20.0 * (hits / len(gt_chapters) if gt_chapters else 1.0) + max(0.0, 10.0 - 2.5 * max(0, len(cards) - len(chapters) - 1))), 1)
    else:
        card_score = 24.0 if 2 <= len(session.qa_groups) <= 8 else 14.0

    probe_score = None
    if probe_results:
        valid_3 = sum(p.get("model_used") != "local-heuristic" and len(p.get("probes", [])) == 3 for p in probe_results)
        avg_lat = sum(p.get("latency_ms", 0.0) for p in probe_results) / len(probe_results)
        grounded = sum(len({w for w in _normalize_words(p.get("candidate_sample", "")) if len(w) >= 5}
                           & set(_normalize_words(" ".join(pr["question"] + " " + pr["why"] for pr in p.get("probes", []))))) >= 2 for p in probe_results)
        probe_score = round(min(20.0, 7.0 * (valid_3 / len(probe_results)) + 8.0 * (grounded / len(probe_results)) + (5.0 if avg_lat <= 6000 else 3.5 if avg_lat <= 12000 else 2.0)), 1)

    return {
        "total": round(asr_score + diar_score + card_score + (probe_score or 0.0), 1), "max_possible": 100.0 if probe_score is not None else 80.0,
        "asr_score": asr_score, "diarization_score": diar_score, "card_alignment_score": card_score, "probe_score": probe_score,
        "invariants": invariants, "chapter_matches": chapter_matches, "question_attribution": {"hits": q_hits, "total": len(primary_q)},
    }


def render_summary_markdown(*, args: argparse.Namespace, session: InterviewSession, asr_data: dict[str, Any], asr_match: dict[str, Any], triage_stats: dict[str, Any], probe_results: list[dict[str, Any]], scores: dict[str, Any]) -> str:
    m = session.compute_metrics()
    lines = [
        f"# Mock Helper YouTube Eval Summary — `{args.video_id}`", "",
        f"- **Provider / Fast Model:** `{args.provider}` / `{args.fast_model}`",
        f"- **Mode:** Single-mic blind auto-diarization (`in_person`, `window_size={args.window_size}`, `replay={args.replay}`)",
        f"- **Rubric Score:** **{scores['total']} / {scores['max_possible']}**",
        f"  - ASR Fidelity: **{scores['asr_score']} / 25** (Parakeet vs YouTube similarity: {asr_match.get('word_similarity') or 'N/A'}%, {asr_data['non_empty_segments']}/{asr_data['final_segment_count']} non-empty, {asr_data['realtime_factor']}x RT, avg {asr_data['avg_inference_ms']}ms)",
        f"  - Single-Mic Diarization & Handoff Splits: **{scores['diarization_score']} / 25** (Interviewer {m.interviewer_talk_pct}% / Candidate {m.candidate_talk_pct}% words; {triage_stats['mixed_splits_applied']} mixed-speaker VAD handoffs split; {triage_stats['speaker_flips']} flips; {triage_stats['reviews_queued']} medium/low review chips; invariants OK: `{not scores['invariants']}`)",
        f"  - Chapter / Card Alignment: **{scores['card_alignment_score']} / 30** ({len(session.qa_groups)} cards created)",
        f"  - Live Dive-Deeper Probes: **{scores['probe_score'] if scores['probe_score'] is not None else 'N/A'} / 20**",
        f"- **Triage Wall Time:** {triage_stats['triage_wall_sec']}s across {triage_stats['windows']} windows (avg {triage_stats['avg_window_sec']}s/window)", "",
        "## Chapter Alignment vs. Ground Truth", "", "| Ground-Truth Chapter | Target | Matched Card | Card Start | Error | Hit (<=25s) |", "|---|---|---|---|---|---|",
        *(f"| {c['chapter']} | `{c['target_mm_ss']}` | {c['matched_card']} | `{c['card_mm_ss']}` | {'—' if c['error_sec'] is None else str(c['error_sec']) + 's'} | {'PASS' if c['hit'] else 'MISS'} |" for c in scores["chapter_matches"]),
        "", "## Resulting Q&A Cards", "",
        *(f"- **{st.badge} [`{fmt_ms(qa.started_ms)}`] {qa.title}** — {len(session.utterances_for_card(qa))} turns | Interviewer {st.interviewer_words}w / Candidate {st.candidate_words}w" for qa, st in zip(session.qa_groups, m.per_card)),
    ]
    if session.pending_reviews:
        lines.extend(["", "## Queued Medium/Low-Confidence Review Chips", "", *(f"- `[{r.confidence}]` `{r.kind}` on `{r.utterance_id}` — {r.rationale}" for r in session.pending_reviews)])
    if probe_results:
        lines.extend(["", "## Live Dive-Deeper Probe Samples", ""])
        for p in probe_results:
            lines.extend([f"### {p['badge']}: {p['title']} *(latency: {p['latency_ms']}ms, model: `{p['model_used']}`)*", f"- **Quick Read:** {p['quick_read']}",
                          *(f"  - **[{pr['angle']}]** {pr['question']} *(Why: {pr['why']})*" for pr in p["probes"]), ""])
    return "\n".join(lines) + "\n"


async def run_eval(args: argparse.Namespace) -> None:
    cache_dir, preset = Path(args.cache_dir).expanduser().resolve(), LLM_PRESETS.get(args.provider, LLM_PRESETS["agy"])
    args.fast_model = args.fast_model or preset["fast_model"]
    asr_data, yt_cues = ensure_audio_and_asr(video_id=args.video_id, cache_dir=cache_dir, max_seconds=args.max_seconds, parakeet_model=args.parakeet_model)
    asr_match, meta = compute_asr_match(asr_data, yt_cues, args.max_seconds), KNOWN_VIDEO_CHAPTERS.get(args.video_id, {})
    chapters = _rjson(Path(args.chapters_json)) if args.chapters_json else meta.get("chapters", [])
    run_dir = cache_dir / "runs" / _slugify(f"{args.provider}_{args.fast_model}_w{args.window_size}")
    run_dir.mkdir(parents=True, exist_ok=True)
    llm_cfg = LLMRuntimeConfig(run_dir / "_cfg")
    llm_cfg.provider, llm_cfg.base_url, llm_cfg.fast_model, llm_cfg.calibration_model = args.provider, preset["base_url"], args.fast_model, preset["calibration_model"]
    llm = InterviewCopilotLLM(llm_cfg)
    if not args.replay and not llm_cfg.is_configured:
        raise RuntimeError(f"Provider '{args.provider}' is not configured/available. Check CLI installation or API key.")

    session, grouper = InterviewSession(config=SessionConfig(role_title=meta.get("role_title", f"YouTube Mock Interview ({args.video_id})"), interview_type=meta.get("interview_type", "behavioral"), mode="in_person", auto_diarize=True)), QAGrouper()
    raw_segs = [s for s in asr_data["segments"] if s.get("text", "").strip() and (args.max_seconds <= 0 or int(s["start_ms"]) < args.max_seconds * 1000)]
    window_size, t_start = max(1, args.window_size), time.perf_counter()
    mixed_splits = speaker_flips = reviews_queued = window_count = 0
    try:
        for w_idx, offset in enumerate(range(0, len(raw_segs), window_size)):
            window_count += 1
            window_utts = [Utterance(id=str(s["utterance_id"]), rev=1, final=True, speaker="candidate", text=str(s["text"]).strip(), start_ms=int(s["start_ms"]), end_ms=int(s["end_ms"])) for s in raw_segs[offset : offset + window_size]]
            for utt in window_utts:
                grouper.upsert_and_route(session, utt)
            trace_path = run_dir / f"window_{w_idx:02d}.json"
            if args.replay and trace_path.exists():
                trace = _rjson(trace_path)
                plans, w_sec, src_tag = [TurnTriagePlan.model_validate(p) for p in trace.get("plans", [])], float(trace.get("latency_sec", 0.0)), "replay"
            else:
                t_w = time.perf_counter()
                plans = await llm.triage_window(session, window_utts, diarize=True)
                w_sec, src_tag = round(time.perf_counter() - t_w, 2), "live"
                _wjson(trace_path, {"window_idx": w_idx, "utterance_ids": [u.id for u in window_utts], "latency_sec": w_sec, "plans": [p.model_dump() for p in plans]})
            w_splits = w_cards = 0
            for plan in plans:
                res = grouper.apply_turn_triage(session, plan, allow_speaker_mutation=True, allow_card_split=True)
                if len(res.split_utterance_ids) >= 2:
                    mixed_splits, w_splits = mixed_splits + 1, w_splits + 1
                speaker_flips, reviews_queued, w_cards = speaker_flips + bool(res.speaker_changed), reviews_queued + bool(res.queued_review_id), w_cards + bool(res.opened_new_qa_id)
            assert not (inv := validate_session_invariants(session)), f"Session invariant violation after window {w_idx}: {inv}"
            print(f"[window {w_idx:02d}/{((len(raw_segs)-1)//window_size):02d} | {src_tag} {w_sec:4.1f}s] plans={len(plans)}/{len(window_utts)} splits={w_splits} new_cards={w_cards} total_cards={len(session.qa_groups)}")

        triage_wall = round(time.perf_counter() - t_start, 2)
        triage_stats = {"windows": window_count, "triage_wall_sec": triage_wall, "avg_window_sec": round(triage_wall / max(1, window_count), 2),
                        "mixed_splits_applied": mixed_splits, "speaker_flips": speaker_flips, "reviews_queued": reviews_queued}
        probe_results, probes_path = [], run_dir / "probes.json"
        if args.probes:
            if args.replay and probes_path.exists():
                probe_results = _rjson(probes_path)
            else:
                for qa in session.qa_groups:
                    utts = session.utterances_for_card(qa)
                    if sum(len(u.text.split()) for u in utts if u.speaker == "candidate") < 20:
                        continue
                    t_p = time.perf_counter()
                    resp = await llm.suggest_probes(session, qa)
                    lat_ms = round((time.perf_counter() - t_p) * 1000.0, 1)
                    qa.dive_deeper_history.append(resp)
                    probe_results.append({"qa_id": qa.id, "badge": f"{qa.badge_prefix()}{qa.index}", "title": qa.title, "latency_ms": lat_ms, "model_used": resp.model_used,
                                          "quick_read": resp.quick_read, "probes": [p.model_dump() for p in resp.probes], "candidate_sample": " ".join(u.text for u in utts if u.speaker == "candidate")[:1200]})
                    print(f"[probes {qa.badge_prefix()}{qa.index}] {lat_ms:.0f}ms | {qa.title} -> {len(resp.probes)} probes")
                _wjson(probes_path, probe_results)

        scores = score_run(session=session, asr_data=asr_data, asr_match=asr_match, chapters=chapters, triage_stats=triage_stats, probe_results=probe_results)
        summary_md = render_summary_markdown(args=args, session=session, asr_data=asr_data, asr_match=asr_match, triage_stats=triage_stats, probe_results=probe_results, scores=scores)
        for fname, content in (("SUMMARY.md", summary_md), ("session.json", session.model_dump_json(indent=2)), ("transcript.md", session.to_markdown(audience="interviewer")), ("scores.json", json.dumps(scores, indent=2))):
            (run_dir / fname).write_text(content, encoding="utf-8")
        print("\n" + "=" * 72 + "\n" + summary_md + f"Artifacts saved to: {run_dir}")
    finally:
        await llm.aclose()


def main() -> None:
    p = argparse.ArgumentParser(description="YouTube mock-interview eval & replay harness for mockery")
    p.add_argument("--video-id", default="-Y6YmuqGLpY", help="YouTube video ID")
    p.add_argument("--max-seconds", type=int, default=1097, help="Clip audio at N seconds (0 = full video)")
    p.add_argument("--cache-dir", default="", help="Directory holding cached audio/ASR/runs")
    p.add_argument("--provider", default="agy", choices=sorted(LLM_PRESETS.keys()))
    p.add_argument("--fast-model", default="", help="Override fast model spec (e.g. gemini-4-hydrogen:low)")
    p.add_argument("--parakeet-model", default="mlx-community/parakeet-tdt-0.6b-v3")
    p.add_argument("--window-size", type=int, default=10, help="Utterances per triage_window call")
    p.add_argument("--chapters-json", default="", help="Optional JSON file with [{ms, title}, ...] ground truth")
    p.add_argument("--replay", action="store_true", help="Replay cached window traces deterministically (0 LLM calls)")
    p.add_argument("--probes", action="store_true", help="Run live Dive Deeper probes on each Q&A card")
    args = p.parse_args()
    args.cache_dir = args.cache_dir or str(PROJECT_ROOT / "eval_cache" / args.video_id)
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
