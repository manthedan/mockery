"""Hands-free Practice answers: long takes are cut at pauses, and the UI contract holds."""

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from mockery.server import MAX_ASR_AUDIO_BYTES, create_app
from mockery.tts import MAX_TTS_CHARS

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "mockery" / "static"


def _static(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def _run_node(script: str) -> dict:
    proc = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_long_take_is_cut_at_the_pause_and_loses_no_audio() -> None:
    res = _run_node("""
import { splitClipForAsr } from "./src/mockery/static/voice_clip.js";
const rate = 16000, take = new Int16Array(rate * 250).fill(9000);
take.fill(0, rate * 105, rate * 106);
take.fill(0, rate * 212, rate * 213);
const pieces = splitClipForAsr(take);
let offset = 0, contiguous = true;
const cuts = pieces.map((p) => { if (p.byteOffset !== offset * 2) contiguous = false; offset += p.length; return offset / rate; });
console.log(JSON.stringify({
  count: pieces.length, longest: Math.max(...pieces.map((p) => p.length)) / rate, total: offset / rate,
  contiguous, cuts, short: splitClipForAsr(new Int16Array(rate * 30)).length,
}));
""")
    assert res["count"] == 3 and res["longest"] <= 110 and res["total"] == 250 and res["contiguous"] is True
    assert 105 <= res["cuts"][0] <= 106 and 212 <= res["cuts"][1] <= 213 and res["short"] == 1


def test_each_piece_fits_the_transcriber_upload_limit() -> None:
    res = _run_node('import { ASR_PIECE_SECONDS, ASR_SAMPLE_RATE } from "./src/mockery/static/voice_clip.js"; console.log(JSON.stringify({ bytes: ASR_PIECE_SECONDS * ASR_SAMPLE_RATE * 2 }));')
    assert res["bytes"] <= MAX_ASR_AUDIO_BYTES


def test_hands_free_controls_are_wired() -> None:
    html, studio = _static("index.html"), _static("practice_studio.js")
    assert all(f'id="{i}"' in html and f'el("{i}")' in studio for i in ("practiceHandsFreeCheckbox", "practiceAnswerModeBtn", "practiceDiscardTakeBtn", "practiceRetryDiscardBtn"))
    assert 'ev.code === "Space"' in _static("app.js") and studio.count("thenListen: true") == 3
    assert ".is-voice-first .composer-dock .practice-textarea" in _static("styles.css")


def test_a_long_message_is_read_in_pieces_and_nothing_is_dropped() -> None:
    res = _run_node("""
import { splitForSpeech } from "./src/mockery/static/voice_clip.js";
const text = "Welcome. " + "Consider the team, the commute, the pay and the work itself before you answer. ".repeat(40) + "Use `self.capacity` within 3.5 ms. Final constraint: one minute.";
const pieces = splitForSpeech(text, 800);
console.log(JSON.stringify({
  count: pieces.length, longest: Math.max(...pieces.map((p) => p.length)), complete: pieces.join(" ") === text.replace(/\\s+/g, " ").trim(),
  last: pieces.at(-1), midSentenceCuts: pieces.slice(0, -1).filter((p) => !/[.!?]$/.test(p)).length,
  short: splitForSpeech("One short question?", 800), unbroken: splitForSpeech("x".repeat(2000), 800).map((p) => p.length),
}));
""")
    assert res["count"] > 1 and res["longest"] <= 800 and res["complete"] is True and res["midSentenceCuts"] == 0
    assert res["last"].endswith("Use `self.capacity` within 3.5 ms. Final constraint: one minute.")
    assert res["short"] == ["One short question?"] and res["unbroken"] == [800, 800, 400]


def test_the_voice_reports_its_text_limit_so_pieces_fit(tmp_path: Path) -> None:
    assert TestClient(create_app(project_root=tmp_path, preload_asr=False)).get("/api/status").json()["tts"]["max_chars"] == MAX_TTS_CHARS


def test_only_a_press_sends_a_take() -> None:
    studio, html = _static("practice_studio.js"), _static("index.html")
    recorder = studio[studio.index("processor.onaudioprocess = ") : studio.index("source.connect(processor)")]
    assert "stopMicAndTranscribe()" in recorder and "finishTake(" not in recorder and "submitTurn(" not in recorder
    assert "(auto && !autoListenWelcome())" in studio and 'toggleMicRecording("answer", { auto: true })' in studio
    assert 'id="practiceRetryModeBtn"' in html and 'el("practiceRetryModeBtn")' in studio and "transcriptionFailed" in studio
