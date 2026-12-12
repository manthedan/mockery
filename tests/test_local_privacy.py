"""Synthetic cross-tab and private storage regressions."""

import asyncio
import os
import stat

from fastapi.testclient import TestClient

from mockery.models import InterviewSession, Utterance
from mockery.server import AppRuntime, _handle_ws_command, create_app
from mockery.state_machines import InvalidStateTransitionError
from mockery.storage import SessionAudioArchive, SessionStore


def test_stale_resume_preferences_preserve_new_custom_terms(tmp_path):
    app = create_app(tmp_path, preload_asr=False)
    rt = app.state.runtime
    with TestClient(app) as client:

        def post(action, body):
            return client.post("/api/profile/resume/" + action, json=body)

        def prefs(r, **changes):
            return client.post("/api/profile/resume/redact", params={k: r[k] for k in ("doc_id", "revision")}, json={**r["prefs"], **changes})

        old = post("text", {"text": "Synthetic engineering role"}).json()["resume"]
        new = post("text", {"text": "Worked on Project Snowglobe in synthetic testing"}).json()["resume"]
        protected = prefs(new, custom_terms=["Project Snowglobe"])
        assert protected.status_code == 200
        assert "Project Snowglobe" not in rt.profiles.resume_for_llm()
        for preview in (old, new):
            assert prefs(preview, keep_location=False).status_code == 409
            assert client.post("/api/practice/start", json={"resume_doc_id": preview["doc_id"], "resume_revision": preview["revision"]}).status_code == 409
        current = protected.json()["resume"]
        patch = client.post("/api/profile/resume/redact", params={k: current[k] for k in ("doc_id", "revision")},
                            json={"keep_location": False, "unredacted_values": ["Project Snowglobe"]})
        assert patch.status_code == 200
        assert patch.json()["resume"]["prefs"]["custom_terms"] == ["Project Snowglobe"]
        assert patch.json()["resume"]["prefs"]["unredacted_values"] == []
        rt.profiles.refresh_resume_redaction()
        assert prefs(patch.json()["resume"], custom_terms=[]).status_code == 409
        assert post("redact", old["prefs"]).status_code == 409
        assert client.delete("/api/profile/resume", params={"doc_id": new["doc_id"], "revision": new["revision"]}).status_code == 409
        assert "Project Snowglobe" not in rt.llm.practice_text_filter(rt.profiles.resume_for_llm())


async def _nothing(*args, **kwargs):
    pass


def test_another_tab_cannot_change_archive_consent(tmp_path):
    async def check():
        rt = AppRuntime(tmp_path)
        try:

            async def owner(*args):
                pass

            rt.begin_capture(owner=owner)
            assert rt.is_other_capture_owner(_nothing)
            try:
                await _handle_ws_command(
                    cmd={"type": "configure_session", "config": {"save_raw_audio": True, "mode": "in_person"}},
                    runtime=rt,
                    spawn_bg=None,
                    final_seg_queue=asyncio.Queue(),
                    send_json=_nothing,
                    broadcast_session=_nothing,
                    upsert_utterance_and_route=None,
                )
            except InvalidStateTransitionError:
                pass
            assert not rt.active_session.config.save_raw_audio
            assert rt.audio_router.mode == "remote_meet"
        finally:
            rt.pause_or_end_capture()
            await rt.llm.aclose()

    asyncio.run(check())


def test_live_files_have_private_modes(tmp_path):
    folder = tmp_path / "sessions"
    old = os.umask(0o022)
    try:
        store = SessionStore(folder)
        session = InterviewSession()
        utt = Utterance(speaker="candidate", text="Synthetic answer", start_ms=0, end_ms=500)
        session.upsert_utterance(utt)
        store.append_utterance_event(session.id, utt)
        store.save(session)
        archive = SessionAudioArchive(folder, session.id)
        archive.append_frame(bytes([3]) + bytes(3200))
        assert archive.close()
        for path in folder.iterdir():
            path.chmod(0o644)
        store.append_utterance_event(session.id, utt)
        store.save(session)
        archive.append_frame(bytes([3]) + bytes(3200))
        assert archive.close()
    finally:
        os.umask(old)
    exposed = {
        p.name: oct(stat.S_IMODE(p.stat().st_mode)) for p in [folder, *folder.iterdir()] if p.stat().st_mode & 0o077
    }
    assert not exposed
