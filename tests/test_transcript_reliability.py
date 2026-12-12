import asyncio

from mockery.grouper import QAGrouper, make_concise_title
from mockery.models import InterviewSession
from mockery.server import AppRuntime, _handle_ws_command, _serialize_session
from mockery.sources import CrossChannelBleedFilter


def test_report_becomes_stale_after_resume(tmp_path):
    async def check():
        rt = AppRuntime(tmp_path)
        try:
            s = rt.active_session
            rt.grouper.ingest_utterance(
                s, speaker="interviewer", text="Tell me about the project.", start_ms=0, end_ms=3000
            )
            s.record_calibration("Report based on one turn")
            assert s.calibration_current
            rt.begin_capture(enforce_transition=True)
            rt.grouper.ingest_utterance(
                s, speaker="candidate", text="I had to roll it back.", start_ms=3100, end_ms=5000
            )
            rt.pause_or_end_capture()
            assert rt.current_phase_and_actions()[0] != "calibrated"
            assert "Report based on one turn" not in s.to_markdown()
            assert _serialize_session(rt)["calibration_stale"]
            rt.store.save(s)
            assert not rt.store.list_recent()[0]["has_calibration"]
            assert rt.store.load(s.id).calibration_markdown == "Report based on one turn"
        finally:
            await rt.llm.aclose()

    asyncio.run(check())


def test_short_confirmation_is_not_silently_dropped():
    bleed = CrossChannelBleedFilter()
    bleed.record_candidate_text(0, 1500, "We reduced latency by thirty percent.")
    assert not bleed.is_echo_bleed(1600, 3200, "By thirty percent?")


def test_final_question_replaces_draft_metadata():
    session = InterviewSession()
    grouper = QAGrouper()
    question = "Tell me about a time you managed conflicting deadlines?"
    for rev, txt in enumerate(["Tell me about a time", question], 1):
        grouper.ingest_utterance(
            session,
            speaker="interviewer",
            text=txt,
            start_ms=0,
            end_ms=1000 * rev,
            utt_id="utt_test",
            rev=rev,
            final=rev == 2,
        )
    assert session.utterances[0].text == question
    assert session.qa_groups[0].main_question == question
    assert session.qa_groups[0].title == make_concise_title(question)
    card = session.qa_groups[0]
    card.title, card.title_source = "Custom heading", "manual"
    grouper.flip_utterance_speaker(session, "utt_test")
    assert card.title == "Custom heading" and not card.main_question


def test_delayed_report_rejected_if_evidence_changes(tmp_path):
    async def check():
        rt = AppRuntime(tmp_path)
        s = rt.active_session
        tasks, messages = [], []
        rt.grouper.ingest_utterance(s, speaker="interviewer", text="Tell me about the project.", start_ms=0, end_ms=900)

        async def delayed(snapshot, on_delta):
            s.qa_groups[0].notes = "A later note"
            assert snapshot.qa_groups[0].notes == ""
            return "Old report"

        async def collect(msg):
            messages.append(msg)

        rt.llm.generate_calibration_report = delayed
        try:
            await _handle_ws_command(
                cmd={"type": "generate_calibration", "regroup_first": False}, runtime=rt, spawn_bg=tasks.append,
                final_seg_queue=asyncio.Queue(), send_json=collect, broadcast_session=collect, upsert_utterance_and_route=None,
            )
            await asyncio.gather(*tasks)
            assert messages == [{"calibration_discarded": True}]
            assert not s.calibration_markdown
        finally:
            await rt.llm.aclose()

    asyncio.run(check())


def test_echo_timing_and_short_repetitions():
    bleed = CrossChannelBleedFilter()
    answer = "We partitioned the stream by account number."
    bleed.record_candidate_text(0, 2500, answer)
    assert bleed.is_echo_bleed(240, 2700, answer)
    assert bleed.is_echo_bleed(2600, 4800, answer)
    assert not bleed.is_echo_bleed(3000, 5200, answer.replace(".", "?"))
    bleed.record_candidate_text(6000, 7000, "Lo redujimos al treinta por ciento.")
    assert not bleed.is_echo_bleed(7050, 8000, "¿Treinta por ciento?")
    bleed.record_candidate_text(8500, 9100, "Мы сократили время вдвое.")
    assert bleed.is_echo_bleed(8600, 9200, "Мы сократили время вдвое.")
    assert not bleed.is_echo_bleed(9200, 9950, "Сократили время вдвое?")


def test_failed_live_snapshot_reports_unsaved_until_recovery(tmp_path, monkeypatch):
    from mockery import storage

    store, session = storage.SessionStore(tmp_path), InterviewSession()
    original = storage._atomic_write_text

    def disk_full(*args):
        raise OSError("disk full /private/path")

    monkeypatch.setattr(storage, "_atomic_write_text", disk_full)
    store.save_live(session)
    store.flush_pending()
    assert store.status(session.id) == {"session_id": session.id, "unsaved": True, "errors": 1}
    assert not store.status("other")["unsaved"]
    monkeypatch.setattr(storage, "_atomic_write_text", original)
    store.save_live(session)
    store.flush_pending()
    assert not store.status(session.id)["unsaved"]
    assert store.load(session.id) == session


def test_audio_finalize_failure_closes_stream_and_reports_loss(tmp_path, monkeypatch):
    from mockery.server import _session_state_msg, create_app

    rt = create_app(tmp_path, preload_asr=False).state.runtime
    rt.active_session.config.save_raw_audio = True
    archive = rt.ensure_archive()
    archive.append_frame(bytes([3]) + bytes(3200))
    stream = archive._streams["room"][0]

    def disk_full(st):
        raise OSError("disk full")

    monkeypatch.setattr(archive, "_sync_header", disk_full)
    rt.close_archive()
    assert stream.closed
    assert not rt.active_session.config.save_raw_audio
    assert _session_state_msg(rt)["archive_failed"]
