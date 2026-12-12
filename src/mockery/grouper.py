from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

from .models import InterviewSession, PendingReviewItem, QAGroup, SpeakerRole, TurnSegment, TurnTriagePlan, Utterance

SMALL_TALK_RE = re.compile(
    r"\b(can you hear me|hear me okay|mic check|audio working|how are you|"
    r"nice to meet you|good morning|good afternoon|hey there)\b", re.I)
BEHAVIORAL_PIVOT_RE = re.compile(
    r"\b(next question|moving on|move on to|shifting gears|shift gears|another question|different topic|"
    r"switch gears|let's switch to|second question|third question|final question|last question|"
    r"tell me about another|for my next)\b", re.I)
PHASE_PIVOT_RE = re.compile(
    r"\b(high[- ]level design|api design|data model|database schema|deep dive|bottlenecks|scaling|"
    r"failure modes|edge cases|time complexity|space complexity|test cases|let's implement|start coding|"
    r"walk through an example|next phase|moving on)\b", re.I)
FOLLOWUP_CONTINUATION_RE = re.compile(
    r"^(and\b|so\b|wait\b|quick follow|follow[- ]?up|going deeper|diving deeper|on that point|"
    r"you mentioned|when you said|earlier you said|in that system|for that service|why did you|how did you measure)",
    re.I)
BACKCHANNEL_RE = re.compile(
    r"^(yeah|yep|yes|uh[- ]?huh|mm[- ]?hmm|got it|gotcha|makes sense|i see|okay|ok|right|sure|"
    r"interesting|cool|awesome|great|go ahead|please continue|take your time)[.!?, ]*$", re.I)
_TITLE_Q_RE = re.compile(
    r"\b(want to ask|ask you about|describe|tell me|walk me through|can you|could you|how would|what was|explain)\b",
    re.I)
_TITLE_FILLER_RE = re.compile(r"^(so|okay|alright|great|awesome|cool|thanks|thank you|well|um|uh)[,.\s]+", re.I)


@dataclass
class GroupingDecision:
    qa_id: str | None
    utterance_id: str
    opened_new_qa: bool = False
    needs_async_topic_check: bool = False
    should_speculate_probes: bool = False
    ignored_stale: bool = False


@dataclass
class TurnTriageApplyResult:
    mutated: bool = False
    speaker_changed: bool = False
    split_utterance_ids: list[str] = field(default_factory=list)
    opened_new_qa_id: str | None = None
    queued_review_id: str | None = None


def _text_overlap_ratio(original: str, candidate: str) -> float:
    w1, w2 = re.findall(r"[a-z0-9]+", original.lower()), re.findall(r"[a-z0-9]+", candidate.lower())
    return 1.0 if not (w1 or w2) else (2.0 * sum((Counter(w1) & Counter(w2)).values())) / (len(w1) + len(w2))


def _collapse_adjacent_segments(segments: list[TurnSegment]) -> list[TurnSegment]:
    out: list[TurnSegment] = []
    for seg in segments:
        if txt := " ".join(seg.text.split()):
            if out and out[-1].speaker == seg.speaker:
                out[-1] = TurnSegment(speaker=seg.speaker, text=f"{out[-1].text} {txt}")
            else:
                out.append(TurnSegment(speaker=seg.speaker, text=txt))
    return out


def _allocate_segment_spans(start_ms: int, end_ms: int, segments: list[TurnSegment]) -> list[tuple[int, int]]:
    total_ms, weights = max(0, end_ms - start_ms), [max(1, len(s.text)) for s in segments]
    total_w, cur, acc, spans = sum(weights), start_ms, 0, []
    for i, w in enumerate(weights):
        acc += w
        est = start_ms + int(round(total_ms * acc / total_w))
        nxt = max(cur, end_ms if i == len(weights) - 1 else min(end_ms, est))
        spans.append((cur, nxt))
        cur = nxt
    return spans


def make_concise_title(text: str, max_words: int = 9) -> str:
    if not (raw := " ".join(text.split())):
        return "Discussion Thread"
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]
    chosen = (
        next((s for s in reversed(sents) if len(s.split()) >= 5 and ("?" in s or _TITLE_Q_RE.search(s))), raw)
        if len(sents) > 1 else raw
    )
    if not (words := _TITLE_FILLER_RE.sub("", chosen).split()):
        return "Discussion Thread"
    return " ".join(words) if len(words) <= max_words else " ".join(words[:max_words]).rstrip(",;:") + "..."


def _card_kind(session: InterviewSession) -> Literal["question", "phase"]:
    return "phase" if session.config.interview_type in ("system_design", "coding") else "question"


def _owner_card(session: InterviewSession, utt_id: str) -> QAGroup | None:
    return next((qa for qa in session.qa_groups if utt_id in qa.utterance_ids), None)


def _reindex(session: InterviewSession) -> None:
    for idx, qa in enumerate(session.qa_groups, start=1):
        qa.index = idx


def _build_card(
    umap: dict[str, Utterance], ids: list[str], *, index: int, card_kind: Literal["question", "phase"],
    title: str, card_id: str | None = None, default_ms: int = 0,
) -> QAGroup:
    lead, tail = (umap.get(ids[0]) if ids else None), (umap.get(ids[-1]) if ids else None)
    extra: dict[str, Any] = {"id": card_id} if card_id else {}
    return QAGroup(
        **extra, index=index, card_kind=card_kind, title=title,
        main_question=next((umap[uid].text for uid in ids if uid in umap and umap[uid].speaker == "interviewer"), ""),
        title_source="lead" if lead and title == make_concise_title(lead.text) else "topic",
        utterance_ids=ids, started_ms=lead.start_ms if lead else default_ms,
        updated_ms=tail.end_ms if tail else default_ms,
    )


def _migrate_meta(src: QAGroup, dst: QAGroup) -> None:
    if note := src.notes.strip():
        dst.notes = f"{dst.notes}\n{note}".strip()
    if src.dive_deeper_history:
        dst.dive_deeper_history.extend(h.model_copy(update={"qa_id": dst.id}) for h in src.dive_deeper_history)
        dst.dive_deeper_history.sort(key=lambda h: h.generated_at_ms)


def _can_open_first(utt: Utterance, wc: int) -> bool:
    if wc <= 9 and SMALL_TALK_RE.search(utt.text):
        return False
    return (utt.speaker == "candidate" and wc >= 14) or (utt.speaker == "interviewer" and (wc >= 5 or "?" in utt.text))


def _needs_topic_check(utt: Utterance, kind: str, cand_w: int, prev: Utterance | None, wc: int) -> bool:
    answering_q = bool(prev and prev.speaker == "candidate" and prev.text.rstrip().endswith("?"))
    return (
        kind == "question" and utt.final and cand_w >= 40 and wc >= 10 and not answering_q
        and not (wc <= 6 and BACKCHANNEL_RE.match(utt.text)) and not FOLLOWUP_CONTINUATION_RE.search(utt.text)
    )


def _refresh_card_question(session: InterviewSession, owner: QAGroup, *, reset_probes: bool = True) -> None:
    if reset_probes:
        owner.speculative_cache = None
    first_i = next((u for u in session.utterances_for_card(owner) if u.speaker == "interviewer"), None)
    owner.main_question = first_i.text if first_i else ""
    if owner.title_source == "lead":
        owner.title = make_concise_title(owner.main_question) if first_i else "Discussion Thread"


class QAGrouper:
    """Maintains derived `QAGroup` cards (`Q1..Qn` / `P1..Pn`) over `InterviewSession.utterances`."""

    def refresh_speaker_roles(self, session: InterviewSession) -> None:
        for qa in session.qa_groups:
            _refresh_card_question(session, qa)

    def sync_card_kinds(self, session: InterviewSession) -> None:
        kind = _card_kind(session)
        for qa in session.qa_groups:
            qa.card_kind = kind

    def _insert_card(
        self, session: InterviewSession, ids: list[str], at: int, title: str, fallback: str, default_ms: int = 0
    ) -> QAGroup:
        umap = session.utterance_map()
        lead = umap.get(ids[0]) if ids else None
        t = title.strip() or (make_concise_title(lead.text) if lead else fallback)
        qa = _build_card(umap, ids, index=at + 1, card_kind=_card_kind(session), title=t, default_ms=default_ms)
        session.qa_groups.insert(at, qa)
        _reindex(session)
        return qa

    def _attach(self, session: InterviewSession, qa: QAGroup, utt: Utterance) -> None:
        if utt.id not in qa.utterance_ids:
            umap = session.utterance_map()
            qa.utterance_ids.append(utt.id)
            qa.utterance_ids.sort(key=lambda uid: (umap[uid].start_ms, uid) if uid in umap else (0, uid))
        qa.updated_ms = max(qa.updated_ms, utt.end_ms)

    def upsert_and_route(self, session: InterviewSession, incoming: Utterance) -> GroupingDecision:
        incoming.text = incoming.text.strip()
        stored, is_new, applied = session.upsert_utterance_with_status(incoming)
        if not applied:
            owner = _owner_card(session, stored.id)
            return GroupingDecision(owner.id if owner else None, stored.id, ignored_stale=True)
        wc, kind = len(stored.text.split()), _card_kind(session)
        pivot_re = PHASE_PIVOT_RE if kind == "phase" else BEHAVIORAL_PIVOT_RE
        cand_spec = stored.final and stored.speaker == "candidate"
        if not is_new and (owner := _owner_card(session, stored.id)) is not None:
            owner.updated_ms = max(owner.updated_ms, stored.end_ms)
            _refresh_card_question(session, owner, reset_probes=False)
            if stored.final and stored.speaker == "interviewer" and stored.id in owner.utterance_ids:
                if (pos := owner.utterance_ids.index(stored.id)) > 0:
                    umap = session.utterance_map()
                    prior = [umap[uid] for uid in owner.utterance_ids[:pos] if uid in umap]
                    cand_b = sum(len(u.text.split()) for u in prior if u.speaker == "candidate")
                    if cand_b >= 10 and pivot_re.search(stored.text) and (
                        new_qa := self.split_utterance_to_new_card(
                            session, owner.id, stored.id, make_concise_title(stored.text)
                        )
                    ):
                        return GroupingDecision(new_qa.id, stored.id, opened_new_qa=True)
                    if _needs_topic_check(stored, kind, cand_b, prior[-1] if prior else None, wc):
                        return GroupingDecision(owner.id, stored.id, needs_async_topic_check=True)
            spec = cand_spec and session.card_word_counts(owner)["candidate"] >= 25
            return GroupingDecision(owner.id, stored.id, should_speculate_probes=spec)
        if not session.qa_groups:
            if (is_new or stored.id in session.warmup_utterance_ids) and _can_open_first(stored, wc):
                if not is_new:
                    session.warmup_utterance_ids.remove(stored.id)
                is_prob = kind == "phase" and (wc < 8 if is_new else stored.speaker == "candidate")
                title = (
                    "Problem & Requirements" if is_prob
                    else "Introduction & Background" if is_new and stored.speaker == "candidate"
                    else make_concise_title(stored.text)
                )
                qa = self._insert_card(session, [stored.id], 0, title, title)
                return GroupingDecision(
                    qa.id, stored.id, opened_new_qa=True, should_speculate_probes=cand_spec and wc >= 25
                )
            if is_new:
                session.warmup_utterance_ids.append(stored.id)
            return GroupingDecision(None, stored.id)
        if not is_new:
            return GroupingDecision(None, stored.id)
        cur = session.qa_groups[-1]
        if stored.speaker == "candidate":
            self._attach(session, cur, stored)
            return GroupingDecision(
                cur.id, stored.id, should_speculate_probes=stored.final and session.card_word_counts(cur)["candidate"] >= 25
            )
        cand_w, card_utts = session.card_word_counts(cur)["candidate"], session.utterances_for_card(cur)
        is_bc = wc <= 6 and bool(BACKCHANNEL_RE.match(stored.text))
        if not is_bc and cand_w >= 10 and pivot_re.search(stored.text):
            t = make_concise_title(stored.text)
            qa = self._insert_card(session, [stored.id], len(session.qa_groups), t, "Topic")
            return GroupingDecision(qa.id, stored.id, opened_new_qa=True)
        self._attach(session, cur, stored)
        if cand_w < 25 and not is_bc:
            if not cur.main_question:
                cur.main_question = stored.text
                if cur.title_source == "lead" or (cur.title_source == "topic" and cur.title.startswith(("Question ", "Phase "))):
                    cur.title_source = "lead"
                    cur.title = make_concise_title(stored.text)
            return GroupingDecision(cur.id, stored.id)
        check = _needs_topic_check(stored, kind, cand_w, card_utts[-1] if card_utts else None, wc)
        return GroupingDecision(cur.id, stored.id, needs_async_topic_check=check)

    def ingest_utterance(
        self, session: InterviewSession, *, speaker: Literal["interviewer", "candidate"], text: str,
        start_ms: int, end_ms: int, utt_id: str | None = None, rev: int = 1, final: bool = True,
    ) -> GroupingDecision:
        extra: dict[str, Any] = {"id": utt_id} if utt_id else {}
        utt = Utterance(**extra, rev=rev, final=final, speaker=speaker, text=text, start_ms=start_ms, end_ms=end_ms)
        return self.upsert_and_route(session, utt)

    def force_new_card(self, session: InterviewSession, title: str = "") -> QAGroup:
        kind, umap, now_ms, hoisted = _card_kind(session), session.utterance_map(), 0, []
        if session.qa_groups:
            prev = session.qa_groups[-1]
            now_ms, prev_utts = prev.updated_ms, session.utterances_for_card(prev)
            if (
                len(prev_utts) >= 2 and prev_utts[-1].speaker == "interviewer"
                and sum(len(u.text.split()) for u in prev_utts[:-1] if u.speaker == "candidate") >= 10
            ):
                hoisted, prev.speculative_cache = [prev.utterance_ids.pop()], None
                if rem := [umap[uid] for uid in prev.utterance_ids if uid in umap]:
                    prev.updated_ms = max(u.end_ms for u in rem)
        idx = len(session.qa_groups) + 1
        ids = hoisted if hoisted and hoisted[0] in umap else []
        card = self._insert_card(session, ids, idx - 1, title, f"{'Phase' if kind == 'phase' else 'Question'} {idx}", now_ms)
        if title.strip():
            card.title_source = "manual"
        return card

    def split_utterance_to_new_card(
        self, session: InterviewSession, qa_id: str, utterance_id: str, new_title: str | None = None
    ) -> QAGroup | None:
        pair = next(((i, q) for i, q in enumerate(session.qa_groups) if q.id == qa_id), None)
        if not pair or utterance_id not in pair[1].utterance_ids:
            return None
        i, qa = pair
        if (pos := qa.utterance_ids.index(utterance_id)) == 0:
            return None
        moved, qa.utterance_ids, qa.speculative_cache = qa.utterance_ids[pos:], qa.utterance_ids[:pos], None
        if tail := session.utterance_map().get(qa.utterance_ids[-1]):
            qa.updated_ms = tail.end_ms
        return self._insert_card(session, moved, i + 1, new_title or "", "Topic", qa.updated_ms)

    def merge_with_previous(self, session: InterviewSession, qa_id: str) -> QAGroup | None:
        if (pair := next(((i, q) for i, q in enumerate(session.qa_groups) if q.id == qa_id and i > 0), None)) is None:
            return None
        i, qa = pair
        prev, umap = session.qa_groups[i - 1], session.utterance_map()
        prev.utterance_ids.extend(qa.utterance_ids)
        prev.utterance_ids.sort(key=lambda uid: (umap[uid].start_ms, uid) if uid in umap else (0, uid))
        prev.speculative_cache, prev.updated_ms = None, max(prev.updated_ms, qa.updated_ms)
        _migrate_meta(qa, prev)
        session.qa_groups.pop(i)
        _reindex(session)
        return prev

    def apply_regroup_boundaries(self, session: InterviewSession, boundaries: list[dict[str, Any]]) -> bool:
        warm = set(session.warmup_utterance_ids)
        ordered = [u.id for u in session.utterances if u.id not in warm]
        if not ordered or not boundaries:
            return False
        id_pos, by_pos = {uid: i for i, uid in enumerate(ordered)}, {}
        for item in boundaries:
            if (uid := str(item.get("start_utterance_id", ""))) in id_pos and id_pos[uid] not in by_pos:
                by_pos[id_pos[uid]] = str(item.get("title", "")).strip() or "Discussion Thread"
        if not by_pos:
            return False
        by_pos.setdefault(0, session.qa_groups[0].title if session.qa_groups else "Opening Question")
        starts, old_cards, umap, kind = sorted(by_pos.items()), list(session.qa_groups), session.utterance_map(), _card_kind(session)
        old_by_lead = {qa.utterance_ids[0]: qa for qa in old_cards if qa.utterance_ids}
        rebuilt = [
            _build_card(
                umap, chunk, index=idx + 1, card_kind=kind, title=title,
                card_id=prior.id if (prior := old_by_lead.get(chunk[0])) else None,
            )
            for idx, (s_pos, title) in enumerate(starts)
            if (chunk := ordered[s_pos : (starts[idx + 1][0] if idx + 1 < len(starts) else len(ordered))])
        ]
        if not rebuilt:
            return False
        for card in rebuilt:
            if (prior := old_by_lead.get(card.utterance_ids[0])) and prior.title_source == "manual":
                card.title, card.title_source = prior.title, "manual"
        r_sets = [set(c.utterance_ids) for c in rebuilt]
        for old_i, old_qa in enumerate(old_cards):
            if old_qa.notes.strip() or old_qa.dive_deeper_history:
                o_set = set(old_qa.utterance_ids)
                best = (
                    min(old_i, len(rebuilt) - 1) if not o_set
                    else max(range(len(rebuilt)), key=lambda ri: len(o_set & r_sets[ri]))
                )
                _migrate_meta(old_qa, rebuilt[best])
        session.qa_groups = rebuilt
        return True

    def apply_turn_triage(
        self, session: InterviewSession, plan: TurnTriagePlan, *,
        allow_speaker_mutation: bool = True, allow_card_split: bool = True, force_apply: bool = False,
    ) -> TurnTriageApplyResult:
        res, orig = TurnTriageApplyResult(), session.utterance_map().get(plan.utterance_id)
        if orig is None or not orig.final:
            return res
        segs = _collapse_adjacent_segments(plan.segments) or [TurnSegment(speaker=orig.speaker, text=orig.text)]
        owner, in_warmup = _owner_card(session, orig.id), orig.id in session.warmup_utterance_ids
        is_high = plan.confidence == "high" or force_apply
        wants_split = allow_card_split and plan.card_action == "open_new_card"
        def _defer(kind: Literal["split_mixed_turn", "flip_speaker", "split_card"], **kw: Any) -> TurnTriageApplyResult:
            item = PendingReviewItem(
                utterance_id=orig.id, qa_id=owner.id if owner else None, kind=kind, confidence=plan.confidence, **kw
            )
            for idx, ex in enumerate(session.pending_reviews):
                if ex.utterance_id == orig.id and ex.kind == kind:
                    session.pending_reviews[idx] = item.model_copy(update={"id": ex.id})
                    return TurnTriageApplyResult(queued_review_id=ex.id)
            session.pending_reviews.append(item)
            return TurnTriageApplyResult(queued_review_id=item.id)
        if allow_speaker_mutation and len(segs) >= 2 and _text_overlap_ratio(orig.text, " ".join(s.text for s in segs)) >= 0.60:
            if not is_high:
                return _defer(
                    "split_mixed_turn", suggested_segments=segs, suggested_title=plan.suggested_title,
                    rationale=plan.rationale or "Possible rapid speaker handoff inside one segment.",
                )
            spans = _allocate_segment_spans(orig.start_ms, orig.end_ms, segs)
            created = [
                orig.model_copy(update={
                    "rev": orig.rev + 1, "speaker": segs[0].speaker, "text": segs[0].text,
                    "start_ms": spans[0][0], "end_ms": spans[0][1],
                }),
                *(
                    Utterance(rev=1, final=True, speaker=s.speaker, text=s.text, start_ms=s0, end_ms=s1)
                    for s, (s0, s1) in zip(segs[1:], spans[1:])
                ),
            ]
            for u in created:
                session.upsert_utterance_with_status(u)
            target = owner.utterance_ids if owner else (session.warmup_utterance_ids if in_warmup else None)
            if target is not None:
                pos = target.index(orig.id)
                target[pos + 1 : pos + 1] = [u.id for u in created[1:]]
            if owner is not None:
                owner.updated_ms = max(owner.updated_ms, orig.end_ms)
                _refresh_card_question(session, owner)
            res.mutated, res.speaker_changed, res.split_utterance_ids = True, True, [u.id for u in created]
            ints = [u for u in created if u.speaker == "interviewer"]
            pivot = max(ints, key=lambda u: len(u.text.split())) if ints else created[0]
            title_fallback, can_promote = False, True
        else:
            seg = TurnSegment(speaker=segs[0].speaker, text=orig.text) if allow_speaker_mutation and len(segs) >= 2 else segs[0]
            target_spk: SpeakerRole = seg.speaker if allow_speaker_mutation else orig.speaker
            wants_flip = allow_speaker_mutation and target_spk != orig.speaker
            wants_clean = (
                allow_speaker_mutation and seg.text != orig.text and _text_overlap_ratio(orig.text, seg.text) >= 0.65
            )
            if not is_high and (wants_flip or wants_split):
                return _defer(
                    "flip_speaker" if wants_flip else "split_card",
                    suggested_speaker=target_spk if wants_flip else None,
                    suggested_title=plan.suggested_title if wants_split else "",
                    rationale=plan.rationale or "Low-confidence triage suggestion — confirm to apply.",
                )
            updated = orig
            if wants_flip or wants_clean:
                updated = orig.model_copy(
                    update={"rev": orig.rev + 1, "speaker": target_spk, "text": seg.text if wants_clean else orig.text}
                )
                session.upsert_utterance_with_status(updated)
                res.mutated, res.speaker_changed = True, wants_flip
                if owner is not None:
                    _refresh_card_question(session, owner)
                    if (
                        owner.utterance_ids[:1] == [updated.id] and updated.speaker == "interviewer"
                        and owner.title_source != "manual" and owner.title in ("Introduction & Background", "Discussion Thread")
                    ):
                        owner.title, owner.title_source = make_concise_title(updated.text), "lead"
            created, pivot, title_fallback, can_promote = [updated], updated, True, wants_flip
        if is_high:
            session.pending_reviews = [r for r in session.pending_reviews if r.utterance_id != orig.id]
        if wants_split:
            title = plan.suggested_title or make_concise_title(pivot.text)
            if qa := self._open_card_at_utterance(session, pivot.id, suggested_title=title):
                res.mutated, res.opened_new_qa_id = True, qa.id
            elif title_fallback and owner and owner.title_source != "manual" and owner.utterance_ids[:1] == [pivot.id] and plan.suggested_title:
                owner.title, owner.title_source, res.mutated = plan.suggested_title, "topic", True
        elif in_warmup and not session.qa_groups and can_promote:
            if u := next((u for u in created if _can_open_first(u, len(u.text.split()))), None):
                t = plan.suggested_title or make_concise_title(u.text)
                if qa := self._open_card_at_utterance(session, u.id, suggested_title=t):
                    res.mutated, res.opened_new_qa_id = True, qa.id
        return res

    def flip_utterance_speaker(self, session: InterviewSession, utterance_id: str) -> Utterance | None:
        if (orig := session.utterance_map().get(utterance_id)) is None:
            return None
        flipped: SpeakerRole = "candidate" if orig.speaker == "interviewer" else "interviewer"
        updated = orig.model_copy(update={"rev": orig.rev + 1, "speaker": flipped})
        session.upsert_utterance_with_status(updated)
        session.pending_reviews = [
            r for r in session.pending_reviews if not (r.utterance_id == utterance_id and r.kind == "flip_speaker")
        ]
        if (owner := _owner_card(session, utterance_id)) is not None:
            _refresh_card_question(session, owner)
        return updated

    def resolve_pending_review(
        self, session: InterviewSession, review_id: str, *, accept: bool
    ) -> TurnTriageApplyResult:
        if (rev := next((r for r in session.pending_reviews if r.id == review_id), None)) is None:
            return TurnTriageApplyResult()
        session.pending_reviews = [r for r in session.pending_reviews if r.id != review_id]
        if not accept or (orig := session.utterance_map().get(rev.utterance_id)) is None:
            return TurnTriageApplyResult(mutated=True)
        if rev.kind == "split_mixed_turn" and rev.suggested_segments:
            segs, title = rev.suggested_segments, rev.suggested_title
            action: Literal["keep_in_current", "open_new_card"] = "open_new_card" if title else "keep_in_current"
        elif rev.kind == "flip_speaker" and rev.suggested_speaker:
            segs, action, title = [TurnSegment(speaker=rev.suggested_speaker, text=orig.text)], "keep_in_current", ""
        else:
            segs, action = [TurnSegment(speaker=orig.speaker, text=orig.text)], "open_new_card"
            title = rev.suggested_title or make_concise_title(orig.text)
        plan = TurnTriagePlan(
            utterance_id=orig.id, segments=segs, card_action=action, suggested_title=title,
            confidence="high", rationale=rev.rationale,
        )
        return self.apply_turn_triage(
            session, plan, allow_speaker_mutation=True, allow_card_split=True, force_apply=True
        )

    def _open_card_at_utterance(
        self, session: InterviewSession, utterance_id: str, *, suggested_title: str
    ) -> QAGroup | None:
        if (owner := _owner_card(session, utterance_id)) is not None:
            return self.split_utterance_to_new_card(session, owner.id, utterance_id, new_title=suggested_title)
        if utterance_id not in session.warmup_utterance_ids:
            return None
        pos = session.warmup_utterance_ids.index(utterance_id)
        moved, session.warmup_utterance_ids = session.warmup_utterance_ids[pos:], session.warmup_utterance_ids[:pos]
        return self._insert_card(session, moved, 0, suggested_title, "Opening Question")
