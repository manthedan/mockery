from __future__ import annotations

import contextlib
import json
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator, Field, create_model

from .levels import DEFAULT_LEVEL, normalize_level
from .models import _id_f, _list_f, _now_ms, atomic_write_private, ensure_private_dir, short_id
from .redactor import RampartRedactor

_LevelStr = Annotated[str, BeforeValidator(lambda v: normalize_level(v) or DEFAULT_LEVEL)]

def _mask_pii_preview(value: str, label: str) -> str:
    if not (raw := re.sub(r"\s+", " ", (value or "").strip())):
        return "••••"
    if label == "EMAIL" and "@" in raw:
        local, domain = raw.split("@", 1)
        parts = domain.split(".")
        return f"{f'{local[0]}•••' if local else '•••'}@{f'{parts[0][:1]}•••.{parts[-1]}' if len(parts) >= 2 else '•••'}"
    if label in ("PHONE", "SSN", "CREDIT_CARD"):
        d, is_phone = re.sub(r"\D", "", raw), label == "PHONE"
        return f"{'•••-•••-' if is_phone else '••••'}{d[-4:]}" if len(d) >= 4 else ("•••-••••" if is_phone else "••••")
    if label == "URL":
        m = re.match(r"^(https?://)?([^/]+)", raw, flags=re.IGNORECASE)
        return f"{m.group(2) if m else raw[:14]}/•••"
    words = raw.split(" ")
    return " ".join(f"{w[0]}{'•' * min(4, max(1, len(w) - 1))}" for w in words[:4] if w) + (" …" if len(words) > 4 else "")

ResumeRedactionPrefs = create_model(
    "ResumeRedactionPrefs", __module__=__name__, keep_location=(bool, True), hide_employers_and_schools=(bool, False),
    custom_terms=(list[str], _list_f()), unredacted_values=(list[str], _list_f()), use_rampart=(bool, True),
)
ResumeProfile = create_model(
    "ResumeProfile", __module__=__name__, filename=(str, ""), raw_text=(str, ""), redacted_text=(str, ""),
    spans=(list[dict[str, Any]], _list_f()), engine=(str, "rules_only"),
    entity_counts=(dict[str, int], Field(default_factory=dict)), redacted_count=(int, 0), total_detected=(int, 0),
    prefs=(ResumeRedactionPrefs, Field(default_factory=ResumeRedactionPrefs)), updated_at_ms=(int, Field(default_factory=_now_ms)),
)
JobListingProfile = create_model(
    "JobListingProfile", __module__=__name__, id=(str, _id_f("jd")), title=(str, "Target Role"), company=(str, ""),
    url=(str, ""), text=(str, ""), target_level=(_LevelStr, DEFAULT_LEVEL), created_at_ms=(int, Field(default_factory=_now_ms)),
)
CandidateProfileState = create_model(
    "CandidateProfileState", __module__=__name__, resume=(ResumeProfile | None, None),
    job_listings=(list[JobListingProfile], _list_f()), active_jd_id=(str | None, None),
)

class StaleResumeDocumentError(ValueError):
    """Raised when a caller uses a superseded resume preview."""

class CandidateProfileStore:
    """Stores candidate resume (0600 on disk; only redacted text leaves locally) and target job listings."""

    def __init__(self, profiles_dir: Path, redactor: RampartRedactor) -> None:
        self.profiles_dir = ensure_private_dir(profiles_dir)
        self.profile_path, self.redactor = self.profiles_dir / "profile.json", redactor
        self._lock, self._prefs_lock, self._resume_revision = threading.Lock(), threading.Lock(), 0
        self._state = self._load()
        self._active_doc_token: str | None = short_id("doc") if self._state.resume is not None else None
    def _load(self) -> CandidateProfileState:
        with contextlib.suppress(Exception):
            loaded = CandidateProfileState.model_validate(json.loads(self.profile_path.read_text(encoding="utf-8")))
            if loaded.active_jd_id and all(jd.id != loaded.active_jd_id for jd in loaded.job_listings):
                loaded.active_jd_id = loaded.job_listings[0].id if loaded.job_listings else None
            return loaded
        return CandidateProfileState()
    def _save_locked(self) -> None:
        atomic_write_private(self.profile_path, self._state.model_dump_json(indent=2).encode("utf-8"))
    @property
    def state(self) -> CandidateProfileState:
        return self._state
    def active_jd(self) -> JobListingProfile | None:
        with self._lock:
            jds = self._state.job_listings
            return next((j for j in jds if j.id == self._state.active_jd_id), jds[0] if jds else None)
    def preview_version(self) -> dict[str, Any]:
        with self._lock:
            return {"doc_id": self._active_doc_token, "revision": self._resume_revision if self._state.resume else None}

    def _check_preview(self, doc_id: str | None, revision: int | None) -> None:
        if doc_id != self._active_doc_token or revision != (self._resume_revision if self._state.resume else None):
            raise StaleResumeDocumentError("Resume changed. Review the latest redaction preview and try again.")

    def resume_for_llm(self, *, is_local_llm: bool = False, preview: tuple[str | None, int | None] | None = None) -> str:
        with self._lock:
            if preview is not None:
                self._check_preview(*preview)
            r = self._state.resume
            return (r.redacted_text or "")[:12_000] if r and r.raw_text.strip() else ""
    def _redact_profile(self, filename: str, raw_text: str, prefs: ResumeRedactionPrefs) -> ResumeProfile:
        res = self.redactor.redact(raw_text, **prefs.model_dump())
        return ResumeProfile(
            filename=filename or "resume.txt", raw_text=raw_text, prefs=prefs, redacted_text=res.redacted_text, spans=res.spans,
            engine=res.engine, entity_counts=res.entity_counts, redacted_count=res.redacted_count, total_detected=res.total_detected,
        )
    def set_resume(self, *, filename: str, raw_text: str, prefs: ResumeRedactionPrefs | None = None) -> ResumeProfile | None:
        doc_token = short_id("doc")
        with self._lock:
            self._resume_revision += 1
            rev, r = self._resume_revision, self._state.resume
            eff = prefs if prefs is not None else (r.prefs.model_copy(update={"unredacted_values": []}) if r else ResumeRedactionPrefs())
        profile = self._redact_profile(filename, raw_text, eff)
        with self._lock:
            if self._resume_revision != rev:
                return self._state.resume
            self._state.resume, self._active_doc_token = profile, doc_token
            self._save_locked()
            return profile
    def _apply_prefs_change(
        self, compute_prefs: Callable[[ResumeProfile], ResumeRedactionPrefs | None],
        *, expected_doc_id: str | None = None, revision: int | None = None, raise_on_stale: bool = False,
    ) -> ResumeProfile | None:
        with self._prefs_lock:
            with self._lock:
                r, doc_token = self._state.resume, self._active_doc_token
                if r is None or doc_token is None:
                    return None
                if expected_doc_id is not None:
                    self._check_preview(expected_doc_id, revision)
                if (next_prefs := compute_prefs(r)) is None:
                    return None
                rev, filename, raw_text = self._resume_revision, r.filename, r.raw_text
            profile = self._redact_profile(filename, raw_text, next_prefs)
            with self._lock:
                if self._resume_revision != rev or self._active_doc_token != doc_token or self._state.resume is None:
                    if raise_on_stale:
                        raise StaleResumeDocumentError("Resume was updated while toggling redaction — refresh first.")
                    return self._state.resume
                self._resume_revision += 1
                self._state.resume = profile
                self._save_locked()
                return profile
    def update_redaction_prefs(
        self, prefs: ResumeRedactionPrefs, *, expected_doc_id: str | None = None, revision: int | None = None,
    ) -> ResumeProfile | None:
        return self._apply_prefs_change(
            lambda r: r.prefs.model_copy(update=prefs.model_dump(exclude_unset=True, exclude={"unredacted_values"})),
            expected_doc_id=expected_doc_id, revision=revision, raise_on_stale=expected_doc_id is not None,
        )
    def refresh_resume_redaction(self) -> ResumeProfile | None:
        return self._apply_prefs_change(lambda r: r.prefs.model_copy(deep=True))
    def toggle_span_redaction(self, span_id: str, *, expected_doc_id: str | None = None, revision: int | None = None) -> ResumeProfile | None:
        def _toggle(r: ResumeProfile) -> ResumeRedactionPrefs | None:
            if (span := next((sp for sp in r.spans if sp.get("id") == span_id), None)) is None:
                return None
            orig, cur = str(span.get("original") or ""), list(r.prefs.unredacted_values)
            norm = re.sub(r"\s+", " ", orig.strip()).lower()
            idx = next((i for i, v in enumerate(cur) if re.sub(r"\s+", " ", v.strip()).lower() == norm), -1)
            cur.pop(idx) if idx >= 0 else cur.append(orig)
            return r.prefs.model_copy(update={"unredacted_values": cur})
        return self._apply_prefs_change(_toggle, expected_doc_id=expected_doc_id, revision=revision, raise_on_stale=True)
    def clear_resume(self, *, expected_doc_id: str | None = None, revision: int | None = None) -> None:
        with self._lock:
            if expected_doc_id is not None:
                self._check_preview(expected_doc_id, revision)
            self._resume_revision += 1
            self._active_doc_token = self._state.resume = None
            self._save_locked()
    def add_job_listing(
        self, *, title: str, company: str = "", url: str = "", text: str, target_level: str = DEFAULT_LEVEL
    ) -> JobListingProfile:
        clean_url = url.strip()
        with self._lock:
            jds = self._state.job_listings
            idx = next((i for i, j in enumerate(jds) if clean_url and j.url == clean_url), -1)
            ex = jds[idx] if idx >= 0 else None
            jd = JobListingProfile(
                id=ex.id if ex else short_id("jd"), title=title.strip() or (ex.title if ex else "Target Role"),
                company=company.strip(), url=clean_url, text=text.strip()[:20_000],
                target_level=target_level or (ex.target_level if ex else DEFAULT_LEVEL),
            )
            self._state.job_listings = ([*jds[:idx], jd, *jds[idx + 1 :]] if idx >= 0 else [jd, *jds][:20])
            self._state.active_jd_id = jd.id
            self._save_locked()
            return jd
    def select_job_listing(self, jd_id: str | None) -> JobListingProfile | None:
        with self._lock:
            if jd_id and (jd := next((j for j in self._state.job_listings if j.id == jd_id), None)) is None:
                return None
            self._state.active_jd_id = jd.id if jd_id else None
            self._save_locked()
            return jd if jd_id else None
    def delete_job_listing(self, jd_id: str) -> bool:
        with self._lock:
            rem = [j for j in self._state.job_listings if j.id != jd_id]
            if len(rem) == len(self._state.job_listings):
                return False
            self._state.job_listings = rem
            if self._state.active_jd_id == jd_id:
                self._state.active_jd_id = rem[0].id if rem else None
            self._save_locked()
            return True
    def public_dict(self) -> dict[str, Any]:
        with self._lock:
            r = self._state.resume
            spans = [
                {"id": sp.get("id", ""), "placeholder": sp.get("placeholder", ""), "label": (lbl := str(sp.get("label") or "PII")),
                 "source": sp.get("source", ""), "active": (act := bool(sp.get("active", True))),
                 "display_value": _mask_pii_preview(orig, lbl) if act else orig}
                for sp in (r.spans if r else ()) for orig in (str(sp.get("original") or ""),)
            ]
            resume_dict = None if r is None else {
                **r.model_dump(exclude={"raw_text", "spans"}), "doc_id": self._active_doc_token or "", "revision": self._resume_revision,
                "char_count": len(r.raw_text), "spans": spans,
            }
            from .state_machines import derive_resume_redaction_state, validate_profile_invariants
            st = derive_resume_redaction_state(has_resume=r is not None, engine=r.engine if r else "")
            vios = validate_profile_invariants(self._state)
            return {
                "resume": resume_dict, "job_listings": [j.model_dump() for j in self._state.job_listings],
                "active_jd_id": self._state.active_jd_id, "rampart": self.redactor.status_dict(),
                "state_machines": {"resume_redaction": {"state": st.value}, "invariants_ok": not vios, "invariant_violations": vios},
            }
