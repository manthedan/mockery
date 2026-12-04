from __future__ import annotations

import asyncio
import contextlib
import hashlib
import html
import io
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import unicodedata
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from html.parser import HTMLParser
from itertools import takewhile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse
from xml.etree import ElementTree as ET

import httpx
import numpy as np

from .downloads import (
    DownloadProgress, filter_supported_kwargs, hf_hub_dir, hf_repo_delete,
    make_hf_progress_tqdm_class, raise_if_cancelled,
)
from .tts import optimal_ort_threads

logger = logging.getLogger("mockery.redactor")
RAMPART_REPO_ID, RAMPART_APPROX_MB = "nationaldesignstudio/rampart", 15
RAMPART_FILES = ("onnx/model_q4.onnx", "tokenizer.json", "config.json")
MAX_DOCX_XML_BYTES, MAX_JD_FETCH_BYTES, MAX_SPAN_CACHE_ENTRIES = 10 << 20, 1_500_000, 8
LOCATION_LABELS, NAME_LABELS = {"CITY", "STATE", "ZIP_CODE"}, {"GIVEN_NAME", "SURNAME", "PERSON_NAME"}
ADDRESS_LABELS = {"BUILDING_NUMBER", "STREET_NAME", "SECONDARY_ADDRESS", "STREET_ADDRESS"}
CONTACT_DETAIL_NAMES = {
    "EMAIL": "email address", "PHONE": "phone number", "SSN": "Social Security number", "CREDIT_CARD": "card number",
}
_PDF_LIGATURES = str.maketrans(
    {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "ft", "\ufb06": "st"}
)
_TECH_STOPWORDS = frozenset((
    "summary|experience|education|skills|projects|publications|certifications|awards|languages|technologies|frameworks|"
    "tools|interests|leadership|work experience|technical skills|professional experience|selected projects|open source|"
    "profile|engineering projects|independent work|personal projects|side projects|additional experience|"
    "relevant experience|core competencies|react|typescript|javascript|python|golang|rust|java|kubernetes|docker|"
    "postgres|postgresql|redis|graphql|aws|gcp|azure|linux|macos|ios|android|next.js|node.js|fastapi|pytorch|"
    "tensorflow|mlx|onnx|sql|present|current|remote|hybrid|full-stack|backend|frontend|software engineer|"
    "senior software engineer|staff software engineer|principal engineer|engineering manager|tech lead|"
    "software developer|product manager|data scientist|machine learning engineer|bachelor|master|b.s.|m.s.|ph.d.|phd|"
    "bs|ms|ba|ma|computer science|electrical engineering|mathematics|gpa"
).split("|"))
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b")
_URL_RE = re.compile(
    r"(?i)(?:https?://[^\s<>()\"'\],;]+|\b(?:www\.|linkedin\.com/in/|github\.com/|gitlab\.com/"
    r"|x\.com/|twitter\.com/|bsky\.app/profile/)[^\s<>()\"'\],;]+)"
)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)")
_DATE_RANGE_RE = re.compile(
    r"(?i)(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\s*(?:[-–—]|to)\s*"
    r"(?:Present|Current|Now|(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?(?:19|20)\d{2})"
)
_ROLE_WORDS_RE = re.compile(
    r"(?i)\b(?:engineer|developer|architect|manager|director|lead|founder|co-founder|cto|vp|"
    r"intern|scientist|researcher|analyst|designer|consultant|specialist|administrator|sre|devops)\b"
)
_US_STATES = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|"
    "NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
)
_SIMPLE_RULES: tuple[tuple[str, re.Pattern[str], int, str], ...] = (
    ("EMAIL", _EMAIL_RE, 0, ""), ("URL", _URL_RE, 0, ".,;:)>]}"), ("PHONE", _PHONE_RE, 0, ""),
    *((lbl, re.compile(pat), g, "") for lbl, pat, g in (
        ("SSN", r"\b(?!000|666|9\d\d)\d{3}[-\s](?!00)\d{2}[-\s](?!0000)\d{4}\b", 0),
        ("IP_ADDRESS", r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b", 0),
        ("STREET_ADDRESS", r"\b\d{1,6}[ \t]+(?:[NSEW]\.?[ \t]+)?[A-Z][A-Za-z0-9'.\-]+(?:[ \t]+[A-Z][A-Za-z0-9'.\-]+){0,3}"
         r"[ \t]+(?:St(?:reet)?|Ave(?:nue)?|Blvd|Boulevard|Rd|Road|Dr(?:ive)?|Ln|Lane|Ct|Court|Way|Pl(?:ace)?"
         r"|Pkwy|Parkway|Cir(?:cle)?|Ter(?:race)?)\.?(?:,?[ \t]*(?:Apt|Suite|Ste|Unit|#)[ \t]*[A-Za-z0-9\-]+)?\b", 0),
        ("ZIP_CODE", r"\b(?:[A-Z]{2})[ \t]+(\d{5}(?:-\d{4})?)\b", 1),
        ("CITY", rf"\b[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)?,[ \t]*(?:{_US_STATES})\b", 0),
    )),
)
_EXTRA_CONTACT_RULES = tuple(
    (lbl, re.compile(pat), g) for lbl, pat, g in (
        ("PHONE", r"(?<![\w+])\+(?:\d[ \t().\-]?){7,14}\d(?!\w)", 0),
        ("PHONE", r"(?i)\b(?:call|text|phone|tel|telephone|mobile|cell|whatsapp)\b(?:[ \t]+(?:me|us|him|her|them))?"
         r"(?:[ \t]+(?:at|on))?[ \t:#]*(\d{10,11})\b", 1),
        ("SSN", r"(?i)\b(?:ssn|social security(?:[ \t]+(?:number|no\.?))?)\b[ \t:#]*(?:is[ \t]+)?(\d{9})\b", 1),
    )
)
_WS_RE = re.compile(r"\s+")
_NAME_TOKEN_PUNCT = frozenset("'.-’")
_NAME_PARTICLES = frozenset("al ben bin da de del della di du el ibn la le mac mc van von".split())
_ATS_FOOTER_MARKERS = (
    "create a job alert", "agreement to arbitrate", "for government reporting purposes",
    "equal employment opportunity policy", "equal opportunity employer", "voluntary self-identification",
    "apply for this job", "powered by greenhouse",
)


def _unicode_equiv_word_pattern(word: str) -> str:
    return "".join(
        f"(?:{re.escape(c)}|{re.escape(n)})" if (n := unicodedata.normalize("NFD", c)) != c else re.escape(c)
        for c in unicodedata.normalize("NFC", word)
    )

def _is_name_token(word: str) -> bool:
    n = unicodedata.normalize("NFC", word)
    return 2 <= len(n) <= 25 and n[0].isalpha() and n[0].isupper() and all(
        c.isalpha() or c in _NAME_TOKEN_PUNCT or unicodedata.category(c) == "Mn" for c in n[1:]
    )

def _luhn_valid(digits: str) -> bool:
    return 13 <= len(digits) <= 19 and digits.isdigit() and (
        sum((d * 2 - 9 if d > 4 else d * 2) if i % 2 else d for i, d in enumerate(map(int, digits[::-1]))) % 10 == 0
    )

def _normalize_ws(text: str) -> str:
    cleaned = text.translate(_PDF_LIGATURES).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", cleaned)).strip()

def extract_document_text(filename: str, raw_bytes: bytes) -> str:
    """Extract readable plain text from PDF, DOCX, TXT, MD, or RTF bytes entirely locally."""
    if not raw_bytes:
        return ""
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf" or raw_bytes[:4] == b"%PDF":
        from pypdf import PdfReader
        try:
            pages = [t.strip() for p in PdfReader(io.BytesIO(raw_bytes)).pages if (t := p.extract_text() or "").strip()]
            return _normalize_ws("\n\n".join(pages))
        except Exception as exc:
            raise ValueError(f"Could not read PDF file (it may be corrupted or password-protected): {exc}") from exc
    if ext == ".docx" or raw_bytes[:2] == b"PK":
        with contextlib.suppress(zipfile.BadZipFile, ET.ParseError), zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "word/document.xml" in zf.namelist():
                with zf.open("word/document.xml") as zf_xml:
                    xml_bytes = zf_xml.read(MAX_DOCX_XML_BYTES + 1)
                if len(xml_bytes) > MAX_DOCX_XML_BYTES:
                    raise ValueError("DOCX document XML exceeds safe decompression size limit.")
                return _normalize_ws("\n".join(
                    ln for p in ET.fromstring(xml_bytes).iter() if p.tag.endswith("}p")
                    if (ln := "".join(n.text for n in p.iter() if n.tag.endswith("}t") and n.text).strip())
                ))
    decoded = raw_bytes.decode("utf-8", errors="replace")
    if ext == ".rtf" or decoded.lstrip().startswith("{\\rtf"):
        decoded = re.sub(r"[{}]", " ", re.sub(r"\\[a-z]+-?\d* ?", " ", decoded))
    return _normalize_ws(decoded)

def _resolve_public_http_url(url: str) -> tuple[str, str, int, str]:
    """Validate URL scheme/host, resolve DNS once, ensure every IP is public, and return a pinned IP."""
    p = urlparse(clean := (url or "").strip())
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError("Please provide a valid http:// or https:// job listing URL.")
    if p.username or p.password:
        raise ValueError("Refusing to fetch URLs containing embedded credentials.")
    host, port = p.hostname.lower().strip("[]"), p.port or (443 if p.scheme == "https" else 80)
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        raise ValueError("Refusing to fetch private or local network URLs.")
    try:
        ips = [sockaddr[0] for *_, sockaddr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{host}': {exc}") from exc
    if not ips:
        raise ValueError(f"Hostname '{host}' resolved to no addresses.")
    if any(not ipaddress.ip_address(ip).is_global for ip in ips):
        raise ValueError("Refusing to fetch private or non-public IP address.")
    return clean, host, port, ips[0]


class _JobHTMLParser(HTMLParser):
    _SKIP = frozenset("script style noscript svg iframe form nav footer button select option".split())
    _BLOCK = frozenset("p div section article h1 h2 h3 h4 li br tr".split())
    _PREFIX = {"h1": "\n\n## ", "h2": "\n\n## ", "h3": "\n\n## ", "li": "\n- "}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title, self._in_title, self._skip, self._chunks = "", False, 0, []

    def _tag(self, tag: str, closing: bool) -> None:
        if (t := tag.lower()) in self._SKIP:
            self._skip = max(0, self._skip - 1) if closing else self._skip + 1
        elif t == "title" and (closing or not self._skip):
            self._in_title = not closing
        elif not self._skip and (t in self._BLOCK or (not closing and t in self._PREFIX)):
            self._chunks.append("\n" if closing else self._PREFIX.get(t, "\n"))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._tag(tag, False)

    def handle_endtag(self, tag: str) -> None:
        self._tag(tag, True)

    def handle_data(self, data: str) -> None:
        if not self._skip:
            if self._in_title:
                self.title += data
            elif (cleaned := _WS_RE.sub(" ", data)).strip():
                self._chunks.append(cleaned)

    def get_text(self) -> str:
        lines = [ln for raw in "".join(self._chunks).splitlines() if (ln := raw.strip()) not in ("##", "-")]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def clean_job_listing_text(raw_text: str) -> str:
    """Trim noisy ATS application forms, arbitration clauses, and EEO survey boilerplate."""
    text = _normalize_ws(html.unescape(raw_text or ""))
    kept = [
        ln for ln in takewhile(lambda s: not any(m in s.lower() for m in _ATS_FOOTER_MARKERS), text.splitlines())
        if ln.strip().lower() not in ("back to jobs", "apply", "apply now")
    ]
    cleaned = "\n".join(kept).strip()
    return cleaned if len(cleaned) >= 120 else text

def parse_job_title_and_company(title_raw: str, url: str = "", text: str = "") -> tuple[str, str]:
    title, company = _WS_RE.sub(" ", (title_raw or "")).strip(), ""
    for pat in (r"(?i)^Job Application for\s+(.+?)\s+at\s+(.+)$", r"(?i)^(.+?)\s+(?:at|@)\s+(.+?)(?:\s*[|\-–].*)?$"):
        if m := re.match(pat, title):
            return m[1].strip(), m[2].strip()
    for sep in (" | ", " - ", " — ", " – "):
        if sep in title and len(parts := [p.strip() for p in title.split(sep) if p.strip()]) >= 2:
            return parts[0], parts[1]
    if url:
        p = urlparse(url)
        host, segs = (p.hostname or "").lower(), [seg for seg in p.path.split("/") if seg]
        if segs and any(dom in host for dom in ("greenhouse.io", "lever.co", "ashbyhq.com")):
            company = segs[0].replace("-", " ").title()
    if not title and text:
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), "")[:90] or "Target Role"
    return title or "Target Role", company

async def fetch_job_listing(url: str, *, timeout: float = 12.0) -> dict[str, Any]:
    """Fetch and clean a public job listing URL with pinned-IP SSRF protection on initial URL and redirects."""
    current_url, host, port, pinned_ip = await asyncio.to_thread(_resolve_public_http_url, url)
    hdrs = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Mockery/0.2",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
    }
    body_bytes, content_type, encoding = bytearray(), "", "utf-8"
    async with asyncio.timeout(timeout + 3.0), httpx.AsyncClient(
        timeout=timeout, follow_redirects=False, trust_env=False
    ) as client:
        for hop in range(5):
            p = urlparse(current_url)
            dflt, ip_h = (443 if p.scheme == "https" else 80), (f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip)
            pinned = urlunparse((p.scheme, f"{ip_h}:{port}" if port != dflt else ip_h, p.path or "/", p.params, p.query, ""))
            ext = {"sni_hostname": host} if p.scheme == "https" else None
            async with client.stream(
                "GET", pinned, headers={**hdrs, "Host": f"{host}:{port}" if port != dflt else host}, extensions=ext
            ) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    if not (loc := resp.headers.get("location")):
                        raise RuntimeError(f"Job page returned redirect HTTP {resp.status_code} without Location")
                    if hop == 4:
                        raise RuntimeError("Job listing URL exceeded maximum redirect limit.")
                    current_url, host, port, pinned_ip = await asyncio.to_thread(
                        _resolve_public_http_url, urljoin(current_url, loc)
                    )
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Job page returned HTTP {resp.status_code}")
                content_type, encoding = (resp.headers.get("content-type") or "").lower(), resp.encoding or "utf-8"
                async for chunk in resp.aiter_bytes(chunk_size=16_384):
                    if (rem := MAX_JD_FETCH_BYTES - len(body_bytes)) <= 0:
                        break
                    body_bytes.extend(chunk[:rem])
                break
    body = body_bytes.decode(encoding, errors="replace")[:400_000]
    title_raw, text_src = "", body
    if "html" in content_type or "<html" in body[:500].lower():
        (parser := _JobHTMLParser()).feed(body)
        title_raw, text_src = parser.title, parser.get_text()
    cleaned_text = clean_job_listing_text(text_src)
    role_title, company = parse_job_title_and_company(title_raw, url=current_url, text=cleaned_text)
    return {"url": current_url, "title": role_title, "company": company, "text": cleaned_text[:20_000]}


@dataclass
class DetectedSpan:
    start: int
    end: int
    label: str
    source: str
    original: str = ""
    placeholder: str = ""
    active: bool = True
    span_id: str = ""

@dataclass
class RedactionResult:
    redacted_text: str
    spans: list[dict[str, Any]] = field(default_factory=list)
    engine: str = "rules_only"
    rampart_installed: bool = False
    entity_counts: dict[str, int] = field(default_factory=dict)
    redacted_count: int = 0
    total_detected: int = 0

def _normalize_for_rampart(text: str) -> tuple[str, list[int]]:
    pairs = [
        (d.lower(), i) for i, ch in enumerate(text)
        for d in unicodedata.normalize("NFKD", ch) if unicodedata.category(d) != "Mn"
    ]
    return "".join(c for c, _ in pairs), [i for _, i in pairs]

def _canon_label(label: str) -> str:
    return "PERSON_NAME" if label in NAME_LABELS else ("STREET_ADDRESS" if label in ADDRESS_LABELS else label)


class RampartRedactor:
    """Hybrid local PII redactor: deterministic regex/Luhn rules + optional Rampart ONNX + org/custom terms."""

    def __init__(self) -> None:
        self._lock, self._input_names, self._span_cache = threading.Lock(), set(), OrderedDict()
        self._session = self._tokenizer = self._id2label = self._last_error = None
        self._cached_paths_key = self._cached_paths = None

    def _local_files_paths(self) -> dict[str, Path] | None:
        hub_dir = hf_hub_dir()
        cache_key = str(hub_dir)
        if self._cached_paths and self._cached_paths_key == cache_key and all(p.is_file() for p in self._cached_paths.values()):
            return self._cached_paths
        self._cached_paths = self._cached_paths_key = None
        repo_dir = hub_dir / f"models--{RAMPART_REPO_ID.replace('/', '--')}"
        if (snaps := repo_dir / "snapshots").is_dir():
            cands: list[Path] = []
            with contextlib.suppress(OSError):
                if rev := (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip():
                    cands.append(snaps / rev)
            with contextlib.suppress(OSError), os.scandir(snaps) as it:
                cands.extend(p for e in it if e.is_dir() and (p := Path(e.path)) not in cands)
            for snap in cands:
                if all((snap / rel).is_file() for rel in RAMPART_FILES):
                    self._cached_paths, self._cached_paths_key = {rel: snap / rel for rel in RAMPART_FILES}, cache_key
                    return self._cached_paths
        if not repo_dir.is_dir():
            return None
        with contextlib.suppress(Exception):
            from huggingface_hub import hf_hub_download
            self._cached_paths = {rel: Path(hf_hub_download(RAMPART_REPO_ID, rel, local_files_only=True)) for rel in RAMPART_FILES}
            self._cached_paths_key = cache_key
            return self._cached_paths
        return None

    def is_downloaded(self) -> bool:
        return self._local_files_paths() is not None

    def status_dict(self) -> dict[str, Any]:
        dl = self.is_downloaded()
        return {
            "repo_id": RAMPART_REPO_ID, "installed": dl, "loaded": self._session is not None,
            "ready": dl and self._last_error is None, "size_mb": RAMPART_APPROX_MB, "error": self._last_error,
        }

    def ensure_downloaded(self, *, on_progress: Any = None, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        from huggingface_hub import hf_hub_download
        tqdm_cls = (
            make_hf_progress_tqdm_class(on_progress, approx_total_bytes=RAMPART_APPROX_MB << 20, cancel_event=cancel_event)
            if (on_progress is not None or cancel_event is not None) else None
        )
        kw = filter_supported_kwargs(hf_hub_download, {"tqdm_class": tqdm_cls}) if tqdm_cls else {}
        for rel in RAMPART_FILES:
            raise_if_cancelled(cancel_event)
            hf_hub_download(RAMPART_REPO_ID, rel, **kw)
        raise_if_cancelled(cancel_event)
        if on_progress:
            on_progress(DownloadProgress(phase="loading", percent=100.0, cancellable=False).to_dict())
        with self._lock:
            self._cached_paths = self._cached_paths_key = None
        if not self._ensure_loaded():
            raise RuntimeError(self._last_error or "Rampart ONNX model downloaded but failed to initialize.")
        return self.status_dict()

    def delete_cache(self) -> bool:
        with self._lock:
            self._session = self._tokenizer = self._id2label = self._cached_paths = self._cached_paths_key = None
            self._input_names = set()
            self._span_cache.clear()
        return hf_repo_delete(RAMPART_REPO_ID)

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if not (paths := self._local_files_paths()):
            return False
        with self._lock:
            if self._session is not None:
                return True
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
                tok = Tokenizer.from_file(str(paths["tokenizer.json"]))
                tok.enable_truncation(max_length=512, stride=64)
                cfg = json.loads(paths["config.json"].read_text(encoding="utf-8"))
                opts = ort.SessionOptions()
                opts.intra_op_num_threads, opts.inter_op_num_threads = optimal_ort_threads(), 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(str(paths["onnx/model_q4.onnx"]), sess_options=opts, providers=["CPUExecutionProvider"])
                self._tokenizer, self._id2label = tok, {int(k): str(v) for k, v in cfg["id2label"].items()}
                self._input_names, self._session, self._last_error = {i.name for i in sess.get_inputs()}, sess, None
                return True
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("Failed to load Rampart ONNX model: %s", exc)
                return False

    def _run_rampart_onnx(self, text: str) -> list[DetectedSpan]:
        if not text.strip() or not self._ensure_loaded():
            return []
        cache_key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._lock:
            sess, tok, id2label = self._session, self._tokenizer, self._id2label
            input_names = set(self._input_names) if self._input_names else None
            if sess is None or tok is None or id2label is None:
                return []
            if (cached := self._span_cache.get(cache_key)) is not None:
                self._span_cache.move_to_end(cache_key)
                return [DetectedSpan(s, e, lbl, src) for s, e, lbl, src in cached]
        norm_text, idx_map = _normalize_for_rampart(text)
        if not norm_text:
            return []
        input_names = input_names or {i.name for i in sess.get_inputs()}
        enc, raw_spans = tok.encode(norm_text), []
        for sub in [enc, *(getattr(enc, "overflowing", None) or [])]:
            if not sub.ids:
                continue
            feeds = {
                "input_ids": np.array([sub.ids], dtype=np.int64),
                "attention_mask": np.array([sub.attention_mask], dtype=np.int64),
                **({"token_type_ids": np.array([sub.type_ids], dtype=np.int64)} if "token_type_ids" in input_names else {}),
            }
            cur = [None, -1, -1]

            def _flush() -> None:
                lbl, cs, ce = cur
                if lbl is not None and 0 <= cs < ce <= len(idx_map):
                    o_end = idx_map[ce - 1] + 1
                    while o_end < len(text) and unicodedata.category(text[o_end]) == "Mn":
                        o_end += 1
                    raw_spans.append(DetectedSpan(idx_map[cs], o_end, _canon_label(lbl), "rampart"))
                cur[:] = [None, -1, -1]

            for (s, e), lid in zip(sub.offsets, np.argmax(sess.run(None, feeds)[0][0], axis=-1)):
                tag = id2label.get(int(lid), "O")
                if s >= e or tag == "O":
                    _flush()
                    continue
                prefix, ent = tag.split("-", 1) if "-" in tag else ("B", tag)
                crossed = cur[0] is not None and 0 <= cur[2] <= s <= len(norm_text) and "\n" in norm_text[cur[2] : s]
                if prefix == "B" or cur[0] != ent or s > cur[2] + 1 or crossed:
                    _flush()
                    cur[:] = [ent, s, e]
                else:
                    cur[2] = max(cur[2], e)
            _flush()
        repaired: list[DetectedSpan] = []
        for sp in sorted(raw_spans, key=lambda sp: (sp.start, -sp.end)):
            if not (frag := text[sp.start : sp.end].strip()) or frag.lower() in _TECH_STOPWORDS:
                continue
            if repaired and repaired[-1].label == sp.label:
                prev, gap = repaired[-1], text[repaired[-1].end : sp.start]
                if sp.start <= prev.end or (0 < len(gap) <= 2 and all(c in " -'." for c in gap)):
                    prev.end = max(prev.end, sp.end)
                    continue
            repaired.append(sp)
        cleaned = [
            sp for sp in repaired if len(frag := text[sp.start : sp.end].strip()) > 1
            and not (sp.label == "PERSON_NAME" and (
                frag.lower() in _TECH_STOPWORDS or (
                    len(ws := frag.split()) >= 2 and ws[0][0].islower() and ws[0].lower() not in _NAME_PARTICLES
                    and any(w[0].isupper() for w in ws[1:] if w)
                )
            ))
            and not (sp.label == "ZIP_CODE" and (
                "." in frag or text[sp.end : sp.end + 1] == "%" or sum(c.isdigit() for c in frag) < 3
                or not re.match(r"^[A-Za-z0-9][A-Za-z0-9 \-]{3,10}$", frag)
            ))
        ]
        with self._lock:
            self._span_cache[cache_key] = tuple((sp.start, sp.end, sp.label, sp.source) for sp in cleaned)
            self._span_cache.move_to_end(cache_key)
            while len(self._span_cache) > MAX_SPAN_CACHE_ENTRIES:
                self._span_cache.popitem(last=False)
        return cleaned

    def _run_deterministic_rules(self, text: str) -> list[DetectedSpan]:
        spans = [
            DetectedSpan(m.start(g), m.start(g) + len(text[m.start(g) : m.end(g)].rstrip(rs)) if rs else m.end(g), lbl, "rules")
            for lbl, pat, g, rs in _SIMPLE_RULES for m in pat.finditer(text)
        ]
        spans.extend(
            DetectedSpan(m.start(), m.start() + len(m[0].rstrip(" -")), "CREDIT_CARD", "rules")
            for m in re.finditer(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)", text) if _luhn_valid(re.sub(r"\D", "", m[0]))
        )
        return spans

    def strip_contact_details(self, text: str) -> tuple[str, list[str]]:
        """Remove email addresses, phone numbers, SSNs, and card numbers from candidate-written text."""
        rule_spans = self._run_deterministic_rules(text)
        urls = [(sp.start, sp.end) for sp in rule_spans if sp.label == "URL"]
        cands = [sp for sp in rule_spans if sp.label in CONTACT_DETAIL_NAMES] + [
            DetectedSpan(m.start(g), m.end(g), lbl, "rules")
            for lbl, pat, g in _EXTRA_CONTACT_RULES for m in pat.finditer(text)
        ]
        card_re = re.compile(r"\d{3,6}(?:[ \-]\d{3,6}){2,4}|\d{15,16}")
        spans = sorted(
            (sp for sp in cands if sp.label == "EMAIL" or (
                not any(s <= sp.start and sp.end <= e for s, e in urls)
                and (sp.label != "CREDIT_CARD" or bool(card_re.fullmatch(text[sp.start : sp.end])))
            )),
            key=lambda sp: (sp.start, -(sp.end - sp.start)),
        )
        parts, removed, cursor = [], [], 0
        for sp in spans:
            if sp.start >= cursor:
                name = CONTACT_DETAIL_NAMES[sp.label]
                parts.extend((text[cursor : sp.start], f"[{name} removed]"))
                if name not in removed:
                    removed.append(name)
                cursor = sp.end
        return "".join([*parts, text[cursor:]]), removed

    def _detect_header_candidate_name(self, text: str) -> list[DetectedSpan]:
        offset = 0
        for line in text.splitlines(keepends=True)[:4]:
            if not (stripped := line.strip()):
                offset += len(line)
                continue
            head = re.split(r"\s*[|•·—–]\s*", re.sub(r"^#{1,6}\s+", "", stripped))[0].strip()
            words = head.split()
            if (
                2 <= len(words) <= 4 and not _ROLE_WORDS_RE.search(head) and head.lower() not in _TECH_STOPWORDS
                and all(_is_name_token(w) for w in words) and (pos := line.find(head)) >= 0
            ):
                hs, he = offset + pos, offset + pos + len(head)
                pat = r"(?i)(?<!\w)" + r"\s+".join(_unicode_equiv_word_pattern(w) for w in words) + r"(?!\w)"
                return [
                    DetectedSpan(hs, he, "PERSON_NAME", "rules"),
                    *(DetectedSpan(m.start(), m.end(), "PERSON_NAME", "rules")
                      for m in re.finditer(pat, text) if (m.start(), m.end()) != (hs, he)),
                ]
            break
        return []

    def _detect_employers_and_schools(
        self, text: str, *, location_spans: list[DetectedSpan] | None = None
    ) -> list[DetectedSpan]:
        loc_ranges = [(sp.start, sp.end) for sp in (location_spans or [])]
        loc_strings = {text[sp.start : sp.end].strip().lower() for sp in (location_spans or []) if sp.end > sp.start}
        loc_strings.update(
            cm[1].strip().lower() for cm in re.finditer(r"\b([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)?),[ \t]*[A-Z]{2}\b", text)
        )
        uni_pat = (
            r"\b(?:University[ \t]+of[ \t]+[A-Z][A-Za-z&\-]+(?:[ \t]+(?:of[ \t]+)?[A-Z][A-Za-z&\-]+){0,3}"
            r"|(?:[A-Z][A-Za-z'.\-]+[ \t]+){1,4}(?:University|Institute[ \t]+of[ \t]+Technology|Polytechnic[ \t]+Institute"
            r"|College|School[ \t]+of[ \t]+[A-Z][A-Za-z]+)"
            r"|(?:MIT|CMU|UCLA|UCSD|UCSB|UCSC|UC[ \t]+Berkeley|Stanford|Harvard|Yale|Princeton|Cornell|Caltech|NYU|USC|UPenn"
            r"|Georgia[ \t]+Tech))\b"
        )
        spans = [
            DetectedSpan(m.start(), m.end(), "SCHOOL", "org")
            for m in re.finditer(uni_pat, text) if m[0].strip().lower() not in _TECH_STOPWORDS
        ]
        offset = 0
        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            if stripped and len(stripped) <= 140 and not stripped.startswith(("-", "•", "*", "–")) and (
                _DATE_RANGE_RE.search(stripped) or any(sep in stripped for sep in (" | ", " — ", " – "))
            ):
                without_dates = re.sub(r"\(\s*\)", "", _DATE_RANGE_RE.sub("", stripped))
                for part in (p.strip(" ,|-–—•·()") for p in re.split(r"\s*(?:\||—|–|·|•|\t)\s*", without_dates)):
                    low, words = part.lower(), part.split()
                    if (
                        not (2 <= len(part) <= 48) or (part.isupper() and " " in part and len(part) >= 8)
                        or low in _TECH_STOPWORDS or low in loc_strings
                        or re.match(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?,\s*[A-Z]{2}$", part)
                        or any(rx.search(part) for rx in (_ROLE_WORDS_RE, _EMAIL_RE, _PHONE_RE, _URL_RE))
                        or not (1 <= len(words) <= 4 and any(w[0].isupper() for w in words if w))
                        or (pos := line.find(part)) < 0
                    ):
                        continue
                    s_abs, e_abs = offset + pos, offset + pos + len(part)
                    if not any(not (e_abs <= ls or s_abs >= le) for ls, le in loc_ranges):
                        spans.append(DetectedSpan(s_abs, e_abs, "COMPANY", "org"))
            offset += len(line)
        return spans

    def redact(
        self, text: str, *, keep_location: bool = True, hide_employers_and_schools: bool = False,
        custom_terms: list[str] | None = None, unredacted_values: list[str] | None = None, use_rampart: bool = True,
    ) -> RedactionResult:
        downloaded = self.is_downloaded()
        if not text:
            return RedactionResult("", engine="rampart+rules" if downloaded else "rules_only", rampart_installed=downloaded)
        rampart_spans, used_rampart = [], False
        if use_rampart and downloaded:
            try:
                rampart_spans = self._run_rampart_onnx(text)
                used_rampart = self._session is not None or bool(rampart_spans)
            except Exception as exc:
                logger.warning("Rampart ONNX pass failed (%s); falling back to deterministic rules.", exc)
        rule_spans = self._run_deterministic_rules(text) + self._detect_header_candidate_name(text)
        det_loc = [(sp.start, sp.end) for sp in rule_spans if sp.label in LOCATION_LABELS]
        if det_loc and rampart_spans:
            rampart_spans = [
                sp for sp in rampart_spans
                if sp.label in LOCATION_LABELS or not any(ls <= sp.start and sp.end <= le for ls, le in det_loc)
            ]
        all_spans = rule_spans + rampart_spans
        if hide_employers_and_schools:
            locs = [sp for sp in rampart_spans if sp.label in LOCATION_LABELS]
            all_spans.extend(self._detect_employers_and_schools(text, location_spans=locs))
        for term in custom_terms or ():
            if len(clean := term.strip()) >= 2:
                all_spans.extend(
                    DetectedSpan(m.start(), m.end(), "CUSTOM", "custom")
                    for m in re.finditer(re.escape(clean), text, re.IGNORECASE)
                )
        if keep_location:
            all_spans = [sp for sp in all_spans if sp.label not in LOCATION_LABELS]
        prio = {"custom": 4, "rules": 3, "rampart": 2, "org": 1}
        merged: list[DetectedSpan] = []
        for sp in sorted(all_spans, key=lambda s: (s.start, -prio.get(s.source, 0), -(s.end - s.start))):
            if not (0 <= sp.start < sp.end <= len(text)) or not text[sp.start : sp.end].strip():
                continue
            if merged and sp.start < merged[-1].end:
                prev = merged[-1]
                if prio.get(sp.source, 0) > prio.get(prev.source, 0) and (sp.end - sp.start) >= (prev.end - prev.start):
                    prev.label, prev.source = sp.label, sp.source
                prev.end = max(prev.end, sp.end)
            else:
                merged.append(sp)
        unredacted = {_WS_RE.sub(" ", v.strip()).lower() for v in (unredacted_values or ()) if v and v.strip()}
        counters, val_to_ph, entity_counts, out_parts, serialized, cursor, redacted_count = {}, {}, {}, [], [], 0, 0
        for idx, sp in enumerate(merged):
            orig = text[sp.start : sp.end]
            norm_val = _WS_RE.sub(" ", orig.strip()).lower()
            is_active, key = norm_val not in unredacted, (sp.label, norm_val)
            if key not in val_to_ph:
                counters[sp.label] = counters.get(sp.label, 0) + 1
                val_to_ph[key] = f"[{sp.label}_{counters[sp.label]}]"
            ph = val_to_ph[key]
            out_parts.extend((text[cursor : sp.start], ph if is_active else orig))
            if is_active:
                redacted_count += 1
                entity_counts[sp.label] = entity_counts.get(sp.label, 0) + 1
            cursor = sp.end
            serialized.append({
                "id": f"pii_{idx}", "start": sp.start, "end": sp.end, "original": orig,
                "placeholder": ph, "label": sp.label, "source": sp.source, "active": is_active,
            })
        return RedactionResult(
            redacted_text="".join([*out_parts, text[cursor:]]), spans=serialized,
            engine="rampart+rules" if used_rampart else "rules_only", rampart_installed=downloaded,
            entity_counts=entity_counts, redacted_count=redacted_count, total_detected=len(serialized),
        )
