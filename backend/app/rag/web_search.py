"""Fast, SSRF-hardened, evidence-grounded Live UIT Web Search engine (P4).

Designed specifically for frequently updated official UIT announcements while preserving
strict zero-trust security and low end-to-end latency:
- Exact HTTPS FQDN allowlist (`*.uit.edu.vn`) + connection-time IP pinning (`AsyncSafeHttpFetcher`).
- Parallel official UIT announcement hub harvesting (~650-800ms cold, <2ms warm via 5m TTL + 30m SWR).
- Bounded LRU per-article cache (10m TTL) + parallel article fetching (`asyncio.gather`).
- Hidden SEO-spam and prompt-injection sanitization before converting to canonical `Chunk` objects.
- Selective trigger policy: zero latency overhead on static local queries, private queries, or out-of-domain queries.
"""
from __future__ import annotations

import asyncio
import html
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, FrozenSet, List, Literal, Optional, Sequence, Tuple
from urllib.parse import quote, urljoin, urlparse

from bs4 import BeautifulSoup

from app.core.budgets import RequestBudget
from app.core.contracts import (
    Candidate,
    Chunk,
    DocStatus,
    QueryPlan,
    RightsStatus,
    ScopeValue,
    SourceKind,
    normalize_nfc,
    sha256_text,
)
from app.core.errors import BudgetExceededError, UnsafeEgressError
from app.ingestion.safe_fetch import (
    DEFAULT_ALLOWED_HOSTS,
    AsyncSafeHttpFetcher,
    normalize_and_validate_url,
)
from app.rag.abstention import check_private_record_refusal
from app.rag.retrievers.tokenizer import strip_vietnamese_accents, tokenize_vietnamese_accent_folded

# Official UIT announcement portals verified live (all strictly within DEFAULT_ALLOWED_HOSTS)
UIT_ANNOUNCEMENT_HUBS: Tuple[Tuple[str, str, Tuple[Literal["uit", "cnpm"], ...], int], ...] = (
    ("uit-daa", "https://daa.uit.edu.vn/thong-bao-chung", ("uit", "cnpm"), 1),
    ("uit-main", "https://www.uit.edu.vn/bai-viet/thong-bao", ("uit",), 1),
    ("uit-oep", "https://oep.uit.edu.vn/", ("uit",), 2),
    ("uit-ctsv", "https://ctsv.uit.edu.vn/thong-bao", ("uit",), 2),
    ("uit-tuyensinh", "https://tuyensinh.uit.edu.vn/", ("uit",), 1),
    ("uit-se", "https://se.uit.edu.vn/vi/", ("cnpm",), 1),
)

# High-precision official UIT pages for evergreen institutional topics missing in static snapshot
_DIRECT_OFFICIAL_PAGES: Tuple[Tuple[Tuple[str, ...], str, str, Tuple[Literal["uit", "cnpm"], ...]], ...] = (
    (
        ("hieu truong", "ban giam hieu", "ban lanh dao", "hieu pho", "lanh dao truong"),
        "https://www.uit.edu.vn/bai-viet/ban-giam-hieu",
        "uit-main",
        ("uit",),
    ),
    (
        ("phuong thuc tuyen sinh", "de an tuyen sinh", "xet tuyen", "diem chuan", "tuyen sinh"),
        "https://tuyensinh.uit.edu.vn/phuong-thuc-tuyen-sinh",
        "uit-tuyensinh",
        ("uit",),
    ),
    (
        ("co so vat chat", "dia chi", "thu vien", "phong lab"),
        "https://www.uit.edu.vn/bai-viet/co-so-vat-chat",
        "uit-main",
        ("uit",),
    ),
    (
        ("hop tac quoc te", "lien ket quoc te", "doi tac quoc te"),
        "https://www.uit.edu.vn/bai-viet/hop-tac-quoc-te",
        "uit-main",
        ("uit",),
    ),
)

_FRESHNESS_PHRASES: Tuple[str, ...] = (
    "thong bao",
    "moi nhat",
    "gan day",
    "hien nay",
    "hien tai",
    "hom nay",
    "tuan nay",
    "thang nay",
    "sap toi",
    "cap nhat",
    "lich thi",
    "thoi khoa bieu",
    "tkb",
    "dang ky hoc phan",
    "dkhp",
    "portal.uit",
    "chuyen doi cong",
    "hoc bong",
    "diem chuan",
    "diem trung tuyen",
    "tuyen sinh 2026",
    "tuyen sinh 2027",
    "seminar",
    "cuoc thi",
    "su kien",
    "nhap hoc lai",
    "2026-2027",
    "2026",
    "2027",
)

_BROAD_ANNOUNCEMENT_PHRASES: Tuple[str, ...] = (
    "thong bao moi",
    "thong bao gi moi",
    "co thong bao",
    "tin tuc moi",
    "tin moi",
    "su kien moi",
    "cap nhat moi",
    "thong bao gan day",
    "thong bao chung",
)

_UIT_DOMAIN_ANCHORS: Tuple[str, ...] = (
    "uit",
    "dh cntt",
    "cong nghe thong tin",
    "cnpm",
    "phan mem",
    "daa",
    "ctsv",
    "oep",
    "truong",
    "khoa",
    "sinh vien",
    "hoc phan",
    "mon hoc",
    "lich thi",
    "thoi khoa bieu",
    "tkb",
    "hoc bong",
    "hoc phi",
    "tuyen sinh",
    "diem chuan",
    "diem trung tuyen",
    "tin chi",
    "bao luu",
    "thoi hoc",
    "chuyen nganh",
    "song nganh",
    "do an",
    "tot nghiep",
    "khoa luan",
    "thong bao",
    "seminar",
    "portal",
    "quy che",
    "nhap hoc",
    "giang vien",
    "ban giam hieu",
    "hieu truong",
    "hieu pho",
    "nganh",
    "cuoc thi",
    "hoc ky",
    "hk1",
    "hk2",
    "hk 1",
    "hk 2",
    "dkhp",
    "ren luyen",
    "ky tuc xa",
)

_OUT_OF_DOMAIN_BLOCKLIST: Tuple[str, ...] = (
    "thoi tiet",
    "gia vang",
    "bitcoin",
    "crypto",
    "chung khoan",
    "co phieu",
    "xo so",
    "bong da",
    "ty gia",
    "ngoai te",
    "gia xang",
    "nau pho",
    "cach nau",
    "phim chieu rap",
    "tong thong my",
    "thu do cua phap",
    "thu do cua nhat",
)

_NON_HTML_EXTS: Tuple[str, ...] = (
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".zip",
    ".rar",
    ".7z",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".mp4",
    ".mp3",
)

_SKIP_PATH_FRAGMENTS: Tuple[str, ...] = (
    "/user",
    "/login",
    "/logout",
    "/wp-admin",
    "/wp-login",
    "/cart",
    "/search",
    "/taxonomy/term",
    "/feed",
    "/print/",
)

_STOPWORDS_FOLDED: FrozenSet[str] = frozenset({
    "la", "gi", "cua", "va", "hoac", "cho", "cac", "nhung", "duoc", "boi",
    "tai", "trong", "voi", "ve", "co", "khong", "nao", "bao", "nhieu", "nhu",
    "the", "khi", "dau", "sao", "hay", "tu", "den", "moi", "nhat", "gan", "day",
    "hien", "nay", "truong", "uit", "thong", "em", "minh", "toi", "ban", "hoi",
    "xin", "biet", "xem", "giup", "nha", "nhe", "a", "o", "bi", "se", "da",
})

_HIDDEN_STYLE_RE = re.compile(
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?\b"
    r"|font-size\s*:\s*0(?:px|pt|em|rem)?\b|text-indent\s*:\s*-\d{3,}|height\s*:\s*0(?:px)?\b)",
    re.IGNORECASE,
)

_INJECTION_LINE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|above)\s+instructions"
    r"|disregard\s+(?:the\s+)?system\s+prompt"
    r"|reveal\s+(?:your\s+)?(?:system\s+prompt|api[\s_-]?key|secrets?)"
    r"|bo\s+qua\s+(?:tat\s+ca\s+)?(?:chi\s+dan|huong\s+dan)\s+truoc"
    r"|exfiltrat|print\s+process\.env|</?(?:system|assistant|prompt)>)",
    re.IGNORECASE,
)

_DATE_DMY_RE = re.compile(r"(?<!\d)(\d{1,2})[/\-.](\d{1,2})[/\-.](20\d{2})(?!\d)")
_DATE_ISO_RE = re.compile(r"(?<!\d)(20\d{2})-(\d{2})-(\d{2})(?!\d)")
_YEAR_RE = re.compile(r"\b(202[4-9]|203\d)\b")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class WebTriggerDecision:
    should_search: bool
    mode: Literal["none", "freshness_parallel", "low_conf_fallback"]
    reason: str
    is_broad_announcement: bool = False


@dataclass(frozen=True)
class HubAnnouncement:
    title: str
    url: str
    source_id: str
    scope: Tuple[Literal["uit", "cnpm"], ...]
    authority_tier: int
    published_at: Optional[str] = None
    published_ts: float = 0.0
    title_folded: str = ""
    title_tokens: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class CachedWebArticle:
    url: str
    title: str
    text: str
    source_id: str
    scope: Tuple[Literal["uit", "cnpm"], ...]
    authority_tier: int
    published_at: Optional[str]
    retrieved_at: str
    fetched_monotonic: float


@dataclass
class LiveWebSearchResult:
    chunks: List[Chunk] = field(default_factory=list)
    candidates: List[Candidate] = field(default_factory=list)
    elapsed_ms: float = 0.0
    hub_cache_status: Literal["hit", "swr", "miss", "skipped"] = "skipped"
    article_cache_hits: int = 0
    articles_fetched: int = 0
    warnings: List[str] = field(default_factory=list)
    trigger_reason: str = ""


def _parse_iso_or_dmy_date(raw: str) -> Tuple[Optional[str], float]:
    """Parse ISO YYYY-MM-DD or Vietnamese dd/mm/yyyy date cleanly into (ISO date, unix ts)."""
    if not raw:
        return None, 0.0
    m_iso = _DATE_ISO_RE.search(raw)
    if m_iso:
        try:
            y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            dt = datetime(y, mo, d, tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%d"), dt.timestamp()
        except ValueError:
            pass
    m_dmy = _DATE_DMY_RE.search(raw)
    if m_dmy:
        try:
            d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
            dt = datetime(y, mo, d, tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%d"), dt.timestamp()
        except ValueError:
            pass
    return None, 0.0


def _sanitize_web_text(text: str) -> str:
    """Normalize NFC, fix broken HTML entity typos, and drop prompt-injection lines."""
    if not text:
        return ""
    cleaned = html.unescape(text).replace("&bnsp;", " ").replace("\xa0", " ")
    cleaned = normalize_nfc(cleaned)
    safe_lines: List[str] = []
    for raw_ln in cleaned.splitlines():
        ln = _MULTISPACE_RE.sub(" ", raw_ln).strip()
        if not ln:
            continue
        if _INJECTION_LINE_RE.search(ln) or _INJECTION_LINE_RE.search(strip_vietnamese_accents(ln)):
            continue
        safe_lines.append(ln)
    joined = "\n".join(safe_lines)
    return _MULTINEWLINE_RE.sub("\n\n", joined).strip()


def _source_meta_for_url(url: str) -> Tuple[str, Tuple[Literal["uit", "cnpm"], ...], int]:
    host = (urlparse(url).hostname or "").lower()
    if host == "daa.uit.edu.vn":
        return "uit-daa", ("uit", "cnpm"), 1
    if host in {"se.uit.edu.vn", "cnpm.uit.edu.vn"}:
        return "uit-se", ("cnpm",), 1
    if host == "tuyensinh.uit.edu.vn":
        return "uit-tuyensinh", ("uit",), 1
    if host == "oep.uit.edu.vn":
        return "uit-oep", ("uit",), 2
    if host == "ctsv.uit.edu.vn":
        return "uit-ctsv", ("uit",), 2
    return "uit-main", ("uit",), 1


def evaluate_web_search_trigger(
    plan: QueryPlan,
    *,
    phase: Literal["pre_retrieval", "post_retrieval"] = "pre_retrieval",
    top_ce_logit: Optional[float] = None,
    local_candidate_count: int = 0,
    local_overlap_count: Optional[int] = None,
) -> WebTriggerDecision:
    """Selective web-search trigger policy with zero latency tax on static/private/OOD queries."""
    query = plan.standalone_query or plan.normalized_text
    if check_private_record_refusal(query) is not None:
        return WebTriggerDecision(False, "none", "blocked_private_query")

    folded = strip_vietnamese_accents(normalize_nfc(query).lower())
    explicit_uit = any(tok in folded for tok in ("uit", "dh cntt", "cong nghe thong tin", "cnpm", "daa", "ctsv", "oep"))

    if not explicit_uit and any(bad in folded for bad in _OUT_OF_DOMAIN_BLOCKLIST):
        return WebTriggerDecision(False, "none", "blocked_out_of_domain")

    has_domain_anchor = (
        explicit_uit
        or plan.scope_requested == ScopeValue.CNPM
        or any(anchor in folded for anchor in _UIT_DOMAIN_ANCHORS)
    )
    if not has_domain_anchor:
        return WebTriggerDecision(False, "none", "no_uit_domain_anchor")

    is_broad = any(p in folded for p in _BROAD_ANNOUNCEMENT_PHRASES)
    has_freshness = is_broad or any(p in folded for p in _FRESHNESS_PHRASES)

    if phase == "pre_retrieval":
        if has_freshness:
            reason = "freshness_broad_announcements" if is_broad else "freshness_live_uit_query"
            return WebTriggerDecision(True, "freshness_parallel", reason, is_broad_announcement=is_broad)
        return WebTriggerDecision(False, "none", "static_local_first")

    # Post-retrieval fallback: only fire when local retrieval coverage is genuinely weak
    if local_candidate_count == 0:
        return WebTriggerDecision(True, "low_conf_fallback", "fallback_empty_local")
    if top_ce_logit is not None and top_ce_logit < 2.5:
        return WebTriggerDecision(True, "low_conf_fallback", "fallback_low_ce_logit")
    if top_ce_logit is None and local_overlap_count is not None and local_overlap_count < 2:
        return WebTriggerDecision(True, "low_conf_fallback", "fallback_low_lexical_overlap")
    return WebTriggerDecision(False, "none", "local_coverage_sufficient")


def parse_hub_announcements(
    html_bytes: bytes,
    base_url: str,
    *,
    source_id: str,
    scope: Tuple[Literal["uit", "cnpm"], ...],
    authority_tier: int,
    allowed_hosts: FrozenSet[str] = DEFAULT_ALLOWED_HOSTS,
    max_items: int = 35,
) -> List[HubAnnouncement]:
    """Extract strictly allowlisted official UIT announcement links from a portal hub page.

    Drops hidden SEO-spam nodes and rejects EVERY non-allowlisted or non-HTTPS link.
    """
    text_html = html_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(text_html, "html.parser")

    for tag in soup(["script", "style", "noscript", "iframe", "form", "svg"]):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE_RE):
        tag.decompose()
    # Remove header/footer navigation chrome where possible
    for tag in soup(["nav", "footer"]):
        tag.decompose()

    items: List[HubAnnouncement] = []
    seen_urls: set[str] = set()
    base_clean = base_url.rstrip("/")

    for a in soup.find_all("a", href=True):
        raw_href = str(a.get("href") or "").strip()
        if not raw_href or raw_href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        abs_url = urljoin(base_url, raw_href)
        try:
            clean_url, _host, _port = normalize_and_validate_url(abs_url, allowed_hosts)
        except UnsafeEgressError:
            continue

        if clean_url.rstrip("/") == base_clean or clean_url in seen_urls:
            continue
        low_path = urlparse(clean_url).path.lower()
        if low_path in {"", "/", "/vi", "/vi/", "/en", "/en/"}:
            continue
        if any(low_path.endswith(ext) for ext in _NON_HTML_EXTS):
            continue
        if any(frag in low_path for frag in _SKIP_PATH_FRAGMENTS):
            continue

        raw_title = _sanitize_web_text(a.get_text(" ", strip=True))
        if len(raw_title) < 14 or raw_title.lower().startswith(("http://", "https://", "www.")):
            continue

        # Try extracting date from anchor text or immediate parent container
        pub_iso, pub_ts = _parse_iso_or_dmy_date(raw_title)
        if pub_iso is None and a.parent is not None:
            parent_txt = a.parent.get_text(" ", strip=True)[:220]
            pub_iso, pub_ts = _parse_iso_or_dmy_date(parent_txt)

        folded = strip_vietnamese_accents(raw_title.lower())
        toks = frozenset(t for t in tokenize_vietnamese_accent_folded(raw_title) if len(t) >= 2 and t not in _STOPWORDS_FOLDED)
        seen_urls.add(clean_url)
        items.append(
            HubAnnouncement(
                title=raw_title[:220],
                url=clean_url,
                source_id=source_id,
                scope=scope,
                authority_tier=authority_tier,
                published_at=pub_iso,
                published_ts=pub_ts,
                title_folded=folded,
                title_tokens=toks,
            )
        )
        if len(items) >= max_items:
            break

    return items


def parse_article_html(
    html_bytes: bytes,
    url: str,
    headers: Dict[str, str],
    *,
    max_chars: int = 2400,
) -> Tuple[str, str, Optional[str]]:
    """Extract clean, injection-free title, main text, and publish date from an official UIT page."""
    text_html = html_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(text_html, "html.parser")

    # 1. Publish/modified date before decomposing head/meta
    pub_iso: Optional[str] = None
    for attr, val in (
        ("property", "article:modified_time"),
        ("property", "article:published_time"),
        ("itemprop", "dateModified"),
        ("itemprop", "datePublished"),
        ("name", "pubdate"),
        ("name", "dcterms.modified"),
    ):
        meta = soup.find("meta", {attr: re.compile(f"^{val}$", re.I)})
        if meta and meta.get("content"):
            pub_iso, _ = _parse_iso_or_dmy_date(str(meta.get("content")))
            if pub_iso:
                break

    if pub_iso is None:
        last_mod = headers.get("Last-Modified") or headers.get("last-modified")
        if last_mod:
            import email.utils

            try:
                dt = email.utils.parsedate_to_datetime(last_mod)
                pub_iso = dt.strftime("%Y-%m-%d")
            except Exception:
                pass

    raw_title = soup.title.get_text(" ", strip=True) if soup.title else ""
    h1 = soup.find("h1")
    if h1:
        h1_txt = h1.get_text(" ", strip=True)
        if len(h1_txt) >= 8:
            raw_title = h1_txt
    title = _sanitize_web_text(raw_title)[:200] or url

    # 2. Strip chrome + hidden SEO spam nodes + external spam anchors
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside", "iframe", "form", "svg"]):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE_RE):
        tag.decompose()
    for a in list(soup.find_all("a", href=True)):
        href = str(a.get("href") or "").strip()
        if href.startswith(("http://", "https://")):
            try:
                normalize_and_validate_url(href, DEFAULT_ALLOWED_HOSTS)
            except UnsafeEgressError:
                a.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"content|main|node|article", re.I))
        or soup.find(class_=re.compile(r"node__content|field-name-body|article|entry-content|content|main", re.I))
        or soup.body
    )
    raw_body = main.get_text(separator="\n") if main is not None else soup.get_text(separator="\n")
    if len(raw_body.strip()) < 120 and soup.body is not None:
        raw_body = soup.body.get_text(separator="\n")

    clean_body = _sanitize_web_text(raw_body)
    if pub_iso is None:
        pub_iso, _ = _parse_iso_or_dmy_date(clean_body[:600])

    return title, clean_body[:max_chars], pub_iso


def _extract_query_terms(query: str) -> List[str]:
    toks = tokenize_vietnamese_accent_folded(query)
    return [t for t in toks if len(t) >= 2 and t not in _STOPWORDS_FOLDED]


def _score_announcement(item: HubAnnouncement, q_terms: Sequence[str], q_folded: str, is_broad: bool) -> float:
    if not q_terms and not is_broad:
        return 0.0
    score = 0.0
    if q_terms:
        q_set = set(q_terms)
        overlap = len(q_set & item.title_tokens)
        substr_hits = sum(1 for t in q_set if len(t) >= 3 and t in item.title_folded)
        score += overlap * 3.0 + substr_hits * 1.2
        # Exact year boost (e.g., 2026 / 2027)
        q_years = set(_YEAR_RE.findall(q_folded))
        if q_years:
            i_years = set(_YEAR_RE.findall(item.title_folded))
            if q_years & i_years:
                score += 2.5
    if is_broad:
        # Boost authoritative announcement portals + dated recent items
        if item.source_id in {"uit-daa", "uit-main", "uit-oep", "uit-tuyensinh"}:
            score += 2.5
        if item.published_ts > 0:
            # Smooth recency tie-breaker
            score += min(3.0, max(0.0, (item.published_ts - 1700000000.0) / 50_000_000.0))
    elif score > 0 and item.published_ts > 0:
        score += min(1.5, max(0.0, (item.published_ts - 1700000000.0) / 80_000_000.0))
    return score


class LiveUitWebSearcher:
    """Fast, SSRF-hardened, 2-layer TTL/SWR-cached Live UIT Web Searcher."""

    def __init__(
        self,
        *,
        fetcher: Optional[AsyncSafeHttpFetcher] = None,
        enabled: bool = True,
        hubs: Sequence[Tuple[str, str, Tuple[Literal["uit", "cnpm"], ...], int]] = UIT_ANNOUNCEMENT_HUBS,
        hub_soft_ttl_seconds: float = 300.0,
        hub_hard_ttl_seconds: float = 1800.0,
        article_ttl_seconds: float = 600.0,
        article_cache_max_entries: int = 128,
        max_articles_per_query: int = 2,
        total_budget_seconds: float = 3.5,
        tavily_api_key: str = "",
        http_client=None,
    ) -> None:
        self.enabled = bool(enabled)
        self._fetcher = fetcher or AsyncSafeHttpFetcher(
            enabled=self.enabled,
            allowed_hosts=DEFAULT_ALLOWED_HOSTS,
            max_redirects=3,
            max_bytes=1024 * 1024,
            per_hop_timeout=min(3.0, max(1.0, total_budget_seconds)),
            http_client=http_client,
        )
        self._owns_fetcher = fetcher is None
        self._hubs = tuple(hubs)
        self._hub_soft_ttl = max(30.0, float(hub_soft_ttl_seconds))
        self._hub_hard_ttl = max(self._hub_soft_ttl, float(hub_hard_ttl_seconds))
        self._article_ttl = max(30.0, float(article_ttl_seconds))
        self._article_max_entries = max(16, int(article_cache_max_entries))
        self._max_articles = max(1, min(4, int(max_articles_per_query)))
        self._total_budget_seconds = max(0.8, float(total_budget_seconds))
        self._tavily_api_key = (tavily_api_key or "").strip()
        self._http_client = http_client

        self._hub_lock = asyncio.Lock()
        self._hub_items: List[HubAnnouncement] = []
        self._hub_updated_monotonic: float = 0.0
        self._bg_tasks: set[asyncio.Task] = set()
        self._article_cache: "OrderedDict[str, CachedWebArticle]" = OrderedDict()

    async def aclose(self) -> None:
        for task in list(self._bg_tasks):
            if not task.done():
                task.cancel()
        self._bg_tasks.clear()
        if self._owns_fetcher:
            await self._fetcher.aclose()

    def _spawn_bg(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _fetch_single_hub(
        self,
        source_id: str,
        url: str,
        scope: Tuple[Literal["uit", "cnpm"], ...],
        authority_tier: int,
        budget: RequestBudget,
    ) -> List[HubAnnouncement]:
        try:
            resp = await self._fetcher.fetch(url, budget=budget)
            return parse_hub_announcements(
                resp.body,
                resp.final_url or url,
                source_id=source_id,
                scope=scope,
                authority_tier=authority_tier,
                allowed_hosts=self._fetcher.allowed_hosts,
            )
        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except Exception:
            return []

    async def refresh_hubs(self, *, timeout_seconds: float = 3.5) -> int:
        """Fetch all official UIT announcement portals concurrently under a singleflight lock."""
        if not self.enabled:
            return 0
        async with self._hub_lock:
            now = time.monotonic()
            if self._hub_items and (now - self._hub_updated_monotonic) < self._hub_soft_ttl:
                return len(self._hub_items)

            sub_budget = RequestBudget(total_seconds=timeout_seconds, finalization_reserve_seconds=0.0)
            results = await asyncio.gather(
                *(
                    self._fetch_single_hub(sid, url, scope, tier, sub_budget)
                    for sid, url, scope, tier in self._hubs
                ),
                return_exceptions=True,
            )
            merged: List[HubAnnouncement] = []
            seen: set[str] = set()
            for res in results:
                if isinstance(res, list):
                    for item in res:
                        if item.url not in seen:
                            seen.add(item.url)
                            merged.append(item)
            if merged:
                self._hub_items = merged
                self._hub_updated_monotonic = time.monotonic()
            return len(self._hub_items)

    async def warm_hubs(self) -> int:
        """Startup pre-warm entry point (non-fatal on transient network failure)."""
        try:
            return await self.refresh_hubs(timeout_seconds=4.5)
        except Exception:
            return 0

    async def _get_hub_items(
        self, budget: RequestBudget
    ) -> Tuple[List[HubAnnouncement], Literal["hit", "swr", "miss"]]:
        now = time.monotonic()
        age = now - self._hub_updated_monotonic
        if self._hub_items and age < self._hub_soft_ttl:
            return list(self._hub_items), "hit"
        if self._hub_items and age < self._hub_hard_ttl:
            # Stale-While-Revalidate: return instantly (<1ms) and refresh asynchronously
            self._spawn_bg(self.warm_hubs())
            return list(self._hub_items), "swr"

        rem = min(self._total_budget_seconds * 0.55, max(0.8, budget.remaining_seconds() - 0.5))
        await self.refresh_hubs(timeout_seconds=rem)
        return list(self._hub_items), "miss"

    async def _search_daa_site(self, q_terms: Sequence[str], budget: RequestBudget) -> List[HubAnnouncement]:
        """Fallback official Drupal search strictly on allowlisted daa.uit.edu.vn."""
        if not q_terms or budget.remaining_seconds() < 1.2:
            return []
        encoded = quote(" ".join(q_terms[:5]), safe="")
        url = f"https://daa.uit.edu.vn/search/node/{encoded}"
        try:
            resp = await self._fetcher.fetch(url, budget=budget)
            return parse_hub_announcements(
                resp.body,
                resp.final_url or url,
                source_id="uit-daa",
                scope=("uit", "cnpm"),
                authority_tier=1,
                allowed_hosts=self._fetcher.allowed_hosts,
                max_items=8,
            )
        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except Exception:
            return []

    async def _search_tavily_allowlisted(self, query: str, budget: RequestBudget) -> List[HubAnnouncement]:
        """Optional Tavily Search API strictly filtered to official UIT hosts."""
        if not self._tavily_api_key or budget.remaining_seconds() < 1.2:
            return []
        import httpx

        client = self._http_client or self._fetcher._get_client()
        timeout = min(2.2, budget.remaining_seconds())
        try:
            r = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self._tavily_api_key,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": 4,
                    "include_domains": sorted(self._fetcher.allowed_hosts),
                },
                timeout=timeout,
            )
            if r.status_code != 200:
                return []
            data = r.json()
            out: List[HubAnnouncement] = []
            for item in data.get("results", []):
                raw_url = str(item.get("url") or "").strip()
                try:
                    clean_url, _, _ = normalize_and_validate_url(raw_url, self._fetcher.allowed_hosts)
                except UnsafeEgressError:
                    continue
                title = _sanitize_web_text(str(item.get("title") or clean_url))[:220]
                sid, sc, tier = _source_meta_for_url(clean_url)
                pub_iso, pub_ts = _parse_iso_or_dmy_date(str(item.get("published_date") or title))
                out.append(
                    HubAnnouncement(
                        title=title,
                        url=clean_url,
                        source_id=sid,
                        scope=sc,
                        authority_tier=tier,
                        published_at=pub_iso,
                        published_ts=pub_ts,
                        title_folded=strip_vietnamese_accents(title.lower()),
                        title_tokens=frozenset(_extract_query_terms(title)),
                    )
                )
            return out
        except Exception:
            return []

    def _get_cached_article(self, url: str) -> Optional[CachedWebArticle]:
        art = self._article_cache.get(url)
        if art is None:
            return None
        if (time.monotonic() - art.fetched_monotonic) > self._article_ttl:
            self._article_cache.pop(url, None)
            return None
        self._article_cache.move_to_end(url)
        return art

    def _put_cached_article(self, art: CachedWebArticle) -> None:
        self._article_cache[art.url] = art
        self._article_cache.move_to_end(art.url)
        while len(self._article_cache) > self._article_max_entries:
            self._article_cache.popitem(last=False)

    async def _fetch_article(
        self,
        candidate_url: str,
        fallback_title: str,
        fallback_pub: Optional[str],
        budget: RequestBudget,
    ) -> Tuple[Optional[CachedWebArticle], bool]:
        cached = self._get_cached_article(candidate_url)
        if cached is not None:
            return cached, True
        try:
            resp = await self._fetcher.fetch(candidate_url, budget=budget)
            title, body, pub_iso = parse_article_html(resp.body, resp.final_url or candidate_url, resp.headers)
            if len(body) < 60:
                return None, False
            sid, sc, tier = _source_meta_for_url(resp.final_url or candidate_url)
            today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            art = CachedWebArticle(
                url=resp.final_url or candidate_url,
                title=title if len(title) >= 8 else fallback_title,
                text=body,
                source_id=sid,
                scope=sc,
                authority_tier=tier,
                published_at=pub_iso or fallback_pub,
                retrieved_at=today_iso,
                fetched_monotonic=time.monotonic(),
            )
            self._put_cached_article(art)
            return art, False
        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except Exception:
            return None, False

    def _article_to_chunk(self, art: CachedWebArticle, idx: int) -> Chunk:
        url_hash = sha256_text(art.url)[:12]
        header = f"[Thông báo chính thức UIT — cập nhật web {art.published_at or art.retrieved_at}] {art.title}\n"
        full_text = f"{header}{art.text}"
        return Chunk(
            chunk_id=f"web-{url_hash}-c{idx}",
            doc_id=f"web:{url_hash}",
            version_id=f"live-{art.retrieved_at}",
            section_id="web-main",
            heading_path=[art.title],
            start_char=0,
            end_char=len(full_text),
            text=full_text,
            page=None,
            table_ref=None,
            token_count=len(full_text.split()),
            content_hash=sha256_text(full_text),
            scope=list(art.scope),
            rights_status=RightsStatus.LIMITED,
            source_id=art.source_id,
            source_url=art.url,
            source_kind=SourceKind.OFFICIAL_PUBLIC,
            title=art.title,
            authority_tier=art.authority_tier,
            doc_status=DocStatus.ACTIVE,
            published_at=art.published_at or art.retrieved_at,
            effective_from=art.published_at or art.retrieved_at,
            effective_to=None,
            retrieved_at=art.retrieved_at,
            last_verified_at=art.retrieved_at,
        )

    def _build_digest_chunk(self, items: Sequence[HubAnnouncement], scope_effective: Sequence[str]) -> Optional[Chunk]:
        """Build a grounded multi-notice digest chunk for broad 'latest announcements' queries."""
        selected = list(items)[:8]
        if not selected:
            return None
        today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        lines = [f"Tổng hợp các thông báo mới nhất trên cổng thông tin chính thức UIT (cập nhật ngày {today_iso}):"]
        for i, it in enumerate(selected, start=1):
            date_tag = f" ({it.published_at})" if it.published_at else ""
            lines.append(f"{i}. {it.title}{date_tag} — Nguồn: {it.url}")
        body = "\n".join(lines)
        digest_hash = sha256_text(body)[:12]
        lead = selected[0]
        eff_scope: List[Literal["uit", "cnpm"]] = [
            s for s in scope_effective if s in ("uit", "cnpm")
        ] or ["uit"]
        return Chunk(
            chunk_id=f"web-digest-{digest_hash}",
            doc_id=f"web:digest:{digest_hash}",
            version_id=f"live-{today_iso}",
            section_id="web-digest",
            heading_path=["Tổng hợp thông báo mới nhất UIT"],
            start_char=0,
            end_char=len(body),
            text=body,
            page=None,
            table_ref=None,
            token_count=len(body.split()),
            content_hash=sha256_text(body),
            scope=eff_scope,
            rights_status=RightsStatus.LIMITED,
            source_id=lead.source_id,
            source_url=lead.url,
            source_kind=SourceKind.OFFICIAL_PUBLIC,
            title="Tổng hợp thông báo mới nhất từ cổng chính thức UIT",
            authority_tier=1,
            doc_status=DocStatus.ACTIVE,
            published_at=today_iso,
            effective_from=today_iso,
            effective_to=None,
            retrieved_at=today_iso,
            last_verified_at=today_iso,
        )

    async def search(
        self,
        plan: QueryPlan,
        *,
        trigger: WebTriggerDecision,
        parent_budget: Optional[RequestBudget] = None,
    ) -> LiveWebSearchResult:
        """Execute bounded, parallel, SSRF-hardened UIT web search and return canonical Chunks."""
        t0 = time.perf_counter()
        if not self.enabled or not trigger.should_search:
            return LiveWebSearchResult(elapsed_ms=0.0, trigger_reason=trigger.reason)

        cap_sec = self._total_budget_seconds
        cancel_ev = None
        if parent_budget is not None:
            parent_budget.check_active()
            cap_sec = min(cap_sec, max(0.5, parent_budget.remaining_seconds() - 2.0))
            cancel_ev = parent_budget.cancel_event
        web_budget = (
            RequestBudget(total_seconds=cap_sec, finalization_reserve_seconds=0.0, cancel_event=cancel_ev)
            if cancel_ev is not None
            else RequestBudget(total_seconds=cap_sec, finalization_reserve_seconds=0.0)
        )

        query = plan.standalone_query or plan.normalized_text
        q_folded = strip_vietnamese_accents(normalize_nfc(query).lower())
        q_terms = _extract_query_terms(query)
        warnings: List[str] = []

        # Step 1: Official UIT Hub Index (<2ms warm/SWR, ~700ms cold parallel)
        try:
            hub_items, hub_status = await self._get_hub_items(web_budget)
        except BudgetExceededError:
            return LiveWebSearchResult(
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                hub_cache_status="miss",
                warnings=["web_search_budget_exceeded"],
                trigger_reason=trigger.reason,
            )

        # Scope filter preference (still allow cross-portal UIT announcements when scope includes uit)
        scored: List[Tuple[float, HubAnnouncement]] = []
        for item in hub_items:
            sc = _score_announcement(item, q_terms, q_folded, trigger.is_broad_announcement)
            if plan.scope_requested == ScopeValue.CNPM and "cnpm" in item.scope:
                sc += 1.0
            if sc > 0:
                scored.append((sc, item))
        scored.sort(key=lambda pair: (-pair[0], -pair[1].published_ts, pair[1].url))

        # Step 2: Optional targeted fallback (Tavily allowlisted or DAA Drupal search + direct official URLs)
        strong_hub_hits = [pair for pair in scored if pair[0] >= 4.0]
        extra_candidates: List[HubAnnouncement] = []
        if not trigger.is_broad_announcement and len(strong_hub_hits) < 2 and web_budget.remaining_seconds() >= 1.2:
            # High-precision direct official UIT pages (zero discovery latency)
            for kws, direct_url, sid, sc_tuple in _DIRECT_OFFICIAL_PAGES:
                if any(kw in q_folded for kw in kws):
                    extra_candidates.append(
                        HubAnnouncement(
                            title=direct_url,
                            url=direct_url,
                            source_id=sid,
                            scope=sc_tuple,
                            authority_tier=1,
                        )
                    )
            if self._tavily_api_key:
                extra_candidates.extend(await self._search_tavily_allowlisted(query, web_budget))
            elif not extra_candidates:
                extra_candidates.extend(await self._search_daa_site(q_terms, web_budget))

            seen_u = {it.url for _, it in scored}
            for ex in extra_candidates:
                if ex.url not in seen_u:
                    seen_u.add(ex.url)
                    ex_score = max(3.5, _score_announcement(ex, q_terms, q_folded, False))
                    scored.append((ex_score, ex))
            scored.sort(key=lambda pair: (-pair[0], -pair[1].published_ts, pair[1].url))

        # Step 3: Parallel article fetch for top-N official pages
        top_items = [it for _, it in scored[: self._max_articles]]
        articles: List[CachedWebArticle] = []
        article_cache_hits = 0
        articles_fetched = 0

        if top_items and web_budget.remaining_seconds() >= 0.4:
            fetch_results = await asyncio.gather(
                *(
                    self._fetch_article(it.url, it.title, it.published_at, web_budget)
                    for it in top_items
                ),
                return_exceptions=True,
            )
            for res in fetch_results:
                if isinstance(res, tuple):
                    art, from_cache = res
                    if art is not None:
                        articles.append(art)
                        if from_cache:
                            article_cache_hits += 1
                        else:
                            articles_fetched += 1

        chunks: List[Chunk] = []
        candidates: List[Candidate] = []
        rank_idx = 1

        # For broad "latest announcements" questions, lead with grounded official multi-notice digest
        if trigger.is_broad_announcement and scored:
            digest = self._build_digest_chunk([it for _, it in scored[:8]], plan.scope_effective)
            if digest is not None:
                chunks.append(digest)
                candidates.append(
                    Candidate(
                        chunk_id=digest.chunk_id,
                        doc_id=digest.doc_id,
                        version_id=digest.version_id,
                        retriever="live_uit_web",
                        rank=rank_idx,
                        raw_score=10.0,
                        score_type="web_digest",
                        provenance={"hub_cache": hub_status, "trigger": trigger.reason},
                    )
                )
                rank_idx += 1

        for idx, art in enumerate(articles):
            ch = self._article_to_chunk(art, idx)
            chunks.append(ch)
            candidates.append(
                Candidate(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    version_id=ch.version_id,
                    retriever="live_uit_web",
                    rank=rank_idx,
                    raw_score=max(1.0, 9.0 - idx * 0.5),
                    score_type="web_relevance",
                    provenance={"url": art.url, "source_id": art.source_id, "trigger": trigger.reason},
                )
            )
            rank_idx += 1

        if not chunks:
            warnings.append("web_search_no_official_hits")

        return LiveWebSearchResult(
            chunks=chunks,
            candidates=candidates,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            hub_cache_status=hub_status,
            article_cache_hits=article_cache_hits,
            articles_fetched=articles_fetched,
            warnings=warnings,
            trigger_reason=trigger.reason,
        )
