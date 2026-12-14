"""Asynchronous polling for SEC filings, fundamentals, breaking news, and social metrics."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

import httpx
import yfinance as yf

from data.storage import StorageManager

try:
    from edgar import Company as EdgarCompany
    from edgar import set_identity as edgar_set_identity
except ImportError:
    EdgarCompany = None  # type: ignore
    edgar_set_identity = None  # type: ignore

try:
    from stockgeist import StockGeistClient  # type: ignore
except ImportError:
    StockGeistClient = None  # type: ignore

logger = logging.getLogger(__name__)

NewsBatchCallback = Callable[[list[dict[str, Any]]], Awaitable[None] | None]
EmbedCallback = Callable[[list[str]], list[list[float]]]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _stable_id(*parts: str) -> str:
    """Create a deterministic short SHA-256 ID for idempotent DuckDB/LanceDB upserts."""
    raw = "|".join(p.strip().lower() for p in parts if p)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def chunk_text(
    text: str,
    max_words: int = 280,
    overlap_words: int = 45,
    max_chunks: int = 35,
) -> list[str]:
    """Split long SEC filing sections into overlapping word windows for RAG."""
    cleaned = _clean_whitespace(text)
    if not cleaned:
        return []
    words = cleaned.split(" ")
    if len(words) <= max_words:
        return [cleaned]

    step = max(1, max_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + max_words])
        if piece:
            chunks.append(piece)
        if len(chunks) >= max_chunks or start + max_words >= len(words):
            break
    return chunks


@dataclass(slots=True)
class TextFeedConfig:
    """Polling intervals and API credentials for free text/sentiment sources."""

    sec_identity: str = "LocalQuantResearch researcher@example.com"
    finnhub_api_key: Optional[str] = None
    marketaux_api_key: Optional[str] = None
    stockgeist_api_key: Optional[str] = None

    finnhub_poll_seconds: int = 60
    marketaux_poll_seconds: int = 900      # 15 min -> stays safely under 100 req/day free cap
    social_poll_seconds: int = 300         # 5 min cadence aligned with bar close
    filings_poll_seconds: int = 3600       # 60 min refresh for SEC 8-K/10-Q + yfinance profile
    apewisdom_pages: int = 3               # Top 300 trending stocks on Reddit


class TextFeedManager:
    """Coordinates free news, social mention, and SEC/fundamental ingestion workers."""

    FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"
    MARKETAUX_NEWS_URL = "https://api.marketaux.com/v1/news/all"
    APEWISDOM_URL_TMPL = "https://apewisdom.io/api/v1.0/filter/all-stocks/page/{page}"

    def __init__(
        self,
        storage: StorageManager,
        symbols: list[str],
        config: TextFeedConfig,
        on_news_batch: Optional[NewsBatchCallback] = None,
        embed_fn: Optional[EmbedCallback] = None,
    ) -> None:
        self.storage = storage
        self.symbols = sorted({s.upper() for s in symbols})
        self.config = config
        self.on_news_batch = on_news_batch
        self.embed_fn = embed_fn

        self._stop_event = asyncio.Event()
        self._seen_news_ids: set[str] = set()
        self._seen_filing_accessions: set[str] = set()
        self._http: Optional[httpx.AsyncClient] = None

        if edgar_set_identity is not None and self.config.sec_identity:
            edgar_set_identity(self.config.sec_identity)

    # ------------------------------------------------------------------
    # Lifecycle & Background Polling Orchestration
    # ------------------------------------------------------------------

    async def start_polling(self) -> None:
        """Launch staggered background polling loops inside the caller's event loop."""
        self._stop_event.clear()
        timeout = httpx.Timeout(20.0, connect=10.0)
        async with httpx.AsyncClient(
            timeout=timeout,
            headers={"User-Agent": self.config.sec_identity},
        ) as client:
            self._http = client
            tasks = [
                asyncio.create_task(self._finnhub_loop(), name="poll_finnhub"),
                asyncio.create_task(self._marketaux_loop(), name="poll_marketaux"),
                asyncio.create_task(self._social_loop(), name="poll_social"),
                asyncio.create_task(self._fundamentals_loop(), name="poll_fundamentals"),
            ]
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            finally:
                self._http = None

    async def stop_polling(self) -> None:
        """Signal all background pollers to exit cleanly."""
        self._stop_event.set()

    async def _sleep_or_stop(self, seconds: float) -> bool:
        """Return True if stop was requested during sleep."""
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
            return True
        except asyncio.TimeoutError:
            return False

    # ------------------------------------------------------------------
    # 1. Breaking News Pollers (Finnhub & Marketaux)
    # ------------------------------------------------------------------

    async def _finnhub_loop(self) -> None:
        if not self.config.finnhub_api_key:
            logger.info("FINNHUB_API_KEY not set; skipping Finnhub news poller.")
            return

        while not self._stop_event.is_set():
            try:
                items = await self.fetch_finnhub_news(lookback_days=2)
                if items:
                    await self._dispatch_news_batch(items)
            except Exception as exc:
                logger.warning("Finnhub poll failed: %s", exc)

            if await self._sleep_or_stop(self.config.finnhub_poll_seconds):
                break

    async def fetch_finnhub_news(self, lookback_days: int = 2) -> list[dict[str, Any]]:
        """Fetch recent company headlines from Finnhub REST API."""
        if not self.config.finnhub_api_key or self._http is None:
            return []

        now = _utc_now()
        from_str = (now - timedelta(days=lookback_days)).date().isoformat()
        to_str = now.date().isoformat()
        collected: list[dict[str, Any]] = []

        for sym in self.symbols:
            resp = await self._http.get(
                self.FINNHUB_NEWS_URL,
                params={
                    "symbol": sym,
                    "from": from_str,
                    "to": to_str,
                    "token": self.config.finnhub_api_key,
                },
            )
            if resp.status_code == 429:
                logger.warning("Finnhub rate limit hit (429); backing off.")
                break
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, list):
                continue

            for art in payload:
                headline = _clean_whitespace(str(art.get("headline", "")))
                if not headline:
                    continue
                unix_ts = art.get("datetime")
                if not unix_ts:
                    continue
                published_at = datetime.fromtimestamp(float(unix_ts), tz=timezone.utc)
                url = str(art.get("url") or "")
                event_id = _stable_id("finnhub", sym, str(art.get("id") or headline))

                if event_id in self._seen_news_ids:
                    continue
                self._seen_news_ids.add(event_id)

                collected.append(
                    {
                        "event_id": event_id,
                        "symbol": sym,
                        "source": f"finnhub:{art.get('source') or 'wire'}",
                        "published_at": published_at,
                        "headline": headline,
                        "summary": _clean_whitespace(str(art.get("summary") or "")),
                        "url": url,
                    }
                )

            # Respect Finnhub burst limits across multi-ticker watchlists.
            await asyncio.sleep(0.25)

        return collected

    async def _marketaux_loop(self) -> None:
        if not self.config.marketaux_api_key:
            logger.info("MARKETAUX_API_KEY not set; skipping Marketaux news poller.")
            return

        # Stagger startup slightly behind Finnhub.
        if await self._sleep_or_stop(5.0):
            return

        while not self._stop_event.is_set():
            try:
                items = await self.fetch_marketaux_news(lookback_hours=6)
                if items:
                    await self._dispatch_news_batch(items)
            except Exception as exc:
                logger.warning("Marketaux poll failed: %s", exc)

            if await self._sleep_or_stop(self.config.marketaux_poll_seconds):
                break

    async def fetch_marketaux_news(self, lookback_hours: int = 6) -> list[dict[str, Any]]:
        """Batch-query Marketaux in one call for all symbols to conserve daily quota."""
        if not self.config.marketaux_api_key or self._http is None:
            return []

        published_after = (_utc_now() - timedelta(hours=lookback_hours)).strftime(
            "%Y-%m-%dT%H:%M"
        )
        resp = await self._http.get(
            self.MARKETAUX_NEWS_URL,
            params={
                "symbols": ",".join(self.symbols),
                "filter_entities": "true",
                "language": "en",
                "published_after": published_after,
                "api_token": self.config.marketaux_api_key,
            },
        )
        if resp.status_code in (402, 429):
            logger.warning("Marketaux quota/rate limit reached (%d).", resp.status_code)
            return []
        resp.raise_for_status()
        articles = resp.json().get("data", [])

        collected: list[dict[str, Any]] = []
        tracked_set = set(self.symbols)

        for art in articles:
            title = _clean_whitespace(str(art.get("title", "")))
            if not title:
                continue
            pub_raw = art.get("published_at")
            try:
                published_at = datetime.fromisoformat(
                    str(pub_raw).replace("Z", "+00:00")
                ).astimezone(timezone.utc)
            except Exception:
                published_at = _utc_now()

            description = _clean_whitespace(str(art.get("description") or ""))
            snippet = _clean_whitespace(str(art.get("snippet") or ""))
            summary = description or snippet
            url = str(art.get("url") or "")
            source_name = str(art.get("source") or "marketaux")

            entities = art.get("entities") or []
            matched_syms = {
                str(e.get("symbol", "")).upper()
                for e in entities
                if str(e.get("symbol", "")).upper() in tracked_set
            }
            if not matched_syms and len(self.symbols) == 1:
                matched_syms = {self.symbols[0]}

            for sym in matched_syms:
                event_id = _stable_id("marketaux", sym, str(art.get("uuid") or title))
                if event_id in self._seen_news_ids:
                    continue
                self._seen_news_ids.add(event_id)

                collected.append(
                    {
                        "event_id": event_id,
                        "symbol": sym,
                        "source": f"marketaux:{source_name}",
                        "published_at": published_at,
                        "headline": title,
                        "summary": summary,
                        "url": url,
                    }
                )

        return collected

    async def _dispatch_news_batch(self, items: list[dict[str, Any]]) -> None:
        """Forward new headlines to FinSense-ModernBERT and optionally index into LanceDB."""
        logger.info("Ingested %d new headlines across watched symbols.", len(items))

        if self.on_news_batch is not None:
            try:
                res = self.on_news_batch(items)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.exception("on_news_batch callback failed: %s", exc)

        # Also index article summaries into LanceDB so Loop 1 LLM has recent news context.
        if self.embed_fn is not None:
            texts: list[str] = []
            meta: list[dict[str, Any]] = []
            for item in items:
                body = (
                    f"{item['headline']}. {item['summary']}"
                    if item.get("summary")
                    else item["headline"]
                )
                texts.append(body)
                meta.append(item)

            try:
                vectors = await asyncio.to_thread(self.embed_fn, texts)
                chunks = [
                    {
                        "chunk_id": f"news_{m['event_id']}",
                        "symbol": m["symbol"],
                        "doc_type": "news",
                        "section": "headline_summary",
                        "published_at": m["published_at"].isoformat(),
                        "source": m["source"],
                        "text": txt,
                        "vector": vec,
                    }
                    for m, txt, vec in zip(meta, texts, vectors)
                ]
                await asyncio.to_thread(self.storage.upsert_document_chunks, chunks)
            except Exception as exc:
                logger.warning("Failed to embed/index news batch into LanceDB: %s", exc)

    # ------------------------------------------------------------------
    # 2. Social Sentiment & Retail Attention Pollers (ApeWisdom + StockGeist)
    # ------------------------------------------------------------------

    async def _social_loop(self) -> None:
        while not self._stop_event.is_set():
            rows: list[dict[str, Any]] = []
            try:
                rows.extend(await self.fetch_apewisdom_mentions())
            except Exception as exc:
                logger.warning("ApeWisdom poll failed: %s", exc)

            if self.config.stockgeist_api_key:
                try:
                    sg_rows = await asyncio.to_thread(self.fetch_stockgeist_mentions)
                    rows.extend(sg_rows)
                except Exception as exc:
                    logger.warning("StockGeist poll failed: %s", exc)

            if rows:
                written = await asyncio.to_thread(
                    self.storage.upsert_social_metrics, rows
                )
                logger.info("Persisted %d social metric snapshots.", written)

            if await self._sleep_or_stop(self.config.social_poll_seconds):
                break

    async def fetch_apewisdom_mentions(self) -> list[dict[str, Any]]:
        """Query ApeWisdom free REST API for Reddit mention count, rank, and upvotes."""
        if self._http is None:
            return []

        now = _utc_now()
        tracked = set(self.symbols)
        found: dict[str, dict[str, Any]] = {}

        for page in range(1, self.config.apewisdom_pages + 1):
            url = self.APEWISDOM_URL_TMPL.format(page=page)
            resp = await self._http.get(url)
            if resp.status_code != 200:
                break
            results = resp.json().get("results", [])
            if not results:
                break

            for entry in results:
                ticker = str(entry.get("ticker", "")).upper()
                if ticker in tracked:
                    found[ticker] = {
                        "symbol": ticker,
                        "ts": now,
                        "source": "apewisdom_reddit",
                        "mentions": int(entry.get("mentions") or 0),
                        "rank": int(entry["rank"]) if entry.get("rank") else None,
                        "upvotes": (
                            int(entry["upvotes"]) if entry.get("upvotes") is not None else None
                        ),
                    }

            if len(found) == len(tracked):
                break

        # Explicitly record 0 mentions for quiet tracked tickers so z-scores stay continuous.
        for sym in tracked:
            if sym not in found:
                found[sym] = {
                    "symbol": sym,
                    "ts": now,
                    "source": "apewisdom_reddit",
                    "mentions": 0,
                    "rank": None,
                    "upvotes": 0,
                }

        return list(found.values())

    def fetch_stockgeist_mentions(self) -> list[dict[str, Any]]:
        """Fetch 1-hour message volume from StockGeist (optional free-tier credits)."""
        if not self.config.stockgeist_api_key or StockGeistClient is None:
            return []

        client = StockGeistClient(token=self.config.stockgeist_api_key)
        now = _utc_now()
        rows: list[dict[str, Any]] = []

        for sym in self.symbols:
            try:
                resp = client.get_message_metrics(symbol=sym, timeframe="1h")
                data = getattr(resp, "as_dict", None) or {}
                counts = data.get("total_count") or []
                latest_count = int(counts[-1]) if counts else 0
                rows.append(
                    {
                        "symbol": sym,
                        "ts": now,
                        "source": "stockgeist_1h",
                        "mentions": latest_count,
                        "rank": None,
                        "upvotes": None,
                    }
                )
            except Exception as exc:
                logger.debug("StockGeist lookup skipped for %s: %s", sym, exc)

        return rows

    # ------------------------------------------------------------------
    # 3. Fundamentals & SEC Filings (yfinance + edgartools -> LanceDB)
    # ------------------------------------------------------------------

    async def _fundamentals_loop(self) -> None:
        while not self._stop_event.is_set():
            for sym in self.symbols:
                if self._stop_event.is_set():
                    break
                try:
                    await asyncio.to_thread(self.refresh_company_fundamentals, sym)
                except Exception as exc:
                    logger.warning("Fundamentals refresh failed for %s: %s", sym, exc)

            if await self._sleep_or_stop(self.config.filings_poll_seconds):
                break

    def refresh_company_fundamentals(
        self,
        symbol: str,
        max_filings_per_form: int = 2,
    ) -> int:
        """Pull yfinance profile + recent SEC 10-K/10-Q/8-K filings and index to LanceDB."""
        sym = symbol.upper()
        raw_docs: list[dict[str, Any]] = []

        # A. yfinance company snapshot (valuation ratios, guidance context, description)
        profile_doc = self._build_yfinance_profile_doc(sym)
        if profile_doc is not None:
            raw_docs.append(profile_doc)

        # B. SEC EDGAR filings via edgartools
        if EdgarCompany is not None:
            raw_docs.extend(self._extract_sec_filing_docs(sym, max_filings_per_form))
        else:
            logger.debug("edgartools not installed; skipping SEC EDGAR ingestion.")

        if not raw_docs:
            return 0

        if self.embed_fn is None:
            logger.info(
                "Prepared %d fundamental/SEC chunks for %s (no embed_fn configured; skipped LanceDB write).",
                len(raw_docs),
                sym,
            )
            return len(raw_docs)

        texts = [d["text"] for d in raw_docs]
        vectors = self.embed_fn(texts)
        chunks_to_store = []
        for doc, vec in zip(raw_docs, vectors):
            doc["vector"] = vec
            chunks_to_store.append(doc)

        written = self.storage.upsert_document_chunks(chunks_to_store)
        logger.info("Indexed %d fundamental/SEC RAG chunks for %s.", written, sym)
        return written

    @staticmethod
    def _build_yfinance_profile_doc(symbol: str) -> Optional[dict[str, Any]]:
        try:
            info = yf.Ticker(symbol).info or {}
        except Exception as exc:
            logger.warning("yfinance info fetch failed for %s: %s", symbol, exc)
            return None

        if not info:
            return None

        fields = [
            f"Company: {info.get('longName') or symbol} ({symbol})",
            f"Sector: {info.get('sector', 'N/A')} | Industry: {info.get('industry', 'N/A')}",
            f"Market Cap: {info.get('marketCap', 'N/A')} | Trailing P/E: {info.get('trailingPE', 'N/A')} | Forward P/E: {info.get('forwardPE', 'N/A')}",
            f"Revenue Growth: {info.get('revenueGrowth', 'N/A')} | Gross Margins: {info.get('grossMargins', 'N/A')} | Operating Margins: {info.get('operatingMargins', 'N/A')}",
            f"Debt to Equity: {info.get('debtToEquity', 'N/A')} | Beta: {info.get('beta', 'N/A')} | Short % Float: {info.get('shortPercentOfFloat', 'N/A')}",
            f"52W Range: {info.get('fiftyTwoWeekLow', 'N/A')} - {info.get('fiftyTwoWeekHigh', 'N/A')} | Analyst Target Mean: {info.get('targetMeanPrice', 'N/A')}",
            f"Business Summary: {_clean_whitespace(str(info.get('longBusinessSummary') or ''))}",
        ]
        now_date = _utc_now().date().isoformat()
        return {
            "chunk_id": f"yf_profile_{symbol}_{now_date}",
            "symbol": symbol,
            "doc_type": "profile",
            "section": "fundamentals_snapshot",
            "published_at": _utc_now().isoformat(),
            "source": "yfinance",
            "text": " | ".join(fields),
        }

    def _extract_sec_filing_docs(
        self,
        symbol: str,
        max_filings_per_form: int = 2,
    ) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        try:
            company = EdgarCompany(symbol)
            filings = company.get_filings(form=["10-K", "10-Q", "8-K"]).head(
                max_filings_per_form * 3
            )
        except Exception as exc:
            logger.warning("edgartools lookup failed for %s: %s", symbol, exc)
            return docs

        per_form_counts: dict[str, int] = {}
        for filing in filings:
            form = str(getattr(filing, "form", "SEC")).upper()
            if per_form_counts.get(form, 0) >= max_filings_per_form:
                continue

            accession = str(getattr(filing, "accession_number", ""))
            if accession and accession in self._seen_filing_accessions:
                continue

            filing_date = str(getattr(filing, "filing_date", _utc_now().date().isoformat()))
            sections = self._extract_sections_from_filing(filing, form)
            if not sections:
                continue

            per_form_counts[form] = per_form_counts.get(form, 0) + 1
            if accession:
                self._seen_filing_accessions.add(accession)

            for sec_name, sec_text in sections.items():
                for idx, piece in enumerate(chunk_text(sec_text)):
                    chunk_id = _stable_id(symbol, form, accession, sec_name, str(idx))
                    docs.append(
                        {
                            "chunk_id": f"sec_{chunk_id}",
                            "symbol": symbol,
                            "doc_type": form,
                            "section": sec_name,
                            "published_at": filing_date,
                            "source": "SEC_EDGAR",
                            "text": piece,
                        }
                    )

        return docs

    @staticmethod
    def _extract_sections_from_filing(filing: Any, form: str) -> dict[str, str]:
        """Extract high-signal narrative sections with graceful raw-text fallback."""
        sections: dict[str, str] = {}
        try:
            obj = filing.obj()
        except Exception:
            obj = None

        if obj is not None:
            # Prefer MD&A and Risk Factors for 10-K/10-Q; items for 8-K events.
            candidate_keys: list[tuple[str, str]] = []
            if form == "10-K":
                candidate_keys = [
                    ("Item 1A", "Risk Factors"),
                    ("Item 7", "MD&A"),
                    ("Item 1", "Business"),
                ]
            elif form == "10-Q":
                candidate_keys = [
                    ("Part I, Item 2", "MD&A"),
                    ("Part II, Item 1A", "Risk Factors"),
                ]
            elif form == "8-K":
                items = getattr(obj, "items", None) or []
                candidate_keys = [(str(it), f"8-K {it}") for it in list(items)[:4]]

            for key, label in candidate_keys:
                try:
                    content = obj[key]
                    if content and len(str(content).strip()) > 120:
                        sections[label] = str(content)
                except Exception:
                    continue

        # Fallback if structured item keys differ for an older or non-standard filing.
        if not sections:
            try:
                raw_text = filing.text() if callable(getattr(filing, "text", None)) else str(getattr(filing, "text", ""))
                if raw_text and len(raw_text.strip()) > 120:
                    sections["Full Filing Excerpt"] = raw_text[:25_000]
            except Exception:
                pass

        return sections


# ----------------------------------------------------------------------
# Quick Local Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv

    logging.basicConfig(level=logging.INFO)
    load_dotenv()

    async def _smoke_test() -> None:
        cfg = TextFeedConfig(
            sec_identity=os.getenv("SEC_IDENTITY", "LocalQuantResearch test@example.com"),
            finnhub_api_key=os.getenv("FINNHUB_API_KEY"),
            marketaux_api_key=os.getenv("MARKETAUX_API_KEY"),
            stockgeist_api_key=os.getenv("STOCKGEIST_API_KEY"),
        )

        with StorageManager(
            duckdb_path="data/store_smoke_test/test.duckdb",
            lancedb_dir="data/store_smoke_test/test_lancedb",
            embedding_dim=4,
        ) as store:
            # Dummy 4-dim embedder solely for offline smoke testing.
            dummy_embed = lambda texts: [[0.25, 0.25, 0.25, 0.25] for _ in texts]

            feeds = TextFeedManager(
                storage=store,
                symbols=["NVDA"],
                config=cfg,
                on_news_batch=lambda batch: print(f"Received {len(batch)} headlines"),
                embed_fn=dummy_embed,
            )

            async with httpx.AsyncClient(timeout=20.0) as client:
                feeds._http = client
                social = await feeds.fetch_apewisdom_mentions()
                print("ApeWisdom snapshot:", social)

                if cfg.finnhub_api_key:
                    fh = await feeds.fetch_finnhub_news(lookback_days=2)
                    print(f"Finnhub headlines fetched: {len(fh)}")
                    if fh:
                        print("Sample headline:", fh[0]["headline"])

            count = feeds.refresh_company_fundamentals("NVDA", max_filings_per_form=1)
            print("Indexed fundamental/SEC chunks:", count)

    asyncio.run(_smoke_test())