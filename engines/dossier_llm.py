"""Loop 1 RAG synthesis engine: BGE embeddings/reranker + Ollama structured dossier."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional, Sequence

import httpx
import numpy as np
import torch
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import CrossEncoder, SentenceTransformer

from data.storage import StorageManager

logger = logging.getLogger(__name__)

DossierCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _extract_json_object(raw_text: str) -> str:
    """Strip optional <think> blocks or markdown fences and isolate the JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class DossierOutput(BaseModel):
    """Strict structured output contract enforced via Ollama `format` JSON schema."""

    macro_bias: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description=(
            "Fundamental and news regime bias from -1.0 (strongly bearish) to "
            "+1.0 (strongly bullish). Use values near 0.0 when evidence is mixed or sparse."
        ),
    )
    summary_md: str = Field(
        ...,
        min_length=20,
        max_length=1400,
        description=(
            "Concise 3-5 sentence markdown company and intraday catalyst briefing "
            "citing only supplied facts and pre-computed metrics."
        ),
    )
    catalysts: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Up to 5 specific active bullish or event catalysts from the evidence.",
    )
    risks: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Up to 5 specific active bearish risks or headwinds from the evidence.",
    )


@dataclass(slots=True)
class DossierConfig:
    """Configuration for Ollama LLM, BGE retrieval models, and refresh cadence."""

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:14b"
    ollama_num_ctx: int = 16384
    ollama_keep_alive: str = "30m"
    ollama_timeout_seconds: float = 120.0
    # Leave None to respect model/Ollama default, or set False/True explicitly.
    ollama_think: Optional[bool] = None

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    retrieval_device: str = "auto"  # "auto" | "cuda" | "cpu"
    embed_batch_size: int = 32
    rerank_batch_size: int = 16

    retrieval_candidates_per_bucket: int = 10
    rerank_top_k: int = 8
    refresh_interval_seconds: int = 1800   # 30 minutes baseline cadence
    shock_cooldown_seconds: int = 180      # Min seconds between shock-triggered runs


class DossierEngine:
    """Coordinates BGE RAG retrieval and local Ollama Qwen 3 company briefings."""

    SYSTEM_PROMPT = (
        "You are a disciplined institutional equity research analyst writing concise "
        "intraday dossiers to inform a quantitative 5-minute trading system.\n"
        "Strict rules:\n"
        "1. Rely ONLY on the pre-computed market metrics, scored headlines, and retrieved "
        "SEC/news passages provided in the user prompt.\n"
        "2. Never invent numbers, dates, earnings results, or price targets, and never "
        "perform new financial calculations.\n"
        "3. Calibrate `macro_bias` conservatively between -1.0 and +1.0:\n"
        "   - Near 0.0 (-0.15 to +0.15) when news is routine, mixed, or sparse.\n"
        "   - Moderate (+/-0.25 to +/-0.55) for clear guidance trends, analyst revisions, "
        "or persistent fundamental headwinds.\n"
        "   - Strong (+/-0.60 to +/-1.0) only for major verified catalysts (earnings beats/misses, "
        "8-K material events, regulatory shocks, M&A).\n"
        "4. Return valid JSON ONLY matching the exact requested schema."
    )

    def __init__(
        self,
        storage: StorageManager,
        symbols: list[str],
        config: Optional[DossierConfig] = None,
        on_dossier_updated: Optional[DossierCallback] = None,
    ) -> None:
        self.storage = storage
        self.symbols = sorted({s.upper() for s in symbols})
        self.config = config or DossierConfig()
        self.on_dossier_updated = on_dossier_updated

        self._embed_lock = threading.Lock()
        self._rerank_lock = threading.Lock()
        self._symbol_locks: dict[str, asyncio.Lock] = {}
        self._last_shock_refresh: dict[str, float] = {}
        self._stop_event = asyncio.Event()
        self._wake_queue: asyncio.Queue[tuple[str, Optional[dict[str, Any]]]] = asyncio.Queue()

        device = self._resolve_device(self.config.retrieval_device)
        logger.info(
            "Loading retrieval models (%s, %s) on %s...",
            self.config.embedding_model,
            self.config.reranker_model,
            device,
        )

        self.embedder = SentenceTransformer(
            self.config.embedding_model,
            device=device,
        )
        self.reranker = CrossEncoder(
            self.config.reranker_model,
            device=device,
            max_length=512,
        )
        self.embedding_dim = int(self.embedder.get_sentence_embedding_dimension() or 768)

        if self.embedding_dim != self.storage.embedding_dim:
            logger.warning(
                "Embedding dimension mismatch: embedder=%d vs storage=%d",
                self.embedding_dim,
                self.storage.embedding_dim,
            )

    @staticmethod
    def _resolve_device(requested: str) -> str:
        req = requested.lower()
        if req == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if req == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested for DossierEngine retrieval; falling back to CPU.")
            return "cpu"
        return req

    def _get_symbol_lock(self, symbol: str) -> asyncio.Lock:
        sym = symbol.upper()
        lock = self._symbol_locks.get(sym)
        if lock is None:
            lock = asyncio.Lock()
            self._symbol_locks[sym] = lock
        return lock

    # ------------------------------------------------------------------
    # 1. Shared Embedding & Reranking Helpers (Injected into TextFeedManager)
    # ------------------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document/news chunks without query instruction (BGE v1.5 spec)."""
        if not texts:
            return []
        cleaned = [str(t or "").strip() for t in texts]
        with self._embed_lock, torch.inference_mode():
            arr = self.embedder.encode(
                cleaned,
                batch_size=self.config.embed_batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return arr.astype(np.float32).tolist()

    def embed_query(self, query_text: str) -> list[float]:
        """Embed a search query using BGE v1.5's retrieval prefix."""
        prefixed = f"{BGE_QUERY_INSTRUCTION}{query_text.strip()}"
        with self._embed_lock, torch.inference_mode():
            arr = self.embedder.encode(
                [prefixed],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return arr[0].astype(np.float32).tolist()

    def rerank_passages(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Score candidate RAG chunks with BGE CrossEncoder and keep top-K."""
        if not candidates:
            return []
        limit = top_k or self.config.rerank_top_k
        pairs = [(query, str(c.get("text", ""))) for c in candidates]
        with self._rerank_lock, torch.inference_mode():
            scores = self.reranker.predict(
                pairs,
                batch_size=self.config.rerank_batch_size,
                show_progress_bar=False,
            )

        ranked: list[tuple[float, dict[str, Any]]] = []
        for score, item in zip(scores, candidates):
            enriched = dict(item)
            enriched["rerank_score"] = float(score)
            ranked.append((float(score), enriched))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in ranked[:limit]]

    # ------------------------------------------------------------------
    # 2. Hybrid Retrieval + Deterministic Pre-Computed Market Context
    # ------------------------------------------------------------------

    def retrieve_evidence(
        self,
        symbol: str,
        shock_context: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Pull balanced fundamental + news chunks from LanceDB and rerank."""
        sym = symbol.upper()
        k_bucket = self.config.retrieval_candidates_per_bucket

        fundamental_query = (
            f"{sym} revenue growth gross margin guidance outlook balance sheet "
            f"debt demand supply chain risks"
        )
        news_query = (
            f"{sym} breaking news catalyst earnings upgrade downgrade guidance regulatory"
        )
        if shock_context and shock_context.get("headline"):
            news_query = f"{sym} {shock_context['headline']} {news_query}"

        fund_vec = self.embed_query(fundamental_query)
        news_vec = self.embed_query(news_query)

        fund_hits = self.storage.hybrid_search_chunks(
            symbol=sym,
            query_text=fundamental_query,
            query_vector=fund_vec,
            limit=k_bucket,
            doc_types=["profile", "10-K", "10-Q", "8-K"],
        )
        news_hits = self.storage.hybrid_search_chunks(
            symbol=sym,
            query_text=news_query,
            query_vector=news_vec,
            limit=k_bucket,
            doc_types=["news"],
        )

        # Deduplicate while preserving both buckets before cross-encoder scoring.
        deduped: dict[str, dict[str, Any]] = {}
        for chunk in fund_hits + news_hits:
            cid = str(chunk.get("chunk_id", ""))
            if cid and cid not in deduped:
                deduped[cid] = chunk

        if not deduped:
            return []

        rerank_query = (
            f"Key fundamental health, risks, and immediate intraday catalysts for {sym}. "
            + (f"Breaking headline: {shock_context['headline']}" if shock_context else "")
        )
        return self.rerank_passages(
            query=rerank_query,
            candidates=list(deduped.values()),
            top_k=self.config.rerank_top_k,
        )

    def _build_precomputed_context(
        self,
        symbol: str,
        as_of: datetime,
        shock_context: Optional[dict[str, Any]] = None,
    ) -> str:
        """Compute exact read-only market, sentiment, and social metrics in Python."""
        sym = symbol.upper()
        lines: list[str] = [
            f"Ticker: {sym}",
            f"Snapshot UTC: {as_of.strftime('%Y-%m-%d %H:%M UTC')}",
        ]

        if shock_context:
            lines.append(
                f"URGENT TRIGGER: Breaking news shock detected — "
                f"\"{shock_context.get('headline', '')}\" "
                f"(polarity={shock_context.get('polarity', 0.0):+.2f}, "
                f"news_vol_z={shock_context.get('news_volume_zscore', 0.0):+.2f})"
            )

        # A. Pre-computed intraday bar stats
        bars = self.storage.get_recent_bars(sym, limit=78)  # ~1 regular session of 5m bars
        if not bars.empty:
            last = bars.iloc[-1]
            first = bars.iloc[0]
            close_px = float(last["close"])
            open_px = float(first["open"])
            session_ret_pct = ((close_px - open_px) / open_px * 100.0) if open_px > 0 else 0.0

            bar_ret_pct = 0.0
            if len(bars) >= 2 and float(bars.iloc[-2]["close"]) > 0:
                prev_c = float(bars.iloc[-2]["close"])
                bar_ret_pct = (close_px - prev_c) / prev_c * 100.0

            vwap_str = "N/A"
            if last.get("vwap") is not None and not np.isnan(last["vwap"]) and float(last["vwap"]) > 0:
                vwap_val = float(last["vwap"])
                vwap_diff_pct = (close_px - vwap_val) / vwap_val * 100.0
                vwap_str = f"{vwap_val:.2f} ({vwap_diff_pct:+.2f}% vs close)"

            lines.append(
                f"Market Snapshot (last {len(bars)} x 5m bars): "
                f"Last Close={close_px:.2f} | Last 5m Change={bar_ret_pct:+.2f}% | "
                f"Window Return={session_ret_pct:+.2f}% | "
                f"Range={float(bars['low'].min()):.2f}-{float(bars['high'].max()):.2f} | "
                f"VWAP={vwap_str}"
            )
        else:
            lines.append("Market Snapshot: No 5-minute bars stored yet.")

        # B. Recent scored headlines from FinSense-ModernBERT
        sent_df = self.storage.get_sentiment_window(sym, as_of=as_of, lookback_minutes=240)
        if not sent_df.empty:
            recent = sent_df.tail(8).iloc[::-1]
            avg_pol = float(sent_df["polarity"].mean())
            lines.append(
                f"Recent Scored Headlines (last 4h, count={len(sent_df)}, mean_polarity={avg_pol:+.2f}):"
            )
            for _, row in recent.iterrows():
                pub_ts = row["published_at"]
                if hasattr(pub_ts, "to_pydatetime"):
                    pub_ts = pub_ts.to_pydatetime()
                if pub_ts.tzinfo is None:
                    pub_ts = pub_ts.replace(tzinfo=timezone.utc)
                age_min = max(0.0, (as_of - pub_ts.astimezone(timezone.utc)).total_seconds() / 60.0)
                lines.append(
                    f"  - [{age_min:.0f}m ago | pol={float(row['polarity']):+.2f} | {row['source']}] "
                    f"{row['headline']}"
                )
        else:
            lines.append("Recent Scored Headlines (last 4h): None recorded.")

        # C. Latest social attention metrics
        social_df = self.storage.get_latest_social_metrics(sym, as_of=as_of, lookback_hours=24)
        if not social_df.empty:
            latest_by_src = social_df.groupby("source", as_index=False).last()
            parts = []
            for _, r in latest_by_src.iterrows():
                rank_str = f", rank=#{int(r['rank'])}" if r["rank"] is not None and not np.isnan(r["rank"]) else ""
                parts.append(f"{r['source']}: {int(r['mentions'])} mentions{rank_str}")
            lines.append("Social Attention (latest snapshot): " + " | ".join(parts))

        return "\n".join(lines)

    def _build_user_prompt(
        self,
        symbol: str,
        market_context: str,
        passages: list[dict[str, Any]],
    ) -> str:
        sections = [
            "=== PRE-COMPUTED MARKET & SENTIMENT METRICS (READ-ONLY) ===",
            market_context,
            "",
            "=== RETRIEVED COMPANY FILINGS, PROFILE & NEWS PASSAGES ===",
        ]
        if passages:
            for idx, p in enumerate(passages, start=1):
                header = (
                    f"[{idx}] ({p.get('doc_type', 'doc')} | {p.get('section', '')} | "
                    f"{p.get('published_at', '')} | {p.get('source', '')})"
                )
                sections.append(f"{header}\n{p.get('text', '').strip()}")
        else:
            sections.append("No SEC filings or archived articles indexed yet.")

        sections.extend(
            [
                "",
                "=== REQUIRED OUTPUT ===",
                f"Synthesize the current company overview, active catalysts, key risks, "
                f"and `macro_bias` (-1.0 to +1.0) for {symbol.upper()}. "
                f"Return JSON strictly adhering to the schema.",
            ]
        )
        return "\n".join(sections)

    # ------------------------------------------------------------------
    # 3. Ollama Structured Generation & DuckDB Persistence
    # ------------------------------------------------------------------

    async def _call_ollama_structured(
        self,
        user_prompt: str,
        max_retries: int = 2,
    ) -> DossierOutput:
        """Invoke Ollama native `/api/chat` with Pydantic JSON Schema constraint."""
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        schema = DossierOutput.model_json_schema()

        payload: dict[str, Any] = {
            "model": self.config.ollama_model,
            "stream": False,
            "format": schema,
            "keep_alive": self.config.ollama_keep_alive,
            "options": {
                "temperature": 0.0,
                "num_ctx": self.config.ollama_num_ctx,
            },
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.config.ollama_think is not None:
            payload["think"] = self.config.ollama_think

        timeout = httpx.Timeout(self.config.ollama_timeout_seconds, connect=10.0)
        last_error: Optional[Exception] = None

        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(1, max_retries + 1):
                try:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    content = str(data.get("message", {}).get("content") or "").strip()
                    if not content:
                        raise ValueError("Ollama returned empty message content.")

                    try:
                        parsed = DossierOutput.model_validate_json(content)
                    except ValidationError:
                        # Fallback: strip <think> or markdown fences and clamp macro_bias.
                        extracted = _extract_json_object(content)
                        raw_obj = json.loads(extracted)
                        if "macro_bias" in raw_obj:
                            raw_obj["macro_bias"] = max(
                                -1.0, min(1.0, float(raw_obj["macro_bias"]))
                            )
                        parsed = DossierOutput.model_validate(raw_obj)

                    return parsed
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "Ollama dossier generation attempt %d/%d failed: %s",
                        attempt,
                        max_retries,
                        exc,
                    )
                    if attempt < max_retries:
                        await asyncio.sleep(2.0)

        raise RuntimeError(f"Ollama dossier generation failed after {max_retries} attempts: {last_error}")

    async def refresh_symbol(
        self,
        symbol: str,
        shock_context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run one end-to-end RAG + Ollama briefing cycle for `symbol` and persist it."""
        sym = symbol.upper()
        lock = self._get_symbol_lock(sym)

        async with lock:
            started = time.perf_counter()
            now = _utc_now()

            # Retrieve & rerank off the event loop so live 5m bars never stall.
            passages, market_context = await asyncio.gather(
                asyncio.to_thread(self.retrieve_evidence, sym, shock_context),
                asyncio.to_thread(self._build_precomputed_context, sym, now, shock_context),
            )

            user_prompt = self._build_user_prompt(sym, market_context, passages)
            dossier = await self._call_ollama_structured(user_prompt)

            await asyncio.to_thread(
                self.storage.save_dossier_snapshot,
                sym,
                dossier.macro_bias,
                dossier.summary_md,
                dossier.catalysts,
                dossier.risks,
                self.config.ollama_model,
                now,
            )

            elapsed = time.perf_counter() - started
            snapshot = {
                "symbol": sym,
                "generated_at": now,
                "macro_bias": dossier.macro_bias,
                "summary_md": dossier.summary_md,
                "catalysts": dossier.catalysts,
                "risks": dossier.risks,
                "model_name": self.config.ollama_model,
                "evidence_count": len(passages),
                "elapsed_seconds": round(elapsed, 2),
            }

            logger.info(
                "Dossier updated | %s | macro_bias=%+.2f | chunks=%d | %.2fs",
                sym,
                dossier.macro_bias,
                len(passages),
                elapsed,
            )

            if self.on_dossier_updated is not None:
                try:
                    res = self.on_dossier_updated(sym, snapshot)
                    if inspect.isawaitable(res):
                        await res
                except Exception as exc:
                    logger.exception("on_dossier_updated callback failed for %s: %s", sym, exc)

            return snapshot

    # ------------------------------------------------------------------
    # 4. Async Background Loop & Sentiment Shock Hook
    # ------------------------------------------------------------------

    async def handle_sentiment_shock(
        self,
        symbol: str,
        shock_payload: dict[str, Any],
    ) -> None:
        """Async callback wired directly into `SentimentScorer(on_sentiment_shock=...)`."""
        sym = symbol.upper()
        if sym not in self.symbols:
            return

        now_mono = time.monotonic()
        last_mono = self._last_shock_refresh.get(sym, 0.0)
        if (now_mono - last_mono) < self.config.shock_cooldown_seconds:
            logger.debug(
                "Skipping shock dossier refresh for %s (cooldown active).", sym
            )
            return

        self._last_shock_refresh[sym] = now_mono
        await self._wake_queue.put((sym, shock_payload))

    async def start_loop(self, run_immediately: bool = True) -> None:
        """Run periodic dossier generation plus immediate shock-driven updates."""
        self._stop_event.clear()

        if run_immediately:
            for sym in self.symbols:
                await self._wake_queue.put((sym, None))

        scheduler_task = asyncio.create_task(
            self._periodic_scheduler(), name="dossier_periodic_scheduler"
        )
        try:
            while not self._stop_event.is_set():
                try:
                    sym, shock_ctx = await asyncio.wait_for(
                        self._wake_queue.get(), timeout=2.0
                    )
                except asyncio.TimeoutError:
                    continue

                try:
                    await self.refresh_symbol(sym, shock_context=shock_ctx)
                except Exception as exc:
                    logger.error("Dossier refresh failed for %s: %s", sym, exc)
                finally:
                    self._wake_queue.task_done()
        except asyncio.CancelledError:
            raise
        finally:
            scheduler_task.cancel()
            try:
                await scheduler_task
            except asyncio.CancelledError:
                pass

    async def _periodic_scheduler(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.config.refresh_interval_seconds,
                )
                break
            except asyncio.TimeoutError:
                for sym in self.symbols:
                    await self._wake_queue.put((sym, None))

    async def stop_loop(self) -> None:
        """Signal the dossier worker loop to exit cleanly."""
        self._stop_event.set()

    def unload(self) -> None:
        """Release BGE embedder and reranker from GPU memory on shutdown."""
        with self._embed_lock:
            self.embedder.to("cpu")
        with self._rerank_lock:
            self.reranker.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# Quick Local Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv

    logging.basicConfig(level=logging.INFO)
    load_dotenv()

    async def _smoke_test() -> None:
        cfg = DossierConfig(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:14b"),
        )

        with StorageManager(
            duckdb_path="data/store_smoke_test/dossier_test.duckdb",
            lancedb_dir="data/store_smoke_test/dossier_lancedb",
            embedding_dim=768,
        ) as store:
            engine = DossierEngine(storage=store, symbols=["NVDA"], config=cfg)

            # Seed two sample chunks into LanceDB using the live 768-dim BGE embedder.
            sample_texts = [
                "NVIDIA reported strong data center revenue growth driven by Blackwell architecture adoption and hyperscaler capital expenditure.",
                "Risk Factors: Additional export licensing requirements could restrict shipments of high-performance accelerators to specific regions.",
            ]
            vecs = engine.embed_documents(sample_texts)
            store.upsert_document_chunks(
                [
                    {
                        "chunk_id": "nvda_smoke_10q_mda",
                        "symbol": "NVDA",
                        "doc_type": "10-Q",
                        "section": "MD&A",
                        "published_at": "2026-11-20",
                        "source": "SEC_EDGAR",
                        "text": sample_texts[0],
                        "vector": vecs[0],
                    },
                    {
                        "chunk_id": "nvda_smoke_10q_risk",
                        "symbol": "NVDA",
                        "doc_type": "10-Q",
                        "section": "Risk Factors",
                        "published_at": "2026-11-20",
                        "source": "SEC_EDGAR",
                        "text": sample_texts[1],
                        "vector": vecs[1],
                    },
                ]
            )

            try:
                snap = await engine.refresh_symbol("NVDA")
                print("\n--- Generated Dossier ---")
                print(json.dumps(snap, indent=2, default=str))
            except Exception as exc:
                print(
                    f"Ollama call skipped/failed ({exc}). "
                    f"Ensure Ollama is running (`ollama serve`) and `ollama pull {cfg.ollama_model}` is complete."
                )
            finally:
                engine.unload()

    asyncio.run(_smoke_test())