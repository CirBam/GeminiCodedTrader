"""Unified DuckDB (analytical) + LanceDB (hybrid vector/FTS) storage layer."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

# Must be imported at module level before multithreaded DuckDB cursor usage.
import pandas as pd
import duckdb
import lancedb
import pyarrow as pa
from lancedb.rerankers import RRFReranker

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _escape_sql_literal(value: str) -> str:
    """Safely escape single quotes for LanceDB SQL prefilter strings."""
    return value.replace("'", "''")


class StorageManager:
    """Thread-safe local storage coordinator for real-time 5m market & RAG workloads.

    Architecture:
    - DuckDB: Single persistent root connection opened in-process. Each calling
      thread receives a cached thread-local cursor via `root_con.cursor()`.
      Reads run lock-free in parallel; writes serialize through `_duck_write_lock`.
    - LanceDB: Embedded directory store holding chunked SEC filings and news
      articles with explicit pre-computed embeddings + native BM25 FTS index.
    """

    DOC_TABLE_NAME = "company_documents"

    def __init__(
        self,
        duckdb_path: str | Path = "data/store/market_state.duckdb",
        lancedb_dir: str | Path = "data/store/lancedb",
        embedding_dim: int = 768,
        duckdb_memory_limit: str = "8GB",
        duckdb_threads: int = 8,
    ) -> None:
        self.duckdb_path = Path(duckdb_path)
        self.lancedb_dir = Path(lancedb_dir)
        self.embedding_dim = embedding_dim

        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        self.lancedb_dir.mkdir(parents=True, exist_ok=True)

        # --- DuckDB Initialization ---
        self._duck_write_lock = threading.RLock()
        self._cursor_registry_lock = threading.Lock()
        self._thread_local = threading.local()
        self._open_cursors: list[duckdb.DuckDBPyConnection] = []

        self._root_con = duckdb.connect(
            database=str(self.duckdb_path),
            config={
                "memory_limit": duckdb_memory_limit,
                "threads": duckdb_threads,
            },
        )
        self._init_duckdb_schema()

        # --- LanceDB Initialization ---
        self._lance_lock = threading.RLock()
        self._lance_db = lancedb.connect(str(self.lancedb_dir))
        self._doc_table = self._init_lancedb_table()
        self._fts_ready = False
        self._ensure_fts_index()

        logger.info(
            "StorageManager initialized (DuckDB=%s, LanceDB=%s, dim=%d)",
            self.duckdb_path,
            self.lancedb_dir,
            self.embedding_dim,
        )

    # ------------------------------------------------------------------
    # Lifecycle & Thread-Local Cursor Management
    # ------------------------------------------------------------------

    def _get_cursor(self) -> duckdb.DuckDBPyConnection:
        """Return a thread-local DuckDB cursor derived from the root connection."""
        cur = getattr(self._thread_local, "cursor", None)
        if cur is None:
            cur = self._root_con.cursor()
            self._thread_local.cursor = cur
            with self._cursor_registry_lock:
                self._open_cursors.append(cur)
        return cur

    def close(self) -> None:
        """Cleanly close all thread-local cursors and the root DuckDB connection."""
        with self._duck_write_lock:
            with self._cursor_registry_lock:
                for cur in self._open_cursors:
                    try:
                        cur.close()
                    except Exception:
                        pass
                self._open_cursors.clear()
            try:
                self._root_con.close()
            except Exception as exc:
                logger.warning("Error closing DuckDB root connection: %s", exc)

    def __enter__(self) -> "StorageManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema Setup
    # ------------------------------------------------------------------

    def _init_duckdb_schema(self) -> None:
        with self._duck_write_lock:
            cur = self._get_cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS bars_5m (
                    symbol       VARCHAR NOT NULL,
                    ts           TIMESTAMPTZ NOT NULL,
                    open         DOUBLE NOT NULL,
                    high         DOUBLE NOT NULL,
                    low          DOUBLE NOT NULL,
                    close        DOUBLE NOT NULL,
                    volume       DOUBLE NOT NULL,
                    vwap         DOUBLE,
                    trade_count  BIGINT,
                    PRIMARY KEY (symbol, ts)
                );

                CREATE TABLE IF NOT EXISTS sentiment_events (
                    event_id     VARCHAR PRIMARY KEY,
                    symbol       VARCHAR NOT NULL,
                    source       VARCHAR NOT NULL,
                    published_at TIMESTAMPTZ NOT NULL,
                    ingested_at  TIMESTAMPTZ NOT NULL,
                    headline     VARCHAR NOT NULL,
                    url          VARCHAR,
                    p_pos        DOUBLE NOT NULL,
                    p_neg        DOUBLE NOT NULL,
                    p_neu        DOUBLE NOT NULL,
                    polarity     DOUBLE NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sentiment_sym_pub
                    ON sentiment_events (symbol, published_at);

                CREATE TABLE IF NOT EXISTS social_metrics (
                    symbol       VARCHAR NOT NULL,
                    ts           TIMESTAMPTZ NOT NULL,
                    source       VARCHAR NOT NULL,
                    mentions     INTEGER NOT NULL,
                    rank         INTEGER,
                    upvotes      INTEGER,
                    PRIMARY KEY (symbol, ts, source)
                );

                CREATE TABLE IF NOT EXISTS dossier_snapshots (
                    symbol         VARCHAR NOT NULL,
                    generated_at   TIMESTAMPTZ NOT NULL,
                    macro_bias     DOUBLE NOT NULL,
                    summary_md     VARCHAR NOT NULL,
                    catalysts_json VARCHAR NOT NULL,
                    risks_json     VARCHAR NOT NULL,
                    model_name     VARCHAR NOT NULL,
                    PRIMARY KEY (symbol, generated_at)
                );

                CREATE TABLE IF NOT EXISTS predictions_5m (
                    symbol          VARCHAR NOT NULL,
                    bar_ts          TIMESTAMPTZ NOT NULL,
                    predicted_at    TIMESTAMPTZ NOT NULL,
                    p_up            DOUBLE NOT NULL,
                    p_flat          DOUBLE NOT NULL,
                    p_down          DOUBLE NOT NULL,
                    predicted_class VARCHAR NOT NULL,
                    confidence_tier VARCHAR NOT NULL,
                    top_driver      VARCHAR,
                    model_version   VARCHAR NOT NULL,
                    PRIMARY KEY (symbol, bar_ts)
                );
                """
            )

            # Phase 1 migration: add realized outcome columns safely on existing DuckDB files
            for ddl in (
                    "ALTER TABLE predictions_5m ADD COLUMN IF NOT EXISTS actual_ret_5m DOUBLE",
                    "ALTER TABLE predictions_5m ADD COLUMN IF NOT EXISTS actual_class VARCHAR",
                    "ALTER TABLE predictions_5m ADD COLUMN IF NOT EXISTS is_hit BOOLEAN",
                    "ALTER TABLE predictions_5m ADD COLUMN IF NOT EXISTS graded_at TIMESTAMPTZ",
            ):
                cur.execute(ddl)

    def _init_lancedb_table(self) -> lancedb.table.Table:
        schema = pa.schema(
            [
                pa.field("chunk_id", pa.string()),
                pa.field("symbol", pa.string()),
                pa.field("doc_type", pa.string()),  # e.g., "10-K", "10-Q", "8-K", "news"
                pa.field("section", pa.string()),   # e.g., "MD&A", "Risk Factors", "headline"
                pa.field("published_at", pa.string()),
                pa.field("source", pa.string()),
                pa.field("text", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self.embedding_dim)),
            ]
        )
        with self._lance_lock:
            try:
                return self._lance_db.open_table(self.DOC_TABLE_NAME)
            except Exception:
                return self._lance_db.create_table(
                    self.DOC_TABLE_NAME,
                    schema=schema,
                )

    def _ensure_fts_index(self, force_rebuild: bool = False) -> None:
        """Create or refresh Lance-native BM25 FTS index once rows exist."""
        with self._lance_lock:
            if self._doc_table.count_rows() == 0:
                self._fts_ready = False
                return
            if self._fts_ready and not force_rebuild:
                return
            self._doc_table.create_fts_index("text", replace=True)
            self._fts_ready = True

    # ------------------------------------------------------------------
    # DuckDB Write Operations (Batch Upserts)
    # ------------------------------------------------------------------

    def upsert_bars_5m(self, bars_df: pd.DataFrame) -> int:
        """Upsert 5-minute OHLCV + VWAP bars from a DataFrame."""
        if bars_df.empty:
            return 0

        expected_cols = [
            "symbol",
            "ts",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "vwap",
            "trade_count",
        ]
        df = bars_df.copy()
        for optional_col in ("vwap", "trade_count"):
            if optional_col not in df.columns:
                df[optional_col] = None
        df = df[expected_cols]
        df["ts"] = pd.to_datetime(df["ts"], utc=True)

        with self._duck_write_lock:
            cur = self._get_cursor()
            cur.register("incoming_bars", df)
            try:
                cur.execute(
                    """
                    INSERT INTO bars_5m (
                        symbol, ts, open, high, low, close, volume, vwap, trade_count
                    )
                    SELECT
                        symbol, ts, open, high, low, close, volume, vwap, trade_count
                    FROM incoming_bars
                    ON CONFLICT (symbol, ts) DO UPDATE SET
                        open        = EXCLUDED.open,
                        high        = EXCLUDED.high,
                        low         = EXCLUDED.low,
                        close       = EXCLUDED.close,
                        volume      = EXCLUDED.volume,
                        vwap        = EXCLUDED.vwap,
                        trade_count = EXCLUDED.trade_count
                    """
                )
            finally:
                cur.unregister("incoming_bars")
        return len(df)

    def upsert_sentiment_events(self, events: list[dict[str, Any]]) -> int:
        """Upsert scored news/social headlines from FinSense-ModernBERT."""
        if not events:
            return 0

        df = pd.DataFrame(events)
        if "ingested_at" not in df.columns:
            df["ingested_at"] = _utc_now()
        if "url" not in df.columns:
            df["url"] = None

        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        df["ingested_at"] = pd.to_datetime(df["ingested_at"], utc=True)

        cols = [
            "event_id",
            "symbol",
            "source",
            "published_at",
            "ingested_at",
            "headline",
            "url",
            "p_pos",
            "p_neg",
            "p_neu",
            "polarity",
        ]
        df = df[cols]

        with self._duck_write_lock:
            cur = self._get_cursor()
            cur.register("incoming_sentiment", df)
            try:
                cur.execute(
                    """
                    INSERT INTO sentiment_events (
                        event_id, symbol, source, published_at, ingested_at,
                        headline, url, p_pos, p_neg, p_neu, polarity
                    )
                    SELECT
                        event_id, symbol, source, published_at, ingested_at,
                        headline, url, p_pos, p_neg, p_neu, polarity
                    FROM incoming_sentiment
                    ON CONFLICT (event_id) DO UPDATE SET
                        p_pos    = EXCLUDED.p_pos,
                        p_neg    = EXCLUDED.p_neg,
                        p_neu    = EXCLUDED.p_neu,
                        polarity = EXCLUDED.polarity
                    """
                )
            finally:
                cur.unregister("incoming_sentiment")
        return len(df)

    def upsert_social_metrics(self, rows: list[dict[str, Any]]) -> int:
        """Upsert retail mention counts and rank snapshots (ApeWisdom / StockGeist)."""
        if not rows:
            return 0

        df = pd.DataFrame(rows)
        for col in ("rank", "upvotes"):
            if col not in df.columns:
                df[col] = None
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df[["symbol", "ts", "source", "mentions", "rank", "upvotes"]]

        with self._duck_write_lock:
            cur = self._get_cursor()
            cur.register("incoming_social", df)
            try:
                cur.execute(
                    """
                    INSERT INTO social_metrics (
                        symbol, ts, source, mentions, rank, upvotes
                    )
                    SELECT symbol, ts, source, mentions, rank, upvotes
                    FROM incoming_social
                    ON CONFLICT (symbol, ts, source) DO UPDATE SET
                        mentions = EXCLUDED.mentions,
                        rank     = EXCLUDED.rank,
                        upvotes  = EXCLUDED.upvotes
                    """
                )
            finally:
                cur.unregister("incoming_social")
        return len(df)

    def save_dossier_snapshot(
        self,
        symbol: str,
        macro_bias: float,
        summary_md: str,
        catalysts: list[str],
        risks: list[str],
        model_name: str,
        generated_at: Optional[datetime] = None,
    ) -> None:
        """Persist Loop 1 LLM company briefing and numerical macro bias (-1.0 to +1.0)."""
        ts = generated_at or _utc_now()
        with self._duck_write_lock:
            cur = self._get_cursor()
            cur.execute(
                """
                INSERT INTO dossier_snapshots (
                    symbol, generated_at, macro_bias, summary_md,
                    catalysts_json, risks_json, model_name
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (symbol, generated_at) DO UPDATE SET
                    macro_bias     = EXCLUDED.macro_bias,
                    summary_md     = EXCLUDED.summary_md,
                    catalysts_json = EXCLUDED.catalysts_json,
                    risks_json     = EXCLUDED.risks_json,
                    model_name     = EXCLUDED.model_name
                """,
                [
                    symbol.upper(),
                    ts,
                    float(macro_bias),
                    summary_md,
                    json.dumps(catalysts),
                    json.dumps(risks),
                    model_name,
                ],
            )

    def save_prediction_5m(
        self,
        symbol: str,
        bar_ts: datetime,
        p_up: float,
        p_flat: float,
        p_down: float,
        predicted_class: str,
        confidence_tier: str,
        model_version: str,
        top_driver: Optional[str] = None,
        predicted_at: Optional[datetime] = None,
    ) -> None:
        """Record a calibrated 5-minute directional prediction for live UI and audit."""
        ts_now = predicted_at or _utc_now()
        with self._duck_write_lock:
            cur = self._get_cursor()
            cur.execute(
                """
                INSERT INTO predictions_5m (
                    symbol, bar_ts, predicted_at, p_up, p_flat, p_down,
                    predicted_class, confidence_tier, top_driver, model_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (symbol, bar_ts) DO UPDATE SET
                    predicted_at    = EXCLUDED.predicted_at,
                    p_up            = EXCLUDED.p_up,
                    p_flat          = EXCLUDED.p_flat,
                    p_down          = EXCLUDED.p_down,
                    predicted_class = EXCLUDED.predicted_class,
                    confidence_tier = EXCLUDED.confidence_tier,
                    top_driver      = EXCLUDED.top_driver,
                    model_version   = EXCLUDED.model_version
                """,
                [
                    symbol.upper(),
                    bar_ts,
                    ts_now,
                    float(p_up),
                    float(p_flat),
                    float(p_down),
                    predicted_class,
                    confidence_tier,
                    top_driver,
                    model_version,
                ],
            )

    # ------------------------------------------------------------------
    # DuckDB Read Operations (Lock-Free via Thread-Local Cursors)
    # ------------------------------------------------------------------

    def get_recent_bars(self, symbol: str, limit: int = 300) -> pd.DataFrame:
        """Fetch the most recent N 5-minute bars ordered chronologically."""
        cur = self._get_cursor()
        df = cur.execute(
            """
            SELECT * FROM (
                SELECT symbol, ts, open, high, low, close, volume, vwap, trade_count
                FROM bars_5m
                WHERE symbol = ?
                ORDER BY ts DESC
                LIMIT ?
            ) sub
            ORDER BY ts ASC
            """,
            [symbol.upper(), int(limit)],
        ).df()
        return df

    def get_bars_range(
        self,
        symbol: str,
        start_ts: Optional[datetime] = None,
        end_ts: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch historical 5-minute bars for walk-forward training and backtesting."""
        cur = self._get_cursor()
        clauses = ["symbol = ?"]
        params: list[Any] = [symbol.upper()]
        if start_ts is not None:
            clauses.append("ts >= ?")
            params.append(start_ts)
        if end_ts is not None:
            clauses.append("ts <= ?")
            params.append(end_ts)

        query = f"""
            SELECT symbol, ts, open, high, low, close, volume, vwap, trade_count
            FROM bars_5m
            WHERE {' AND '.join(clauses)}
            ORDER BY ts ASC
        """
        return cur.execute(query, params).df()

    def get_sentiment_window(
        self,
        symbol: str,
        as_of: Optional[datetime] = None,
        lookback_minutes: int = 240,
    ) -> pd.DataFrame:
        """Fetch scored headlines up to `as_of` (strictly leak-free for backtesting)."""
        end_ts = as_of or _utc_now()
        start_ts = end_ts - timedelta(minutes=lookback_minutes)
        cur = self._get_cursor()
        return cur.execute(
            """
            SELECT event_id, symbol, source, published_at, headline,
                   p_pos, p_neg, p_neu, polarity
            FROM sentiment_events
            WHERE symbol = ?
              AND published_at > ?
              AND published_at <= ?
            ORDER BY published_at ASC
            """,
            [symbol.upper(), start_ts, end_ts],
        ).df()

    def get_latest_social_metrics(
        self,
        symbol: str,
        as_of: Optional[datetime] = None,
        lookback_hours: int = 24,
    ) -> pd.DataFrame:
        """Fetch recent retail mention/rank snapshots up to `as_of`."""
        end_ts = as_of or _utc_now()
        start_ts = end_ts - timedelta(hours=lookback_hours)
        cur = self._get_cursor()
        return cur.execute(
            """
            SELECT symbol, ts, source, mentions, rank, upvotes
            FROM social_metrics
            WHERE symbol = ?
              AND ts > ?
              AND ts <= ?
            ORDER BY ts ASC
            """,
            [symbol.upper(), start_ts, end_ts],
        ).df()

    def get_latest_dossier(
        self,
        symbol: str,
        as_of: Optional[datetime] = None,
    ) -> Optional[dict[str, Any]]:
        """Return the most recent Loop 1 dossier generated at or before `as_of`."""
        cutoff = as_of or _utc_now()
        cur = self._get_cursor()
        row = cur.execute(
            """
            SELECT symbol, generated_at, macro_bias, summary_md,
                   catalysts_json, risks_json, model_name
            FROM dossier_snapshots
            WHERE symbol = ? AND generated_at <= ?
            ORDER BY generated_at DESC
            LIMIT 1
            """,
            [symbol.upper(), cutoff],
        ).fetchone()

        if row is None:
            return None

        return {
            "symbol": row[0],
            "generated_at": row[1],
            "macro_bias": row[2],
            "summary_md": row[3],
            "catalysts": json.loads(row[4]),
            "risks": json.loads(row[5]),
            "model_name": row[6],
        }

    def get_recent_predictions(self, symbol: str, limit: int = 20) -> pd.DataFrame:
        """Fetch recent 5-minute predictions for the live dashboard."""
        cur = self._get_cursor()
        return cur.execute(
            """
            SELECT symbol, bar_ts, predicted_at, p_up, p_flat, p_down,
                   predicted_class, confidence_tier, top_driver, model_version
            FROM predictions_5m
            WHERE symbol = ?
            ORDER BY bar_ts DESC
            LIMIT ?
            """,
            [symbol.upper(), int(limit)],
        ).df()

    # ------------------------------------------------------------------
    # LanceDB Operations (Filings & Full-Article Hybrid RAG)
    # ------------------------------------------------------------------

    def upsert_document_chunks(
        self,
        chunks: list[dict[str, Any]],
        refresh_fts: bool = True,
    ) -> int:
        """Upsert embedded SEC filing or news chunks keyed by `chunk_id`.

        Each dict must contain:
            chunk_id, symbol, doc_type, section, published_at, source, text, vector
        """
        if not chunks:
            return 0

        normalized: list[dict[str, Any]] = []
        for item in chunks:
            vec = item["vector"]
            if len(vec) != self.embedding_dim:
                raise ValueError(
                    f"Expected embedding dim {self.embedding_dim}, got {len(vec)}"
                )
            normalized.append(
                {
                    "chunk_id": str(item["chunk_id"]),
                    "symbol": str(item["symbol"]).upper(),
                    "doc_type": str(item["doc_type"]),
                    "section": str(item.get("section", "")),
                    "published_at": str(item["published_at"]),
                    "source": str(item.get("source", "")),
                    "text": str(item["text"]),
                    "vector": [float(x) for x in vec],
                }
            )

        with self._lance_lock:
            (
                self._doc_table.merge_insert("chunk_id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(normalized)
            )
            if refresh_fts:
                self._ensure_fts_index(force_rebuild=True)

        return len(normalized)

    def hybrid_search_chunks(
        self,
        symbol: str,
        query_text: str,
        query_vector: Iterable[float],
        limit: int = 12,
        doc_types: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Run prefiltered Vector + BM25 hybrid search fused with RRF."""
        vec = [float(x) for x in query_vector]
        if len(vec) != self.embedding_dim:
            raise ValueError(
                f"Expected query vector dim {self.embedding_dim}, got {len(vec)}"
            )

        with self._lance_lock:
            if self._doc_table.count_rows() == 0:
                return []
            if not self._fts_ready:
                self._ensure_fts_index(force_rebuild=True)

            safe_symbol = _escape_sql_literal(symbol.upper())
            filters = [f"symbol = '{safe_symbol}'"]
            if doc_types:
                escaped = ", ".join(f"'{_escape_sql_literal(dt)}'" for dt in doc_types)
                filters.append(f"doc_type IN ({escaped})")
            where_clause = " AND ".join(filters)

            results = (
                self._doc_table.search(
                    query_type="hybrid",
                    vector_column_name="vector",
                    fts_columns="text",
                )
                .vector(vec)
                .text(query_text)
                .where(where_clause, prefilter=True)
                .rerank(RRFReranker())
                .limit(int(limit))
                .select(
                    [
                        "chunk_id",
                        "symbol",
                        "doc_type",
                        "section",
                        "published_at",
                        "source",
                        "text",
                    ]
                )
                .to_list()
            )
            return results


# ----------------------------------------------------------------------
# Quick Local Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_dir = Path("data/store_smoke_test")

    with StorageManager(
        duckdb_path=test_dir / "test.duckdb",
        lancedb_dir=test_dir / "test_lancedb",
        embedding_dim=4,
    ) as store:
        now = _utc_now()
        bars = pd.DataFrame(
            [
                {
                    "symbol": "NVDA",
                    "ts": now - timedelta(minutes=5),
                    "open": 135.10,
                    "high": 135.80,
                    "low": 134.95,
                    "close": 135.60,
                    "volume": 420_500,
                    "vwap": 135.42,
                    "trade_count": 3120,
                }
            ]
        )
        store.upsert_bars_5m(bars)
        store.save_dossier_snapshot(
            symbol="NVDA",
            macro_bias=0.45,
            summary_md="Strong data-center backlog; watching gross margin guidance.",
            catalysts=["Upcoming quarterly earnings"],
            risks=["Export restriction headlines"],
            model_name="qwen3:14b",
        )
        store.upsert_document_chunks(
            [
                {
                    "chunk_id": "nvda_10q_001",
                    "symbol": "NVDA",
                    "doc_type": "10-Q",
                    "section": "MD&A",
                    "published_at": now.isoformat(),
                    "source": "SEC_EDGAR",
                    "text": "Data center revenue increased due to Blackwell rack demand.",
                    "vector": [0.9, 0.1, 0.0, 0.0],
                }
            ]
        )

        print("Recent bars:\n", store.get_recent_bars("NVDA", limit=5))
        print("Latest dossier:", store.get_latest_dossier("NVDA"))
        print(
            "Hybrid RAG hits:",
            store.hybrid_search_chunks(
                symbol="NVDA",
                query_text="Blackwell data center demand",
                query_vector=[0.88, 0.12, 0.0, 0.0],
                limit=3,
            ),
        )