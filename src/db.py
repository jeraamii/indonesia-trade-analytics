import os
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, MetaData, Table, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

load_dotenv()

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str = "trade_pipeline") -> logging.Logger:
    """Siapkan logger yang menulis ke terminal dan logs/acquisition.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_DIR / "acquisition.log", encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def get_database_url() -> str:
    """Baca DATABASE_URL dari .env (lokal) atau st.secrets (Streamlit Cloud)."""
    db_url = os.getenv("DATABASE_URL")

    if not db_url:
        try:
            import streamlit as st
            db_url = st.secrets.get("DATABASE_URL")
        except Exception:
            db_url = None

    if not db_url:
        raise ValueError("DATABASE_URL tidak ditemukan di .env maupun Streamlit Secrets.")

    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)

    return db_url


def get_engine() -> Engine:
    return create_engine(get_database_url(), pool_pre_ping=True)


def _clean_val(val: Any) -> Any:
    if pd.isna(val):
        return None
    return val


def upsert_trade_records(
    engine: Engine, records: List[Dict[str, Any]], batch_size: int = 250
) -> int:
    """
    Mekanisme UPSERT anti-duplikasi (idempotent) menggunakan constraint uq_trade_record.
    Jika record dengan kunci (reporter, partner, hs_code, year, trade_flow, source)
    sudah ada, nilai dan retrieved_at diperbarui tanpa membuat baris ganda.
    """
    if not records:
        return 0

    # Deduplikasi di memori agar satu batch tidak memicu error CardinalityViolation di PostgreSQL
    dedup_map = {}
    now_utc = datetime.now(timezone.utc)
    for r in records:
        key = (
            r["reporter"],
            r["partner"],
            r["hs_code"],
            int(r["year"]),
            r["trade_flow"],
            r["source"],
        )
        dedup_map[key] = {
            "reporter": r["reporter"],
            "partner": r["partner"],
            "hs_code": str(r["hs_code"]),
            "product_label": str(r["product_label"]),
            "year": int(r["year"]),
            "trade_flow": r["trade_flow"],
            "trade_value": float(r["trade_value"]) if pd.notna(r["trade_value"]) else 0.0,
            "partner_world_trade": _clean_val(r.get("partner_world_trade")),
            "reporter_world_trade": _clean_val(r.get("reporter_world_trade")),
            "unit": r.get("unit", "Thousand USD"),
            "source": r["source"],
            "retrieved_at": r.get("retrieved_at", now_utc),
        }

    clean_records = list(dedup_map.values())
    metadata = MetaData()
    trade_table = Table("trade_data", metadata, autoload_with=engine)

    total_upserted = 0
    with engine.begin() as conn:
        for i in range(0, len(clean_records), batch_size):
            chunk = clean_records[i : i + batch_size]
            stmt = pg_insert(trade_table).values(chunk)
            stmt = stmt.on_conflict_do_update(
                constraint="uq_trade_record",
                set_={
                    "product_label": stmt.excluded.product_label,
                    "trade_value": stmt.excluded.trade_value,
                    "partner_world_trade": stmt.excluded.partner_world_trade,
                    "reporter_world_trade": stmt.excluded.reporter_world_trade,
                    "unit": stmt.excluded.unit,
                    "retrieved_at": stmt.excluded.retrieved_at,
                },
            )
            conn.execute(stmt)
            total_upserted += len(chunk)

    return total_upserted


def log_acquisition(
    engine: Engine,
    run_id: str,
    source: str,
    partner: str,
    year: int | None,
    trade_flow: str,
    hs_scope: str,
    status: str,
    rows_fetched: int = 0,
    rows_upserted: int = 0,
    error_message: str | None = None,
) -> None:
    """Catat status keberhasilan/kegagalan proses ke tabel acquisition_logs."""
    query = text(
        """
        INSERT INTO acquisition_logs
            (run_id, source, partner, year, trade_flow, hs_scope, status, rows_fetched, rows_upserted, error_message)
        VALUES
            (:run_id, :source, :partner, :year, :trade_flow, :hs_scope, :status, :rows_fetched, :rows_upserted, :error_message)
        """
    )
    with engine.begin() as conn:
        conn.execute(
            query,
            {
                "run_id": run_id,
                "source": source,
                "partner": partner,
                "year": year,
                "trade_flow": trade_flow,
                "hs_scope": hs_scope,
                "status": status,
                "rows_fetched": rows_fetched,
                "rows_upserted": rows_upserted,
                "error_message": error_message,
            },
        )


def count_trade_rows(engine: Engine, source: str | None = None) -> int:
    with engine.connect() as conn:
        if source:
            return conn.execute(
                text("SELECT COUNT(*) FROM trade_data WHERE source = :src"),
                {"src": source},
            ).scalar()
        return conn.execute(text("SELECT COUNT(*) FROM trade_data")).scalar()