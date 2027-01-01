import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.db import (
    count_trade_rows,
    get_engine,
    log_acquisition,
    setup_logger,
    upsert_trade_records,
)

logger = setup_logger("acquire_api")

PROCESSED_DIR = Path("data") / "processed"
TOP_HS_FILE = PROCESSED_DIR / "top50_hs_codes.csv"

API_URL = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
SOURCE_NAME = "UN_Comtrade_API"
REPORTER_NAME = "Indonesia"
REPORTER_CODE = "360"

PARTNER_CODES = {
    "China": "156",
    "Japan": "392",
    "India": "356",
    "USA": "842",
    "South Korea": "410",
}

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
FLOW_MAP = {"X": "Export", "M": "Import"}

MAX_RETRIES = 3
REQUEST_DELAY_SEC = 1.2


def load_hs_lookup() -> dict[str, str]:
    """Muat daftar 50 kode HS-4 dan label produk yang sama dengan ETL."""
    if not TOP_HS_FILE.exists():
        raise FileNotFoundError(
            f"{TOP_HS_FILE} belum ada. Jalankan `python -m src.etl_xls` terlebih dahulu."
        )
    df = pd.read_csv(TOP_HS_FILE, dtype={"hs_code": str})
    df["hs_code"] = df["hs_code"].str.strip().str.zfill(4)
    return dict(zip(df["hs_code"], df["product_label"]))


def fetch_comtrade_batch(
    partner_code: str, year: int, hs_codes: list[str]
) -> list[dict]:
    """
    Tarik data UN Comtrade Public API dengan mekanisme retry + exponential backoff.
    Mengambil Export (X) dan Import (M) sekaligus untuk 1 negara & 1 tahun.
    """
    params = {
        "reporterCode": REPORTER_CODE,
        "partnerCode": partner_code,
        "partner2Code": "0",   # World (hindari duplikasi re-export/partner2)
        "customsCode": "C00",  # All customs procedures
        "motCode": "0",        # All modes of transport
        "period": str(year),
        "flowCode": "X,M",
        "cmdCode": ",".join(hs_codes),
    }

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(API_URL, params=params, timeout=30)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:180]}")
            resp.raise_for_status()
            payload = resp.json()
            return payload.get("data", [])
        except Exception as e:
            last_error = e
            wait_sec = 2 ** attempt
            logger.warning(
                f"Percobaan {attempt}/{MAX_RETRIES} gagal (partner={partner_code}, year={year}): {e}. "
                f"Retry dalam {wait_sec}s..."
            )
            time.sleep(wait_sec)

    raise RuntimeError(f"Gagal setelah {MAX_RETRIES} percobaan: {last_error}")


def parse_comtrade_rows(
    raw_rows: list[dict], partner_name: str, hs_lookup: dict[str, str], retrieved_at: datetime
) -> list[dict]:
    """Konversi JSON UN Comtrade ke skema standar (satuan diubah ke Thousand USD agar seragam)."""
    records = []
    for row in raw_rows:
        hs_code = str(row.get("cmdCode", "")).strip().zfill(4)
        flow_code = str(row.get("flowCode", "")).strip().upper()
        if hs_code not in hs_lookup or flow_code not in FLOW_MAP:
            continue

        raw_val = row.get("primaryValue")
        val_kusd = round(float(raw_val) / 1000.0, 2) if raw_val is not None else 0.0

        records.append(
            {
                "reporter": REPORTER_NAME,
                "partner": partner_name,
                "hs_code": hs_code,
                "product_label": hs_lookup[hs_code],
                "year": int(row.get("period")),
                "trade_flow": FLOW_MAP[flow_code],
                "trade_value": val_kusd,
                "partner_world_trade": None,
                "reporter_world_trade": None,
                "unit": "Thousand USD",
                "source": SOURCE_NAME,
                "retrieved_at": retrieved_at,
            }
        )
    return records


def run_acquisition():
    run_id = f"api_uncomtrade_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    engine = get_engine()
    hs_lookup = load_hs_lookup()
    hs_codes = sorted(hs_lookup.keys())

    before_count = count_trade_rows(engine, SOURCE_NAME)
    logger.info(
        f"[{run_id}] Memulai akuisisi UN Comtrade API (2020-2025, {len(hs_codes)} HS-4) | "
        f"Baris awal di DB: {before_count}"
    )

    all_records = []
    stats = {"SUCCESS": 0, "SKIPPED": 0, "FAILED": 0}

    for partner_name, partner_code in PARTNER_CODES.items():
        for year in YEARS:
            try:
                raw_rows = fetch_comtrade_batch(partner_code, year, hs_codes)
                retrieved_at = datetime.now(timezone.utc)
                records = parse_comtrade_rows(raw_rows, partner_name, hs_lookup, retrieved_at)

                if not records:
                    msg = f"Tidak ada data tersedia untuk {partner_name} tahun {year} di UN Comtrade"
                    log_acquisition(
                        engine=engine,
                        run_id=run_id,
                        source=SOURCE_NAME,
                        partner=partner_name,
                        year=year,
                        trade_flow="Export+Import",
                        hs_scope=f"Top {len(hs_codes)} HS-4",
                        status="SKIPPED",
                        rows_fetched=0,
                        rows_upserted=0,
                        error_message=msg,
                    )
                    stats["SKIPPED"] += 1
                    logger.info(f"[{run_id}] SKIPPED | {partner_name:11s} | {year} | {msg}")
                else:
                    upserted = upsert_trade_records(engine, records)
                    all_records.extend(records)
                    log_acquisition(
                        engine=engine,
                        run_id=run_id,
                        source=SOURCE_NAME,
                        partner=partner_name,
                        year=year,
                        trade_flow="Export+Import",
                        hs_scope=f"Top {len(hs_codes)} HS-4",
                        status="SUCCESS",
                        rows_fetched=len(records),
                        rows_upserted=upserted,
                    )
                    stats["SUCCESS"] += 1
                    logger.info(
                        f"[{run_id}] SUCCESS | {partner_name:11s} | {year} | fetched={len(records)} | upserted={upserted}"
                    )

            except Exception as e:
                log_acquisition(
                    engine=engine,
                    run_id=run_id,
                    source=SOURCE_NAME,
                    partner=partner_name,
                    year=year,
                    trade_flow="Export+Import",
                    hs_scope=f"Top {len(hs_codes)} HS-4",
                    status="FAILED",
                    rows_fetched=0,
                    rows_upserted=0,
                    error_message=str(e),
                )
                stats["FAILED"] += 1
                logger.error(f"[{run_id}] FAILED  | {partner_name:11s} | {year} | error={e}")

            time.sleep(REQUEST_DELAY_SEC)

    if all_records:
        out_csv = PROCESSED_DIR / "trade_uncomtrade_api.csv"
        pd.DataFrame(all_records).to_csv(out_csv, index=False)
        logger.info(f"[{run_id}] CSV hasil API disimpan ke {out_csv}")

    after_count = count_trade_rows(engine, SOURCE_NAME)
    logger.info(
        f"[{run_id}] Akuisisi selesai | Ringkasan={stats} | "
        f"Total baris '{SOURCE_NAME}' di DB: {before_count} -> {after_count}"
    )


if __name__ == "__main__":
    run_acquisition()