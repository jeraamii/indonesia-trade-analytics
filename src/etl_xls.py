import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.db import (
    count_trade_rows,
    get_engine,
    log_acquisition,
    setup_logger,
    upsert_trade_records,
)

logger = setup_logger("etl_xls")

RAW_EXPORT_DIR = Path("data") / "raw" / "export"
RAW_IMPORT_DIR = Path("data") / "raw" / "import"
PROCESSED_DIR = Path("data") / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_NAME = "TradeMap_Dataset"
REPORTER = "Indonesia"
TOP_N_HS = 50
YEARS = [2021, 2022, 2023, 2024]

PARTNER_FILES = {
    "China": ("China_export_clean.xls", "China_import_clean.xls"),
    "Japan": ("Japan_export_clean.xls", "Japan_import_clean.xls"),
    "India": ("India_export_clean.xls", "India_import_clean.xls"),
    "USA": ("United_States_of_America_export_clean.xls", "United_States_of_America_import_clean.xls"),
    "South Korea": ("Korea__Republic_of_export_clean.xls", "Korea__Republic_of_import_clean.xls"),
}

STANDARD_COLS = [
    "hs_code",
    "product_label",
    "bilat_2021", "bilat_2022", "bilat_2023", "bilat_2024",
    "partner_world_2021", "partner_world_2022", "partner_world_2023", "partner_world_2024",
    "reporter_world_2021", "reporter_world_2022", "reporter_world_2023", "reporter_world_2024",
]


def read_trademap_xls(filepath: Path) -> pd.DataFrame:
    """Baca file TradeMap .xls dan standarisasi 14 kolom (3 blok tahun)."""
    xls = pd.ExcelFile(filepath)
    df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])

    if df.shape[1] < 14:
        raise ValueError(f"Jumlah kolom tidak sesuai ({df.shape[1]}) pada {filepath.name}")

    df = df.iloc[:, :14].copy()
    df.columns = STANDARD_COLS
    df["hs_code"] = (
        df["hs_code"]
        .astype(str)
        .str.replace("'", "", regex=False)
        .str.strip()
        .str.zfill(4)
    )
    df["product_label"] = df["product_label"].astype(str).str.strip()

    for col in STANDARD_COLS[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def select_top_n_hs_codes(top_n: int = TOP_N_HS) -> pd.DataFrame:
    """Pilih Top-N kode HS 4-digit berdasarkan total ekspor 2021-2024 ke 5 negara partner."""
    frames = []
    for partner, (exp_file, _) in PARTNER_FILES.items():
        path = RAW_EXPORT_DIR / exp_file
        df = read_trademap_xls(path)
        df["total_4yr"] = df[[f"bilat_{y}" for y in YEARS]].fillna(0).sum(axis=1)
        frames.append(df[["hs_code", "product_label", "total_4yr"]])

    combined = pd.concat(frames, ignore_index=True)
    ranked = (
        combined.groupby(["hs_code", "product_label"], as_index=False)["total_4yr"]
        .sum()
        .sort_values("total_4yr", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    ranked.rename(columns={"total_4yr": "total_export_4yr_kusd"}, inplace=True)
    return ranked


def transform_to_long(
    df: pd.DataFrame, partner: str, trade_flow: str, target_hs: set[str], retrieved_at: datetime
) -> list[dict]:
    """Ubah format wide (kolom per tahun) menjadi long-format sesuai skema DB."""
    sub = df[df["hs_code"].isin(target_hs)].copy()
    records = []

    for row in sub.itertuples(index=False):
        for y in YEARS:
            bilat_val = getattr(row, f"bilat_{y}")
            p_world = getattr(row, f"partner_world_{y}")
            r_world = getattr(row, f"reporter_world_{y}")
            records.append(
                {
                    "reporter": REPORTER,
                    "partner": partner,
                    "hs_code": row.hs_code,
                    "product_label": row.product_label,
                    "year": y,
                    "trade_flow": trade_flow,
                    "trade_value": 0.0 if pd.isna(bilat_val) else float(bilat_val),
                    "partner_world_trade": None if pd.isna(p_world) else float(p_world),
                    "reporter_world_trade": None if pd.isna(r_world) else float(r_world),
                    "unit": "Thousand USD",
                    "source": SOURCE_NAME,
                    "retrieved_at": retrieved_at,
                }
            )
    return records


def run_etl():
    run_id = f"etl_xls_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    engine = get_engine()
    before_count = count_trade_rows(engine, SOURCE_NAME)
    logger.info(f"[{run_id}] Memulai ETL TradeMap .xls | Baris awal di DB: {before_count}")

    top_hs_df = select_top_n_hs_codes(TOP_N_HS)
    top_hs_path = PROCESSED_DIR / "top50_hs_codes.csv"
    top_hs_df.to_csv(top_hs_path, index=False)
    target_hs = set(top_hs_df["hs_code"].tolist())
    logger.info(f"[{run_id}] Top {len(target_hs)} komoditas HS-4 disimpan ke {top_hs_path}")

    all_records = []
    retrieved_at = datetime.now(timezone.utc)

    for partner, (exp_file, imp_file) in PARTNER_FILES.items():
        file_pairs = [
            ("Export", RAW_EXPORT_DIR / exp_file),
            ("Import", RAW_IMPORT_DIR / imp_file),
        ]
        for flow, filepath in file_pairs:
            try:
                if not filepath.exists():
                    raise FileNotFoundError(f"File tidak ditemukan: {filepath}")

                df = read_trademap_xls(filepath)
                records = transform_to_long(df, partner, flow, target_hs, retrieved_at)
                upserted = upsert_trade_records(engine, records)
                all_records.extend(records)

                log_acquisition(
                    engine=engine,
                    run_id=run_id,
                    source=SOURCE_NAME,
                    partner=partner,
                    year=None,
                    trade_flow=flow,
                    hs_scope=f"Top {TOP_N_HS} HS-4 (2021-2024)",
                    status="SUCCESS",
                    rows_fetched=len(records),
                    rows_upserted=upserted,
                )
                logger.info(
                    f"[{run_id}] SUCCESS | {partner:11s} | {flow:6s} | fetched={len(records)} | upserted={upserted}"
                )
            except Exception as e:
                log_acquisition(
                    engine=engine,
                    run_id=run_id,
                    source=SOURCE_NAME,
                    partner=partner,
                    year=None,
                    trade_flow=flow,
                    hs_scope=f"Top {TOP_N_HS} HS-4 (2021-2024)",
                    status="FAILED",
                    rows_fetched=0,
                    rows_upserted=0,
                    error_message=str(e),
                )
                logger.error(f"[{run_id}] FAILED  | {partner:11s} | {flow:6s} | error={e}")

    # Simpan salinan CSV olahan untuk repo & backup analisis
    if all_records:
        out_csv = PROCESSED_DIR / "trade_top50_clean.csv"
        pd.DataFrame(all_records).to_csv(out_csv, index=False)
        logger.info(f"[{run_id}] CSV hasil ETL disimpan ke {out_csv}")

    after_count = count_trade_rows(engine, SOURCE_NAME)
    logger.info(
        f"[{run_id}] ETL selesai | Total baris '{SOURCE_NAME}' di DB: {before_count} -> {after_count}"
    )


if __name__ == "__main__":
    run_etl()