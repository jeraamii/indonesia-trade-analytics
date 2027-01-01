from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.db import get_engine, setup_logger

logger = setup_logger("scoring")

PROCESSED_DIR = Path("data") / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_WEIGHTS: Dict[str, float] = {
    "value": 0.35,
    "growth": 0.30,
    "consistency": 0.20,
    "completeness": 0.15,
}


def load_export_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ambil data ekspor UN Comtrade (2020-2025) dan konteks pasar dunia TradeMap (2024)."""
    engine = get_engine()

    q_api = text(
        """
        SELECT partner, hs_code, product_label, year, trade_value
        FROM trade_data
        WHERE source = 'UN_Comtrade_API'
          AND trade_flow = 'Export'
        ORDER BY partner, hs_code, year
        """
    )
    q_ctx = text(
        """
        SELECT partner, hs_code,
               trade_value AS trademap_export_2024_kusd,
               partner_world_trade AS partner_world_import_2024_kusd,
               reporter_world_trade AS idn_world_export_2024_kusd
        FROM trade_data
        WHERE source = 'TradeMap_Dataset'
          AND trade_flow = 'Export'
          AND year = 2024
        """
    )

    with engine.connect() as conn:
        df_api = pd.read_sql(q_api, conn)
        df_ctx = pd.read_sql(q_ctx, conn)

    return df_api, df_ctx


def _minmax_100(series: pd.Series) -> pd.Series:
    """Normalisasi min-max ke skala 0-100 dengan proteksi nilai konstan."""
    s_min = series.min()
    s_max = series.max()
    if pd.isna(s_min) or pd.isna(s_max) or np.isclose(s_max, s_min):
        return pd.Series(50.0, index=series.index)
    return (series - s_min) / (s_max - s_min) * 100.0


def compute_export_scores(
    df_export: pd.DataFrame,
    df_ctx: Optional[pd.DataFrame] = None,
    weights: Optional[Dict[str, float]] = None,
    years_window: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Hitung 4 indikator wajib & skor komposit potensi ekspor per (partner, hs_code).
    Modular: dapat dipanggil ulang oleh sensitivity.py dengan data/bobot termodifikasi.
    """
    active_weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    weight_sum = sum(v for v in active_weights.values() if v > 0)
    if weight_sum <= 0:
        raise ValueError("Total bobot indikator harus lebih besar dari 0.")
    norm_weights = {k: max(0.0, v) / weight_sum for k, v in active_weights.items()}

    if years_window is None:
        years_window = sorted(df_export["year"].dropna().astype(int).unique().tolist())

    n_window = len(years_window)
    n_transitions = max(1, n_window - 1)
    first_win_yr, last_win_yr = years_window[0], years_window[-1]

    rows = []
    for (partner, hs_code), grp in df_export.groupby(["partner", "hs_code"], sort=True):
        label = grp["product_label"].iloc[0]
        yr_map = grp.groupby("year")["trade_value"].sum().to_dict()

        # Deret nilai ekspor penuh sesuai window tahun (tahun kosong = 0)
        vals = np.array([float(yr_map.get(y, 0.0)) for y in years_window], dtype=float)
        positive_idx = [i for i, v in enumerate(vals) if v > 0]
        n_valid_years = len(positive_idx)

        if n_valid_years == 0:
            continue

        total_export = float(vals.sum())
        avg_export = total_export / n_window
        latest_export = float(vals[-1])

        # 1. Kelengkapan data (proporsi tahun dengan transaksi aktif > 0)
        completeness_ratio = n_valid_years / n_window

        # 2. Pertumbuhan (CAGR dari tahun aktif pertama hingga tahun terakhir window)
        start_idx = positive_idx[0]
        v_start = vals[start_idx]
        v_end = vals[-1]
        year_span = years_window[-1] - years_window[start_idx]

        if year_span <= 0:
            cagr_raw = 0.0
        elif v_end <= 0:
            cagr_raw = -0.50  # Penalti jika ekspor berhenti di tahun terakhir
        else:
            cagr_raw = (v_end / v_start) ** (1.0 / year_span) - 1.0

        cagr_clipped = float(np.clip(cagr_raw, -0.50, 1.00))

        # 3. Konsistensi pertumbuhan (proporsi YoY positif + stabilitas invers CV)
        pos_yoy = 0
        for i in range(1, n_window):
            if vals[i - 1] > 0 and vals[i] > vals[i - 1]:
                pos_yoy += 1
        pos_yoy_ratio = pos_yoy / n_transitions

        std_val = float(np.std(vals, ddof=0))
        cv = std_val / avg_export if avg_export > 0 else 10.0
        stability_index = 1.0 / (1.0 + cv)
        consistency_raw = 0.60 * pos_yoy_ratio + 0.40 * stability_index

        rows.append(
            {
                "partner": partner,
                "hs_code": str(hs_code).zfill(4),
                "product_label": label,
                "window_start": first_win_yr,
                "window_end": last_win_yr,
                "n_valid_years": n_valid_years,
                "completeness_pct": round(completeness_ratio * 100.0, 2),
                "total_export_kusd": round(total_export, 2),
                "avg_export_kusd": round(avg_export, 2),
                "latest_export_kusd": round(latest_export, 2),
                "log_avg_export": float(np.log1p(avg_export)),
                "cagr_raw_pct": round(cagr_raw * 100.0, 2),
                "cagr_clipped_pct": round(cagr_clipped * 100.0, 2),
                "pos_yoy_ratio_pct": round(pos_yoy_ratio * 100.0, 2),
                "cv_volatility": round(cv, 4),
                "stability_index": round(stability_index, 4),
                "consistency_raw": consistency_raw,
            }
        )

    res = pd.DataFrame(rows)
    if res.empty:
        return res

    # Normalisasi 4 indikator ke skala 0-100
    res["score_value"] = _minmax_100(res["log_avg_export"]).round(2)
    res["score_growth"] = _minmax_100(res["cagr_clipped_pct"]).round(2)
    res["score_consistency"] = _minmax_100(res["consistency_raw"]).round(2)
    res["score_completeness"] = res["completeness_pct"].round(2)

    # Hitung Skor Komposit Tertimbang
    res["composite_score"] = (
        norm_weights.get("value", 0.0) * res["score_value"]
        + norm_weights.get("growth", 0.0) * res["score_growth"]
        + norm_weights.get("consistency", 0.0) * res["score_consistency"]
        + norm_weights.get("completeness", 0.0) * res["score_completeness"]
    ).round(2)

    # Gabungkan konteks permintaan global mitra dari TradeMap (2024) jika tersedia
    if df_ctx is not None and not df_ctx.empty:
        ctx = df_ctx.copy()
        ctx["hs_code"] = ctx["hs_code"].astype(str).str.zfill(4)
        res = res.merge(ctx, on=["partner", "hs_code"], how="left")
        res["idn_market_share_pct"] = np.where(
            res["partner_world_import_2024_kusd"].notna()
            & (res["partner_world_import_2024_kusd"] > 0),
            (res["trademap_export_2024_kusd"] / res["partner_world_import_2024_kusd"] * 100.0).round(2),
            np.nan,
        )

    # Ranking & Tier Prioritas
    res = res.sort_values(
        by=["composite_score", "avg_export_kusd"], ascending=[False, False]
    ).reset_index(drop=True)
    res["rank"] = np.arange(1, len(res) + 1)

    def _assign_tier(r: int) -> str:
        if r <= 10:
            return "Tier 1 - Prioritas Utama"
        if r <= 30:
            return "Tier 2 - Potensial Tinggi"
        if r <= 100:
            return "Tier 3 - Pantauan"
        return "Tier 4 - Rendah"

    res["priority_tier"] = res["rank"].apply(_assign_tier)

    # Urutkan kolom agar rapi di DB dan CSV
    front_cols = [
        "rank",
        "priority_tier",
        "partner",
        "hs_code",
        "product_label",
        "composite_score",
        "score_value",
        "score_growth",
        "score_consistency",
        "score_completeness",
        "avg_export_kusd",
        "latest_export_kusd",
        "total_export_kusd",
        "cagr_raw_pct",
        "cagr_clipped_pct",
        "pos_yoy_ratio_pct",
        "cv_volatility",
        "n_valid_years",
        "completeness_pct",
    ]
    other_cols = [c for c in res.columns if c not in front_cols]
    return res[front_cols + other_cols]


def save_scores(df_scores: pd.DataFrame) -> None:
    """Simpan hasil scoring ke CSV (data/processed/) dan tabel export_scores di Supabase."""
    out_csv = PROCESSED_DIR / "export_scores.csv"
    df_scores.to_csv(out_csv, index=False)
    logger.info(f"Hasil scoring disimpan ke {out_csv} ({len(df_scores)} baris)")

    engine = get_engine()
    df_scores.to_sql("export_scores", engine, if_exists="replace", index=False, method="multi")
    logger.info("Tabel 'export_scores' berhasil diperbarui di Supabase PostgreSQL.")


def run_scoring() -> pd.DataFrame:
    logger.info("Memulai perhitungan skor potensi ekspor (Soal 2A)...")
    df_api, df_ctx = load_export_data()
    logger.info(f"Data dimuat: {len(df_api)} baris ekspor UN Comtrade, {len(df_ctx)} baris konteks TradeMap.")

    df_scores = compute_export_scores(df_api, df_ctx=df_ctx, weights=DEFAULT_WEIGHTS)
    save_scores(df_scores)

    print("\n=== TOP 15 KOMBINASI PRODUK & NEGARA PRIORITAS EKSPOR (2020-2025) ===")
    disp = df_scores.head(15).copy()
    disp["product_short"] = disp["product_label"].str.slice(0, 38)
    cols = [
        "rank",
        "partner",
        "hs_code",
        "product_short",
        "composite_score",
        "latest_export_kusd",
        "cagr_raw_pct",
        "pos_yoy_ratio_pct",
        "completeness_pct",
    ]
    print(disp[cols].to_string(index=False))

    print("\n=== TOP 1 PRODUK PRIORITAS PER NEGARA MITRA ===")
    top_per_partner = df_scores.groupby("partner", as_index=False).first()
    top_per_partner["product_short"] = top_per_partner["product_label"].str.slice(0, 38)
    print(
        top_per_partner[
            ["partner", "rank", "hs_code", "product_short", "composite_score", "latest_export_kusd", "cagr_raw_pct"]
        ]
        .sort_values("rank")
        .to_string(index=False)
    )

    print("\n=== PENGARUH INDIKATOR TERHADAP SKOR KOMPOSIT (KORELASI SPEARMAN) ===")
    for col in ["score_value", "score_growth", "score_consistency", "score_completeness"]:
        corr = df_scores[col].corr(df_scores["composite_score"], method="spearman")
        print(f"  - {col:18s}: r = {corr:.4f}")

    return df_scores


if __name__ == "__main__":
    run_scoring()