from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.db import get_engine, setup_logger
from src.scoring import DEFAULT_WEIGHTS, compute_export_scores, load_export_data

logger = setup_logger("sensitivity")

PROCESSED_DIR = Path("data") / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _compare_rankings(
    base_df: pd.DataFrame,
    scen_df: pd.DataFrame,
    scenario_code: str,
    scenario_name: str,
    description: str,
) -> tuple[dict, pd.DataFrame]:
    """Bandingkan peringkat skenario terhadap baseline (Spearman, Kendall, Top-N overlap, rank shift)."""
    b = base_df[["partner", "hs_code", "product_label", "rank", "composite_score"]].rename(
        columns={"rank": "base_rank", "composite_score": "base_score"}
    )
    s = scen_df[["partner", "hs_code", "rank", "composite_score"]].rename(
        columns={"rank": "scen_rank", "composite_score": "scen_score"}
    )
    merged = b.merge(s, on=["partner", "hs_code"], how="inner")
    merged["rank_diff"] = merged["base_rank"] - merged["scen_rank"]  # Positif = peringkat naik
    merged["abs_rank_shift"] = merged["rank_diff"].abs()

    rho, p_spearman = spearmanr(merged["base_rank"], merged["scen_rank"])
    tau, _ = kendalltau(merged["base_rank"], merged["scen_rank"])

    base_top5 = set(zip(base_df.head(5)["partner"], base_df.head(5)["hs_code"]))
    scen_top5 = set(zip(scen_df.head(5)["partner"], scen_df.head(5)["hs_code"]))
    top5_overlap = len(base_top5 & scen_top5)

    base_top10 = set(zip(base_df.head(10)["partner"], base_df.head(10)["hs_code"]))
    scen_top10 = set(zip(scen_df.head(10)["partner"], scen_df.head(10)["hs_code"]))
    top10_overlap = len(base_top10 & scen_top10)

    if rho >= 0.90 and top10_overlap >= 8:
        verdict = "Sangat Stabil"
    elif rho >= 0.75 and top10_overlap >= 6:
        verdict = "Stabil Moderat"
    else:
        verdict = "Sensitif / Berubah Signifikan"

    summary = {
        "scenario_code": scenario_code,
        "scenario_name": scenario_name,
        "description": description,
        "n_compared": len(merged),
        "spearman_rho": round(float(rho), 4),
        "spearman_pvalue": float(f"{p_spearman:.2e}"),
        "kendall_tau": round(float(tau), 4),
        "top5_overlap": f"{top5_overlap}/5",
        "top5_overlap_pct": round(top5_overlap / 5.0 * 100.0, 1),
        "top10_overlap": f"{top10_overlap}/10",
        "top10_overlap_pct": round(top10_overlap / 10.0 * 100.0, 1),
        "mean_abs_rank_shift": round(float(merged["abs_rank_shift"].mean()), 2),
        "max_rank_shift": int(merged["abs_rank_shift"].max()),
        "stability_verdict": verdict,
    }

    merged["scenario_code"] = scenario_code
    merged["scenario_name"] = scenario_name
    return summary, merged


def run_sensitivity() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Memulai Uji Konsistensi & Stress Test Model (Soal 2C)...")
    df_api, df_ctx = load_export_data()

    # 0. Baseline (2020-2025, bobot default 4 indikator)
    base_scores = compute_export_scores(df_api, df_ctx=df_ctx, weights=DEFAULT_WEIGHTS)

    scenarios: list[tuple[str, str, str, pd.DataFrame]] = []

    # Skenario 1: Hapus Tahun Terakhir (Drop 2025 -> Window 2020-2024)
    df_no_2025 = df_api[df_api["year"] < 2025].copy()
    s1_scores = compute_export_scores(
        df_no_2025,
        df_ctx=df_ctx,
        weights=DEFAULT_WEIGHTS,
        years_window=[2020, 2021, 2022, 2023, 2024],
    )
    scenarios.append(
        (
            "S1_DROP_2025",
            "Hapus Tahun Terakhir (2025)",
            "Menghapus seluruh data 2025 (window menjadi 2020-2024) untuk menguji ketergantungan pada tahun terbaru.",
            s1_scores,
        )
    )

    # Skenario 2: Shock Outlier +100% pada 1 nilai ekspor 2025 (Target deterministik: Rank #11 baseline)
    target_row = base_scores.iloc[10]
    t_partner, t_hs, t_label = target_row["partner"], target_row["hs_code"], target_row["product_label"]
    df_shock = df_api.copy()
    mask_shock = (
        (df_shock["partner"] == t_partner)
        & (df_shock["hs_code"].astype(str).str.zfill(4) == t_hs)
        & (df_shock["year"] == 2025)
    )
    df_shock.loc[mask_shock, "trade_value"] = df_shock.loc[mask_shock, "trade_value"] * 2.0
    s2_scores = compute_export_scores(df_shock, df_ctx=df_ctx, weights=DEFAULT_WEIGHTS)
    scenarios.append(
        (
            "S2_SHOCK_PLUS100",
            f"Shock +100% ({t_partner}-{t_hs})",
            f"Menaikkan nilai ekspor 2025 sebesar +100% pada 1 titik data (Rank #11: {t_partner} HS {t_hs} - {t_label[:30]}).",
            s2_scores,
        )
    )

    # Skenario 3 (a-d): Hapus 1 Indikator (Leave-One-Indicator-Out)
    ind_labels = {
        "growth": ("S3A_DROP_GROWTH", "Hapus Indikator Pertumbuhan (CAGR)"),
        "value": ("S3B_DROP_VALUE", "Hapus Indikator Skala Nilai Ekspor"),
        "consistency": ("S3C_DROP_CONSISTENCY", "Hapus Indikator Konsistensi YoY"),
        "completeness": ("S3D_DROP_COMPLETENESS", "Hapus Indikator Kelengkapan Data"),
    }
    for ind_key, (code, label) in ind_labels.items():
        mod_w = dict(DEFAULT_WEIGHTS)
        mod_w[ind_key] = 0.0
        s_ind = compute_export_scores(df_api, df_ctx=df_ctx, weights=mod_w)
        scenarios.append(
            (
                code,
                label,
                f"Bobot indikator '{ind_key}' diset 0; bobot 3 indikator tersisa dinormalisasi ulang proporsional.",
                s_ind,
            )
        )

    summary_rows = []
    shift_frames = []
    for code, name, desc, s_df in scenarios:
        summ, merged = _compare_rankings(base_scores, s_df, code, name, desc)
        summary_rows.append(summ)
        # Simpan detail pergeseran untuk Top 20 baseline (ringkas & informatif untuk dashboard)
        shift_frames.append(merged[merged["base_rank"] <= 20].copy())

    summary_df = pd.DataFrame(summary_rows)
    shifts_df = pd.concat(shift_frames, ignore_index=True)

    # Simpan ke CSV lokal & Supabase
    summary_df.to_csv(PROCESSED_DIR / "sensitivity_summary.csv", index=False)
    shifts_df.to_csv(PROCESSED_DIR / "sensitivity_rank_shifts.csv", index=False)

    engine = get_engine()
    summary_df.to_sql("sensitivity_summary", engine, if_exists="replace", index=False, method="multi")
    shifts_df.to_sql("sensitivity_rank_shifts", engine, if_exists="replace", index=False, method="multi")
    logger.info("Tabel 'sensitivity_summary' dan 'sensitivity_rank_shifts' tersimpan di Supabase.")

    print("\n=== RINGKASAN UJI KONSISTENSI & STRESS TEST (SOAL 2C) ===")
    cols_show = [
        "scenario_code",
        "spearman_rho",
        "kendall_tau",
        "top5_overlap",
        "top10_overlap",
        "mean_abs_rank_shift",
        "max_rank_shift",
        "stability_verdict",
    ]
    print(summary_df[cols_show].to_string(index=False))

    # Tampilkan dampak spesifik Shock +100% pada item target
    shock_item = shifts_df[
        (shifts_df["scenario_code"] == "S2_SHOCK_PLUS100")
        & (shifts_df["partner"] == t_partner)
        & (shifts_df["hs_code"] == t_hs)
    ]
    if not shock_item.empty:
        r = shock_item.iloc[0]
        print(
            f"\n=== EFEK LANGSUNG SHOCK +100% PADA TARGET ({t_partner} - HS {t_hs}) ===\n"
            f"  Rank Baseline : #{int(r['base_rank'])} (Skor {r['base_score']:.2f})\n"
            f"  Rank Setelah  : #{int(r['scen_rank'])} (Skor {r['scen_score']:.2f}) "
            f"[Pergeseran: {int(r['rank_diff']):+d} posisi]"
        )

    print("\n=== PERBANDINGAN TOP 5 BASELINE VS 3 SKENARIO UTAMA ===")
    pivot_top = shifts_df[
        (shifts_df["base_rank"] <= 5)
        & (shifts_df["scenario_code"].isin(["S1_DROP_2025", "S2_SHOCK_PLUS100", "S3A_DROP_GROWTH"]))
    ].pivot_table(
        index=["base_rank", "partner", "hs_code"],
        columns="scenario_code",
        values="scen_rank",
        aggfunc="first",
    )
    print(pivot_top.to_string())

    return summary_df, shifts_df


if __name__ == "__main__":
    run_sensitivity()