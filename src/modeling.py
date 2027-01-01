from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from src.db import get_engine, setup_logger

logger = setup_logger("modeling")

PROCESSED_DIR = Path("data") / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "log_avg_export",
    "cagr_clipped_pct",
    "pos_yoy_ratio_pct",
    "stability_index",
]


def load_scoring_table() -> pd.DataFrame:
    """Ambil hasil scoring dari Supabase (fallback ke CSV lokal jika diperlukan)."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            df = pd.read_sql(text("SELECT * FROM export_scores ORDER BY rank"), conn)
        if not df.empty:
            return df
    except Exception as e:
        logger.warning(f"Gagal baca export_scores dari DB ({e}), fallback ke CSV lokal.")

    csv_path = PROCESSED_DIR / "export_scores.csv"
    if not csv_path.exists():
        raise FileNotFoundError("export_scores.csv belum ada. Jalankan `python -m src.scoring` dulu.")
    return pd.read_csv(csv_path, dtype={"hs_code": str})


def evaluate_k_range(X_scaled: np.ndarray, k_values: list[int]) -> pd.DataFrame:
    """Evaluasi performa K-Means pada beberapa nilai k untuk memilih jumlah klaster terbaik."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X_scaled)
        rows.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(float(silhouette_score(X_scaled, labels)), 4),
                "davies_bouldin_index": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                "calinski_harabasz_score": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
            }
        )
    return pd.DataFrame(rows)


def _name_clusters(profile_df: pd.DataFrame, global_med: pd.Series) -> dict[int, tuple[str, str]]:
    """
    Beri nama segmen & rekomendasi aksi berbasis karakter ekonomi riil tiap klaster
    (laju CAGR, skala nilai ekspor, dan indeks stabilitas).
    """
    ordered = profile_df.sort_values("mean_composite_score", ascending=False).reset_index(drop=True)
    mapping: dict[int, tuple[str, str]] = {}
    used_names: set[str] = set()

    for idx, row in ordered.iterrows():
        cid = int(row["cluster_id"])
        cagr = row["mean_cagr_pct"]
        stab = row["mean_stability"]
        high_val = row["mean_log_export"] >= global_med["log_avg_export"]

        if cagr >= 20.0 and high_val:
            name = "Star Anchors (Skala Besar & Tumbuh Cepat)"
            action = "Prioritas utama diplomasi ekonomi: perluas akses pasar, fasilitasi tarif, & jaga kapasitas pasok."
        elif cagr >= 20.0:
            name = "High-Growth Rising Stars (Ekspansi Cepat)"
            action = "Promosi dagang tertarget (business matching, pameran dagang) untuk eskalasi volume ekspor."
        elif cagr >= 0.0 and (high_val or stab >= 0.65):
            name = "Core Backbone / Cash Cows (Skala Besar & Stabil)"
            action = "Pertahankan pangsa pasar eksisting, dorong hilirisasi nilai tambah & diversifikasi pembeli."
        elif cagr >= 0.0:
            name = "Niche Steady Performers (Ceruk Stabil)"
            action = "Evaluasi hambatan non-tarif dan peluang ekspansi ke segmen khusus."
        else:
            name = "Contraction & Volatility Watch (Melambat / Rentan)"
            action = "Lakukan audit daya saing, diversifikasi tujuan ekspor, dan mitigasi risiko ketergantungan."

        if name in used_names:
            name = f"{name} - Tier {idx + 1}"
        used_names.add(name)
        mapping[cid] = (name, action)

    return mapping


def run_modeling() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.info("Memulai pipeline Machine Learning Clustering (Soal 2B)...")
    df = load_scoring_table()
    X = df[FEATURE_COLS].copy()

    # Tahap 1: Preprocessing (Imputasi + Standarisasi)
    prep = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(X)

    # Tahap 2: Evaluasi k = 2..6
    eval_df = evaluate_k_range(X_scaled, k_values=[2, 3, 4, 5, 6])

    # Pilih k terbaik pada rentang actionable (k = 3..5) berdasarkan Silhouette tertinggi
    candidates = eval_df[eval_df["k"].between(3, 5)]
    best_row = candidates.sort_values(
        by=["silhouette_score", "davies_bouldin_index"], ascending=[False, True]
    ).iloc[0]
    best_k = int(best_row["k"])
    eval_df["is_selected"] = eval_df["k"] == best_k

    logger.info(
        f"Jumlah klaster terpilih: k={best_k} "
        f"(Silhouette={best_row['silhouette_score']:.4f}, DB={best_row['davies_bouldin_index']:.4f})"
    )

    # Tahap 3: Fit final Pipeline + PCA 2D untuk visualisasi dashboard
    final_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=best_k, random_state=42, n_init=20)),
        ]
    )
    raw_labels = final_pipeline.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_
    logger.info(
        f"PCA 2D menjelaskan {evr.sum() * 100:.2f}% varians "
        f"(PC1={evr[0] * 100:.2f}%, PC2={evr[1] * 100:.2f}%)"
    )

    df_out = df.copy()
    df_out["cluster_raw"] = raw_labels
    df_out["pca_1"] = np.round(coords[:, 0], 4)
    df_out["pca_2"] = np.round(coords[:, 1], 4)

    # Re-index cluster_id agar 0 = skor komposit rata-rata tertinggi
    order_map = (
        df_out.groupby("cluster_raw")["composite_score"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    remap = {old_id: new_id for new_id, old_id in enumerate(order_map)}
    df_out["cluster_id"] = df_out["cluster_raw"].map(remap)
    df_out = df_out.drop(columns=["cluster_raw"])

    # Tahap 4: Bangun profil statistik tiap klaster
    profile_df = (
        df_out.groupby("cluster_id", as_index=False)
        .agg(
            n_items=("hs_code", "count"),
            mean_composite_score=("composite_score", "mean"),
            mean_avg_export_kusd=("avg_export_kusd", "mean"),
            median_avg_export_kusd=("avg_export_kusd", "median"),
            mean_log_export=("log_avg_export", "mean"),
            mean_cagr_pct=("cagr_clipped_pct", "mean"),
            mean_pos_yoy_pct=("pos_yoy_ratio_pct", "mean"),
            mean_stability=("stability_index", "mean"),
            mean_completeness_pct=("completeness_pct", "mean"),
        )
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )

    global_med = df_out[FEATURE_COLS].median()
    name_map = _name_clusters(profile_df, global_med)

    profile_df["cluster_label"] = profile_df["cluster_id"].map(lambda c: name_map[c][0])
    profile_df["strategic_action"] = profile_df["cluster_id"].map(lambda c: name_map[c][1])

    # Tambahkan contoh 3 pasangan teratas per klaster
    top_examples = {}
    for cid, grp in df_out.groupby("cluster_id"):
        top3 = grp.sort_values("composite_score", ascending=False).head(3)
        top_examples[cid] = "; ".join(
            f"{r.partner}-{r.hs_code} ({r.product_label[:24]}..)" for r in top3.itertuples()
        )
    profile_df["top_examples"] = profile_df["cluster_id"].map(top_examples)

    # Pembulatan kolom numerik profil
    num_cols = [
        "mean_composite_score",
        "mean_avg_export_kusd",
        "median_avg_export_kusd",
        "mean_log_export",
        "mean_cagr_pct",
        "mean_pos_yoy_pct",
        "mean_stability",
        "mean_completeness_pct",
    ]
    profile_df[num_cols] = profile_df[num_cols].round(2)

    df_out["cluster_label"] = df_out["cluster_id"].map(lambda c: name_map[c][0])
    df_out["strategic_action"] = df_out["cluster_id"].map(lambda c: name_map[c][1])

    # Simpan ke CSV lokal & Supabase
    df_out.to_csv(PROCESSED_DIR / "export_clusters.csv", index=False)
    profile_df.to_csv(PROCESSED_DIR / "cluster_profiles.csv", index=False)
    eval_df.to_csv(PROCESSED_DIR / "clustering_eval.csv", index=False)

    engine = get_engine()
    df_out.to_sql("export_clusters", engine, if_exists="replace", index=False, method="multi")
    profile_df.to_sql("cluster_profiles", engine, if_exists="replace", index=False, method="multi")
    eval_df.to_sql("clustering_eval", engine, if_exists="replace", index=False, method="multi")
    logger.info("Tabel 'export_clusters', 'cluster_profiles', dan 'clustering_eval' tersimpan di Supabase.")

    print("\n=== EVALUASI PEMILIHAN JUMLAH KLASTER (K-MEANS, k=2..6) ===")
    print(eval_df.to_string(index=False))

    print(f"\n=== PROFIL KLASTER TERPILIH (k={best_k}) ===")
    cols_show = [
        "cluster_id",
        "cluster_label",
        "n_items",
        "mean_composite_score",
        "median_avg_export_kusd",
        "mean_cagr_pct",
        "mean_pos_yoy_pct",
        "mean_stability",
    ]
    print(profile_df[cols_show].to_string(index=False))

    print("\n=== CONTOH ANGGOTA TERATAS PER KLASTER ===")
    for r in profile_df.itertuples():
        print(f"  [Klaster {r.cluster_id}] {r.cluster_label} ({r.n_items} item)")
        print(f"      Top 3 : {r.top_examples}")
        print(f"      Aksi  : {r.strategic_action}")

    return df_out, profile_df, eval_df


if __name__ == "__main__":
    run_modeling()