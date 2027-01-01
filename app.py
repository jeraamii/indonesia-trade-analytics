import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sqlalchemy import text

from src.ai_assistant import ask_trade_ai
from src.db import get_engine
from src.scoring import DEFAULT_WEIGHTS, compute_export_scores

st.set_page_config(
    page_title="Indonesia Trade Analytics | 5 Strategic Partners",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROCESSED_DIR = Path("data") / "processed"
LOG_FILE = Path("logs") / "acquisition.log"

PARTNER_COLORS = {
    "China": "#E63946",
    "Japan": "#1D3557",
    "USA": "#457B9D",
    "India": "#F4A261",
    "South Korea": "#2A9D8F",
}

CLUSTER_COLORS = {
    0: "#2A9D8F",  # High-Growth Rising Stars
    1: "#264653",  # Core Backbone / Cash Cows
    2: "#E76F51",  # Contraction & Volatility Watch
}


def fmt_kusd(val_kusd: float) -> str:
    """Format nilai Thousand USD menjadi satuan ringkas (B / M / K USD)."""
    if pd.isna(val_kusd):
        return "-"
    abs_v = abs(val_kusd)
    sign = "-" if val_kusd < 0 else ""
    if abs_v >= 1e6:
        return f"{sign}${abs_v / 1e6:,.2f}B"
    if abs_v >= 1e3:
        return f"{sign}${abs_v / 1e3:,.1f}M"
    return f"{sign}${abs_v:,.0f}K"


@st.cache_data(ttl=600, show_spinner="Memuat data dari Supabase PostgreSQL...")
def load_all_data() -> tuple[dict[str, pd.DataFrame], str]:
    """Muat seluruh tabel analitik dari Supabase dengan fallback otomatis ke CSV lokal."""
    tables = {}
    source_mode = "Supabase PostgreSQL (Live)"
    eval_csv = PROCESSED_DIR / "ai_evaluation_report.csv"

    try:
        engine = get_engine()
        with engine.connect() as conn:
            tables["trade_data"] = pd.read_sql(
                text(
                    """
                    SELECT partner, hs_code, product_label, year, trade_flow,
                           trade_value, partner_world_trade, reporter_world_trade, source
                    FROM trade_data
                    """
                ),
                conn,
            )
            tables["export_scores"] = pd.read_sql(
                text("SELECT * FROM export_scores ORDER BY rank"), conn
            )
            tables["export_clusters"] = pd.read_sql(
                text("SELECT * FROM export_clusters ORDER BY rank"), conn
            )
            tables["cluster_profiles"] = pd.read_sql(
                text("SELECT * FROM cluster_profiles ORDER BY cluster_id"), conn
            )
            tables["clustering_eval"] = pd.read_sql(
                text("SELECT * FROM clustering_eval ORDER BY k"), conn
            )
            tables["sensitivity_summary"] = pd.read_sql(
                text("SELECT * FROM sensitivity_summary"), conn
            )
            tables["sensitivity_shifts"] = pd.read_sql(
                text("SELECT * FROM sensitivity_rank_shifts"), conn
            )
            tables["acquisition_logs"] = pd.read_sql(
                text("SELECT * FROM acquisition_logs ORDER BY log_id DESC LIMIT 200"), conn
            )

            try:
                tables["ai_eval"] = pd.read_sql(text("SELECT * FROM ai_evaluation_report"), conn)
            except Exception:
                conn.rollback()
                tables["ai_eval"] = pd.read_csv(eval_csv) if eval_csv.exists() else pd.DataFrame()

    except Exception as e:
        source_mode = f"CSV Lokal (Fallback: {type(e).__name__})"
        df_xls = pd.read_csv(PROCESSED_DIR / "trade_top50_clean.csv", dtype={"hs_code": str})
        df_api = pd.read_csv(PROCESSED_DIR / "trade_uncomtrade_api.csv", dtype={"hs_code": str})
        tables["trade_data"] = pd.concat([df_xls, df_api], ignore_index=True)
        tables["export_scores"] = pd.read_csv(
            PROCESSED_DIR / "export_scores.csv", dtype={"hs_code": str}
        )
        tables["export_clusters"] = pd.read_csv(
            PROCESSED_DIR / "export_clusters.csv", dtype={"hs_code": str}
        )
        tables["cluster_profiles"] = pd.read_csv(PROCESSED_DIR / "cluster_profiles.csv")
        tables["clustering_eval"] = pd.read_csv(PROCESSED_DIR / "clustering_eval.csv")
        tables["sensitivity_summary"] = pd.read_csv(PROCESSED_DIR / "sensitivity_summary.csv")
        tables["sensitivity_shifts"] = pd.read_csv(
            PROCESSED_DIR / "sensitivity_rank_shifts.csv", dtype={"hs_code": str}
        )
        tables["acquisition_logs"] = pd.DataFrame()
        tables["ai_eval"] = pd.read_csv(eval_csv) if eval_csv.exists() else pd.DataFrame()

    # Pastikan format hs_code konsisten 4 digit string
    for key in ["trade_data", "export_scores", "export_clusters", "sensitivity_shifts"]:
        if key in tables and not tables[key].empty and "hs_code" in tables[key].columns:
            tables[key]["hs_code"] = tables[key]["hs_code"].astype(str).str.strip().str.zfill(4)

    return tables, source_mode


# =============================================================================
# LOAD DATA & SIDEBAR FILTERS
# =============================================================================
data, source_mode = load_all_data()
df_trade = data["trade_data"]
df_api_all = df_trade[df_trade["source"] == "UN_Comtrade_API"].copy()
df_xls_all = df_trade[df_trade["source"] == "TradeMap_Dataset"].copy()

with st.sidebar:
    st.title("🇮🇩 Trade Analytics")
    st.caption("Indonesia vs 5 Negara Mitra Utama (Top 50 HS-4)")
    st.divider()

    all_partners = sorted(df_api_all["partner"].dropna().unique().tolist())
    selected_partners = st.multiselect(
        "Pilih Negara Mitra",
        options=all_partners,
        default=all_partners,
    )
    if not selected_partners:
        selected_partners = all_partners
        st.warning("Minimal 1 negara dipilih; menampilkan seluruh 5 negara.")

    min_yr = int(df_api_all["year"].min())
    max_yr = int(df_api_all["year"].max())
    year_range = st.slider(
        "Rentang Tahun (Overview)",
        min_value=min_yr,
        max_value=max_yr,
        value=(min_yr, max_yr),
    )

    st.divider()
    st.markdown("**Status Sumber Data**")
    if "Live" in source_mode:
        st.success(source_mode)
    else:
        st.warning(source_mode)

    st.caption(
        f"Total records DB: **{len(df_trade):,}** baris\n\n"
        f"UN Comtrade API: **2020–2025**\n\n"
        f"TradeMap Context: **2021–2024**"
    )

    if st.button("🔄 Refresh Data dari DB", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# Header utama
st.title("Indonesia International Trade Analytics Dashboard")
st.markdown(
    "Analisis end-to-end potensi ekspor Indonesia ke **China, Jepang, India, Amerika Serikat, dan Korea Selatan** "
    "berbasis **UN Comtrade Public API (2020–2025)** dan **TradeMap (2021–2024)**."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "📈 Overview & Trade Flow",
        "🎯 Export Potential & What-If",
        "🧩 ML Clustering (K-Means)",
        "🧪 Sensitivity & Stress Test",
        "🛠️ Pipeline Audit",
        "🤖 AI Trade Analyst",
    ]
)

# =============================================================================
# TAB 1: OVERVIEW & TRADE FLOW
# =============================================================================
with tab1:
    df_ov = df_api_all[
        (df_api_all["partner"].isin(selected_partners))
        & (df_api_all["year"].between(year_range[0], year_range[1]))
    ]

    tot_exp = df_ov.loc[df_ov["trade_flow"] == "Export", "trade_value"].sum()
    tot_imp = df_ov.loc[df_ov["trade_flow"] == "Import", "trade_value"].sum()
    trade_bal = tot_exp - tot_imp
    active_pairs = (
        df_ov[df_ov["trade_flow"] == "Export"][["partner", "hs_code"]].drop_duplicates().shape[0]
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"Total Ekspor ({year_range[0]}–{year_range[1]})",
        fmt_kusd(tot_exp),
        help="Akumulasi nilai ekspor Top 50 HS-4 dari UN Comtrade API",
    )
    c2.metric(
        f"Total Impor ({year_range[0]}–{year_range[1]})",
        fmt_kusd(tot_imp),
        help="Akumulasi nilai impor Top 50 HS-4 dari UN Comtrade API",
    )
    c3.metric(
        "Neraca Dagang (Top 50 HS)",
        fmt_kusd(trade_bal),
        delta="Surplus" if trade_bal >= 0 else "Defisit",
        delta_color="normal" if trade_bal >= 0 else "inverse",
    )
    c4.metric(
        "Pasangan Produk-Negara Aktif",
        f"{active_pairs}",
        help="Kombinasi unik (Negara x HS-4) yang mencatat transaksi ekspor",
    )

    st.divider()

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Tren Ekspor Tahunan per Negara Mitra (UN Comtrade)")
        trend_df = (
            df_ov[df_ov["trade_flow"] == "Export"]
            .groupby(["year", "partner"], as_index=False)["trade_value"]
            .sum()
        )
        trend_df["export_usd_b"] = trend_df["trade_value"] / 1e6

        fig_trend = px.line(
            trend_df,
            x="year",
            y="export_usd_b",
            color="partner",
            markers=True,
            color_discrete_map=PARTNER_COLORS,
            labels={
                "year": "Tahun",
                "export_usd_b": "Nilai Ekspor (Miliar USD)",
                "partner": "Negara Mitra",
            },
        )
        fig_trend.update_layout(
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        st.subheader(f"Ekspor vs Impor ({year_range[0]}–{year_range[1]})")
        bal_df = df_ov.groupby(["partner", "trade_flow"], as_index=False)["trade_value"].sum()
        bal_df["val_usd_b"] = bal_df["trade_value"] / 1e6

        fig_bal = px.bar(
            bal_df,
            x="partner",
            y="val_usd_b",
            color="trade_flow",
            barmode="group",
            color_discrete_map={"Export": "#2A9D8F", "Import": "#E76F51"},
            labels={
                "partner": "Negara Mitra",
                "val_usd_b": "Nilai (Miliar USD)",
                "trade_flow": "Arus Dagang",
            },
        )
        fig_bal.update_layout(
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bal, use_container_width=True)

    st.subheader("Validasi Silang Lintas Sumber: TradeMap vs UN Comtrade (Ekspor 2024)")
    reconcile_df = (
        df_trade[
            (df_trade["year"] == 2024)
            & (df_trade["trade_flow"] == "Export")
            & (df_trade["partner"].isin(selected_partners))
        ]
        .groupby(["partner", "source"], as_index=False)["trade_value"]
        .sum()
        .pivot(index="partner", columns="source", values="trade_value")
        .reset_index()
    )
    if {"TradeMap_Dataset", "UN_Comtrade_API"}.issubset(reconcile_df.columns):
        reconcile_df["Selisih (%)"] = (
            (reconcile_df["UN_Comtrade_API"] - reconcile_df["TradeMap_Dataset"]).abs()
            / reconcile_df["TradeMap_Dataset"]
            * 100.0
        ).round(2)
        reconcile_df["TradeMap 2024 (Miliar USD)"] = (reconcile_df["TradeMap_Dataset"] / 1e6).round(2)
        reconcile_df["UN Comtrade 2024 (Miliar USD)"] = (
            reconcile_df["UN_Comtrade_API"] / 1e6
        ).round(2)
        st.dataframe(
            reconcile_df[
                [
                    "partner",
                    "TradeMap 2024 (Miliar USD)",
                    "UN Comtrade 2024 (Miliar USD)",
                    "Selisih (%)",
                ]
            ].rename(columns={"partner": "Negara Mitra"}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Seluruh negara menunjukkan kesesuaian lintas sumber di bawah 1% — memvalidasi konsistensi satuan Thousand USD dan cakupan HS-4."
        )

# =============================================================================
# TAB 2: EXPORT POTENTIAL & WHAT-IF SIMULATOR
# =============================================================================
with tab2:
    st.subheader("Simulator Bobot Indikator Potensi Ekspor (What-If Analysis)")
    st.caption(
        "Ubah bobot 4 indikator secara langsung untuk menguji perubahan peringkat prioritas. "
        "Normalisasi tetap dihitung lintas seluruh 243 pasangan agar perbandingan konsisten secara global."
    )

    w_col1, w_col2, w_col3, w_col4, w_col5 = st.columns([1, 1, 1, 1, 1.2])
    w_val = w_col1.slider("Bobot Skala Nilai", 0, 100, int(DEFAULT_WEIGHTS["value"] * 100), 5)
    w_gro = w_col2.slider("Bobot Pertumbuhan (CAGR)", 0, 100, int(DEFAULT_WEIGHTS["growth"] * 100), 5)
    w_con = w_col3.slider("Bobot Konsistensi YoY", 0, 100, int(DEFAULT_WEIGHTS["consistency"] * 100), 5)
    w_cmp = w_col4.slider("Bobot Kelengkapan Data", 0, 100, int(DEFAULT_WEIGHTS["completeness"] * 100), 5)

    w_total = w_val + w_gro + w_con + w_cmp
    if w_total == 0:
        st.error("Minimal satu bobot harus lebih besar dari 0. Menggunakan bobot default.")
        active_w = dict(DEFAULT_WEIGHTS)
    else:
        active_w = {
            "value": w_val / w_total,
            "growth": w_gro / w_total,
            "consistency": w_con / w_total,
            "completeness": w_cmp / w_total,
        }

    is_default_w = all(
        np.isclose(active_w[k], DEFAULT_WEIGHTS[k], atol=1e-3) for k in DEFAULT_WEIGHTS
    )
    w_col5.markdown("**Bobot Efektif Ternormalisasi**")
    w_col5.caption(
        f"Nilai: **{active_w['value']*100:.0f}%** | CAGR: **{active_w['growth']*100:.0f}%**\n\n"
        f"Konsistensi: **{active_w['consistency']*100:.0f}%** | Kelengkapan: **{active_w['completeness']*100:.0f}%**"
    )

    df_base_scores = data["export_scores"].copy()
    if is_default_w:
        df_sim = df_base_scores.copy()
        df_sim["base_rank"] = df_sim["rank"]
        df_sim["rank_delta"] = 0
    else:
        df_api_exp = df_api_all[df_api_all["trade_flow"] == "Export"][
            ["partner", "hs_code", "product_label", "year", "trade_value"]
        ]
        df_ctx = df_xls_all[
            (df_xls_all["trade_flow"] == "Export") & (df_xls_all["year"] == 2024)
        ][["partner", "hs_code", "trade_value", "partner_world_trade", "reporter_world_trade"]].rename(
            columns={
                "trade_value": "trademap_export_2024_kusd",
                "partner_world_trade": "partner_world_import_2024_kusd",
                "reporter_world_trade": "idn_world_export_2024_kusd",
            }
        )
        df_sim = compute_export_scores(df_api_exp, df_ctx=df_ctx, weights=active_w)
        base_lookup = df_base_scores[["partner", "hs_code", "rank"]].rename(
            columns={"rank": "base_rank"}
        )
        df_sim = df_sim.merge(base_lookup, on=["partner", "hs_code"], how="left")
        df_sim["rank_delta"] = (df_sim["base_rank"] - df_sim["rank"]).fillna(0).astype(int)

    df_sim_f = df_sim[df_sim["partner"].isin(selected_partners)].copy()

    f1, f2 = st.columns([2, 1])
    tiers = sorted(df_sim_f["priority_tier"].unique().tolist())
    sel_tiers = f1.multiselect("Filter Tier Prioritas", options=tiers, default=tiers)
    top_n = f2.slider("Jumlah Top Produk di Grafik", 5, 25, 15)

    df_sim_f = df_sim_f[df_sim_f["priority_tier"].isin(sel_tiers)]

    # Grafik Top-N & Matriks Skala vs Pertumbuhan
    g1, g2 = st.columns(2)
    with g1:
        st.subheader(f"Top {top_n} Pasangan Produk-Negara Prioritas")
        top_df = df_sim_f.head(top_n).copy()
        top_df["item_label"] = (
            "#" + top_df["rank"].astype(str) + " "
            + top_df["partner"] + " | "
            + top_df["hs_code"] + " - "
            + top_df["product_label"].str.slice(0, 26)
        )
        fig_top = px.bar(
            top_df.sort_values("composite_score", ascending=True),
            x="composite_score",
            y="item_label",
            color="partner",
            orientation="h",
            text="composite_score",
            color_discrete_map=PARTNER_COLORS,
            hover_data={
                "latest_export_kusd": ":,.0f",
                "cagr_raw_pct": ":.1f",
                "pos_yoy_ratio_pct": ":.0f",
                "completeness_pct": ":.1f",
            },
            labels={"composite_score": "Skor Komposit (0-100)", "item_label": ""},
        )
        fig_top.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_top.update_layout(height=480, xaxis_range=[0, 105], showlegend=True)
        st.plotly_chart(fig_top, use_container_width=True)

    with g2:
        st.subheader("Matriks Skala Ekspor vs Pertumbuhan (CAGR)")
        fig_mat = px.scatter(
            df_sim_f,
            x="avg_export_kusd",
            y="cagr_clipped_pct",
            size="composite_score",
            color="partner",
            log_x=True,
            color_discrete_map=PARTNER_COLORS,
            hover_name="product_label",
            hover_data={
                "rank": True,
                "hs_code": True,
                "composite_score": ":.2f",
                "avg_export_kusd": ":,.0f",
                "cagr_raw_pct": ":.1f",
                "pos_yoy_ratio_pct": ":.0f",
            },
            labels={
                "avg_export_kusd": "Rata-rata Ekspor 2020–2025 (Thousand USD, Skala Log)",
                "cagr_clipped_pct": "CAGR Clipped (%)",
                "partner": "Negara Mitra",
            },
        )
        fig_mat.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.6)
        fig_mat.update_layout(height=480)
        st.plotly_chart(fig_mat, use_container_width=True)

    # Tabel interaktif + tombol download
    st.subheader("Tabel Lengkap Peringkat Potensi Ekspor")
    display_cols = [
        "rank",
        "rank_delta",
        "priority_tier",
        "partner",
        "hs_code",
        "product_label",
        "composite_score",
        "score_value",
        "score_growth",
        "score_consistency",
        "score_completeness",
        "latest_export_kusd",
        "cagr_raw_pct",
        "pos_yoy_ratio_pct",
        "completeness_pct",
    ]
    if "idn_market_share_pct" in df_sim_f.columns:
        display_cols.append("idn_market_share_pct")

    st.dataframe(
        df_sim_f[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", format="#%d"),
            "rank_delta": st.column_config.NumberColumn("Δ vs Baseline", format="%+d"),
            "composite_score": st.column_config.ProgressColumn(
                "Skor Komposit", min_value=0, max_value=100, format="%.2f"
            ),
            "latest_export_kusd": st.column_config.NumberColumn("Ekspor 2025 (kUSD)", format="$%,.0f"),
            "cagr_raw_pct": st.column_config.NumberColumn("CAGR Raw (%)", format="%.1f%%"),
            "pos_yoy_ratio_pct": st.column_config.NumberColumn("YoY Positif (%)", format="%.0f%%"),
            "completeness_pct": st.column_config.NumberColumn("Kelengkapan (%)", format="%.1f%%"),
            "idn_market_share_pct": st.column_config.NumberColumn(
                "Pangsa RI 2024 (%)", format="%.2f%%"
            ),
        },
    )

    st.download_button(
        label="⬇️ Unduh Tabel Skor Saat Ini (CSV)",
        data=df_sim_f.to_csv(index=False).encode("utf-8"),
        file_name="export_potential_scores_filtered.csv",
        mime="text/csv",
    )

    # Drill-down per produk-negara
    st.divider()
    st.subheader("Drill-Down Tren Komoditas & Profil 4 Indikator")
    if not df_sim_f.empty:
        df_sim_f["selector_lbl"] = (
            "#" + df_sim_f["rank"].astype(str) + " | "
            + df_sim_f["partner"] + " - HS " + df_sim_f["hs_code"] + " ("
            + df_sim_f["product_label"].str.slice(0, 45) + ")"
        )
        chosen_lbl = st.selectbox("Pilih Pasangan Produk-Negara untuk Inspeksi Detail", df_sim_f["selector_lbl"])
        chosen_row = df_sim_f[df_sim_f["selector_lbl"] == chosen_lbl].iloc[0]

        d1, d2 = st.columns([3, 2])
        with d1:
            hist_df = df_api_all[
                (df_api_all["partner"] == chosen_row["partner"])
                & (df_api_all["hs_code"] == chosen_row["hs_code"])
                & (df_api_all["trade_flow"] == "Export")
            ].sort_values("year")

            fig_hist = px.area(
                hist_df,
                x="year",
                y="trade_value",
                markers=True,
                title=f"Tren Ekspor {chosen_row['partner']} — HS {chosen_row['hs_code']}",
                labels={"year": "Tahun", "trade_value": "Nilai Ekspor (Thousand USD)"},
            )
            fig_hist.update_layout(height=340, xaxis=dict(dtick=1))
            st.plotly_chart(fig_hist, use_container_width=True)

        with d2:
            ind_df = pd.DataFrame(
                {
                    "Indikator": ["Skala Nilai", "Pertumbuhan (CAGR)", "Konsistensi YoY", "Kelengkapan Data"],
                    "Skor": [
                        chosen_row["score_value"],
                        chosen_row["score_growth"],
                        chosen_row["score_consistency"],
                        chosen_row["score_completeness"],
                    ],
                }
            )
            fig_ind = px.bar(
                ind_df,
                x="Skor",
                y="Indikator",
                orientation="h",
                text="Skor",
                title=f"Breakdown Skor (Komposit: {chosen_row['composite_score']:.2f})",
            )
            fig_ind.update_traces(texttemplate="%{text:.1f}", textposition="outside", marker_color="#2A9D8F")
            fig_ind.update_layout(height=340, xaxis_range=[0, 112], yaxis_title="")
            st.plotly_chart(fig_ind, use_container_width=True)

# =============================================================================
# TAB 3: ML CLUSTERING (K-MEANS)
# =============================================================================
with tab3:
    df_clust = data["export_clusters"].copy()
    df_prof = data["cluster_profiles"].copy()
    df_eval = data["clustering_eval"].copy()

    st.subheader("Segmentasi Profil Komoditas-Negara (K-Means, k = 3)")

    # Kartu profil 3 klaster
    card_cols = st.columns(len(df_prof))
    for col, row in zip(card_cols, df_prof.itertuples()):
        with col:
            with st.container(border=True):
                st.markdown(f"**Klaster {row.cluster_id}: {row.cluster_label}**")
                st.metric(
                    "Jumlah Item",
                    f"{int(row.n_items)} pasangan",
                    delta=f"Skor rata-rata {row.mean_composite_score:.1f}",
                    delta_color="off",
                )
                st.caption(
                    f"• Median Ekspor: **{fmt_kusd(row.median_avg_export_kusd)}/thn**\n\n"
                    f"• Rata-rata CAGR: **{row.mean_cagr_pct:+.1f}%**\n\n"
                    f"• YoY Positif: **{row.mean_pos_yoy_pct:.1f}%** | Stabilitas: **{row.mean_stability:.2f}**"
                )
                st.info(f"**Aksi:** {row.strategic_action}")

    st.divider()

    cl_left, cl_right = st.columns([3, 2])
    with cl_left:
        st.subheader("Peta Klaster Proyeksi PCA 2D (78,42% Varians)")
        df_clust_f = df_clust[df_clust["partner"].isin(selected_partners)].copy()
        df_clust_f["cluster_str"] = (
            "K" + df_clust_f["cluster_id"].astype(str) + ": " + df_clust_f["cluster_label"]
        )
        fig_pca = px.scatter(
            df_clust_f,
            x="pca_1",
            y="pca_2",
            color="cluster_str",
            symbol="partner",
            size="composite_score",
            hover_name="product_label",
            hover_data={
                "partner": True,
                "hs_code": True,
                "rank": True,
                "composite_score": ":.2f",
                "avg_export_kusd": ":,.0f",
                "cagr_raw_pct": ":.1f",
                "pca_1": False,
                "pca_2": False,
            },
            labels={
                "pca_1": "Principal Component 1 (49,59% varians)",
                "pca_2": "Principal Component 2 (28,84% varians)",
                "cluster_str": "Segmen Klaster",
            },
        )
        fig_pca.update_layout(
            height=460,
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with cl_right:
        st.subheader("Evaluasi Pemilihan k (Elbow & Silhouette)")
        fig_eval = make_subplots(specs=[[{"secondary_y": True}]])
        fig_eval.add_trace(
            go.Scatter(
                x=df_eval["k"],
                y=df_eval["inertia"],
                name="Inertia (Elbow)",
                mode="lines+markers",
                line=dict(color="#457B9D", width=2.5),
            ),
            secondary_y=False,
        )
        fig_eval.add_trace(
            go.Scatter(
                x=df_eval["k"],
                y=df_eval["silhouette_score"],
                name="Silhouette Score",
                mode="lines+markers",
                line=dict(color="#E63946", width=2.5, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_eval.add_vline(x=3, line_dash="dash", line_color="#2A9D8F", annotation_text="Terpilih (k=3)")
        fig_eval.update_layout(
            height=300,
            xaxis=dict(title="Jumlah Klaster (k)", dtick=1),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_eval.update_yaxes(title_text="Inertia", secondary_y=False)
        fig_eval.update_yaxes(title_text="Silhouette", secondary_y=True)
        st.plotly_chart(fig_eval, use_container_width=True)

        st.dataframe(
            df_eval[["k", "silhouette_score", "davies_bouldin_index", "calinski_harabasz_score", "is_selected"]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Eksplorasi Anggota per Klaster")
    sel_cid = st.selectbox(
        "Filter Klaster",
        options=["Semua Klaster"] + [f"Klaster {r.cluster_id} — {r.cluster_label}" for r in df_prof.itertuples()],
    )
    tbl_cl = df_clust[df_clust["partner"].isin(selected_partners)].copy()
    if sel_cid != "Semua Klaster":
        cid_num = int(sel_cid.split(" ")[1])
        tbl_cl = tbl_cl[tbl_cl["cluster_id"] == cid_num]

    st.dataframe(
        tbl_cl[
            [
                "rank",
                "cluster_id",
                "cluster_label",
                "partner",
                "hs_code",
                "product_label",
                "composite_score",
                "avg_export_kusd",
                "cagr_raw_pct",
                "pos_yoy_ratio_pct",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

# =============================================================================
# TAB 4: SENSITIVITY & STRESS TEST
# =============================================================================
with tab4:
    df_sens = data["sensitivity_summary"].copy()
    df_shifts = data["sensitivity_shifts"].copy()

    st.subheader("Uji Konsistensi & Ketahanan Model (Stress Test)")

    # Highlight 3 temuan kunci
    s_shock = df_sens[df_sens["scenario_code"] == "S2_SHOCK_PLUS100"].iloc[0]
    s_drop25 = df_sens[df_sens["scenario_code"] == "S1_DROP_2025"].iloc[0]
    s_most_sens = df_sens.sort_values("spearman_rho", ascending=True).iloc[0]

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Ketahanan Outlier (+100% Shock)",
        f"ρ = {s_shock['spearman_rho']:.4f}",
        delta=f"Top-5 Overlap {s_shock['top5_overlap']} (Sangat Stabil)",
    )
    k2.metric(
        "Stabilitas Hapus 2025 (Window 2020–2024)",
        f"ρ = {s_drop25['spearman_rho']:.4f}",
        delta="Top-3 Baseline Tetap di 3 Besar",
    )
    k3.metric(
        "Skenario Paling Sensitif",
        s_most_sens["scenario_code"],
        delta=f"ρ = {s_most_sens['spearman_rho']:.4f} | Top-10: {s_most_sens['top10_overlap']}",
        delta_color="inverse",
    )

    st.divider()

    sc_left, sc_right = st.columns([3, 2])
    with sc_left:
        st.subheader("Korelasi Peringkat Spearman (ρ) per Skenario")
        fig_rho = px.bar(
            df_sens.sort_values("spearman_rho", ascending=True),
            x="spearman_rho",
            y="scenario_name",
            color="stability_verdict",
            orientation="h",
            text="spearman_rho",
            color_discrete_map={
                "Sangat Stabil": "#2A9D8F",
                "Stabil Moderat": "#F4A261",
                "Sensitif / Berubah Signifikan": "#E63946",
            },
            labels={
                "spearman_rho": "Spearman Rank Correlation (ρ)",
                "scenario_name": "Skenario Uji",
                "stability_verdict": "Status Stabilitas",
            },
        )
        fig_rho.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_rho.update_layout(height=380, xaxis_range=[0.7, 1.06])
        st.plotly_chart(fig_rho, use_container_width=True)

    with sc_right:
        st.subheader("Top-10 Overlap (%)")
        fig_ov = px.bar(
            df_sens.sort_values("top10_overlap_pct", ascending=True),
            x="top10_overlap_pct",
            y="scenario_code",
            orientation="h",
            text="top10_overlap",
            labels={"top10_overlap_pct": "Overlap Top 10 (%)", "scenario_code": "Kode"},
        )
        fig_ov.update_traces(marker_color="#457B9D", textposition="outside")
        fig_ov.update_layout(height=380, xaxis_range=[0, 118])
        st.plotly_chart(fig_ov, use_container_width=True)

    st.subheader("Ringkasan Metrik Seluruh Skenario")
    st.dataframe(
        df_sens[
            [
                "scenario_code",
                "scenario_name",
                "spearman_rho",
                "kendall_tau",
                "top5_overlap",
                "top10_overlap",
                "mean_abs_rank_shift",
                "max_rank_shift",
                "stability_verdict",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Inspeksi Pergeseran Peringkat Top 20 Baseline")
    sel_scen_name = st.selectbox("Pilih Skenario untuk Melihat Pergeseran Top 20", df_sens["scenario_name"])
    sel_scen_code = df_sens.loc[df_sens["scenario_name"] == sel_scen_name, "scenario_code"].iloc[0]
    scen_desc = df_sens.loc[df_sens["scenario_code"] == sel_scen_code, "description"].iloc[0]
    st.caption(scen_desc)

    sub_shift = df_shifts[df_shifts["scenario_code"] == sel_scen_code].sort_values("base_rank").copy()
    sub_shift["label"] = (
        "#" + sub_shift["base_rank"].astype(int).astype(str)
        + " " + sub_shift["partner"]
        + "-" + sub_shift["hs_code"]
    )
    sub_shift["arah"] = np.where(
        sub_shift["rank_diff"] > 0,
        "Naik",
        np.where(sub_shift["rank_diff"] < 0, "Turun", "Tetap"),
    )

    fig_shift = px.bar(
        sub_shift.iloc[::-1],
        x="rank_diff",
        y="label",
        color="arah",
        orientation="h",
        text="rank_diff",
        color_discrete_map={"Naik": "#2A9D8F", "Turun": "#E63946", "Tetap": "#ADB5BD"},
        hover_data=["product_label", "base_rank", "scen_rank", "base_score", "scen_score"],
        labels={"rank_diff": "Pergeseran Posisi (+ Naik, - Turun)", "label": "Top 20 Baseline"},
    )
    fig_shift.update_traces(texttemplate="%{text:+d}", textposition="outside")
    fig_shift.add_vline(x=0, line_color="black", line_width=1)
    fig_shift.update_layout(height=540)
    st.plotly_chart(fig_shift, use_container_width=True)

# =============================================================================
# TAB 5: PIPELINE AUDIT & OBSERVABILITY
# =============================================================================
with tab5:
    st.subheader("Observability Pipeline & Audit Kelengkapan Data")

    # Heatmap kelengkapan UN Comtrade (Negara x Tahun)
    cov_pivot = (
        df_api_all.groupby(["partner", "year"], as_index=False)["hs_code"]
        .count()
        .pivot(index="partner", columns="year", values="hs_code")
        .fillna(0)
        .astype(int)
    )

    a1, a2 = st.columns([2, 3])
    with a1:
        st.markdown("**Kelengkapan Baris UN Comtrade API (Maks 100/sel: 50 Ekspor + 50 Impor)**")
        fig_hm = px.imshow(
            cov_pivot,
            text_auto=True,
            color_continuous_scale="Teal",
            aspect="auto",
            labels=dict(x="Tahun", y="Negara Mitra", color="Jumlah Baris"),
        )
        fig_hm.update_layout(height=320)
        st.plotly_chart(fig_hm, use_container_width=True)

    with a2:
        st.markdown("**Ringkasan Log Akuisisi (`acquisition_logs` Supabase)**")
        df_logs = data["acquisition_logs"]
        if not df_logs.empty:
            status_cnt = df_logs["status"].value_counts()
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric("SUCCESS", int(status_cnt.get("SUCCESS", 0)))
            lc2.metric("SKIPPED (Partial)", int(status_cnt.get("SKIPPED", 0)))
            lc3.metric("FAILED", int(status_cnt.get("FAILED", 0)))

            st.dataframe(df_logs.head(25), use_container_width=True, hide_index=True)
        else:
            st.info("Log database tidak tersedia pada mode fallback CSV.")

    with st.expander("Lihat 30 Baris Terakhir File Log Lokal (logs/acquisition.log)"):
        if LOG_FILE.exists():
            lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-30:]
            st.code("\n".join(lines), language="text")
        else:
            st.caption("File logs/acquisition.log tidak ditemukan.")

# =============================================================================
# TAB 6: AI TRADE ANALYST & EVALUASI AKURASI (SOAL 4)
# =============================================================================
with tab6:
    st.subheader("AI Trade Analyst (Data-Grounded Chatbot)")
    st.caption(
        "Chatbot ini membaca langsung tabel hasil analisis di Supabase (`export_clusters`, "
        "`cluster_profiles`, `sensitivity_summary`, dan `trade_data`) untuk menjawab pertanyaan "
        "pimpinan serta menjelaskan alasan rekomendasi tanpa halusinasi."
    )

    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    env_key = os.getenv("GEMINI_API_KEY", "")
    default_key = secret_key or env_key

    with st.expander("⚙️ Pengaturan Mode AI (Opsional)", expanded=False):
        user_api_key = st.text_input(
            "Gemini API Key (kosongkan untuk menggunakan kunci server/.env atau mode Fallback Lokal)",
            type="password",
            placeholder="AIza...",
        )
        active_key = user_api_key.strip() or default_key
        if active_key:
            st.success("Mode aktif: Gemini API + Data Grounding (dengan auto-fallback lokal).")
        else:
            st.info("Mode aktif: Fallback Analitik Lokal (Deterministic, 100% terikat tabel DB).")

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Halo! Saya **AI Trade Analyst** untuk dataset ekspor-impor Indonesia ke 5 negara mitra "
                    "(China, Jepang, India, AS, Korea Selatan; 2020–2025). Silakan pilih pertanyaan cepat di bawah "
                    "atau ketik pertanyaan analitis Anda."
                ),
                "meta": "System Ready",
            }
        ]

    st.markdown("**Pertanyaan Cepat (1-Klik):**")
    quick_prompts = [
        "Apa Top 5 produk dan negara prioritas ekspor Indonesia beserta alasannya?",
        "Apa produk prioritas ekspor nomor 1 ke USA dan bagaimana trennya?",
        "Jelaskan hasil klastering K-Means dan aksi diplomasi tiap klaster.",
        "Seberapa stabil model saat diuji stress test shock +100% dan hapus indikator?",
        "Berapa ekspor nikel Indonesia ke Jerman tahun 2024? (Uji Anti-Halusinasi)",
    ]
    q_cols = st.columns(len(quick_prompts))
    triggered_prompt = None
    for i, (col, qp) in enumerate(zip(q_cols, quick_prompts)):
        if col.button(qp[:42] + "...", key=f"qp_{i}", use_container_width=True, help=qp):
            triggered_prompt = qp

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    with st.form("ai_chat_form", clear_on_submit=True):
        user_q = st.text_input(
            "Tanyakan sesuatu tentang data perdagangan, skor, klaster, atau stress test:",
            placeholder="Contoh: Kenapa China HS 7501 jadi peringkat 1? atau cek HS 8543...",
        )
        submitted = st.form_submit_button("Kirim Pertanyaan", use_container_width=True)

    final_prompt = triggered_prompt or (user_q.strip() if submitted and user_q.strip() else None)
    if final_prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": final_prompt})
        with st.spinner("Menganalisis tabel database & menyusun jawaban..."):
            res = ask_trade_ai(
                question=final_prompt,
                data=data,
                chat_history=st.session_state["chat_messages"][:-1],
                api_key=active_key,
            )
        meta_txt = f"Mode: {res['mode']} | Retrieval kontekstual: {res['retrieved_items']} item"
        if res.get("error"):
            meta_txt += f" | Catatan fallback: {res['error'][:90]}"
        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": res["answer"], "meta": meta_txt}
        )
        st.rerun()

    if st.button("🗑️ Bersihkan Riwayat Chat"):
        st.session_state["chat_messages"] = st.session_state["chat_messages"][:1]
        st.rerun()

    st.divider()
    st.subheader("Audit Evaluasi AI vs Perhitungan Aktual (Soal 4)")
    df_ai_eval = data.get("ai_eval", pd.DataFrame())
    if not df_ai_eval.empty:
        n_pass = int((df_ai_eval["eval_status"] == "PASS").sum())
        e1, e2, e3 = st.columns(3)
        e1.metric("Total Kasus Uji", f"{len(df_ai_eval)} skenario")
        e2.metric("Akurasi Uji Otomatis", f"{n_pass}/{len(df_ai_eval)} PASS")
        e3.metric("Uji Guardrail Anti-Halusinasi", "2 Skenario (OOS & Forecast)")
        st.dataframe(df_ai_eval, use_container_width=True, hide_index=True)
    else:
        st.info("Jalankan `python -m src.eval_ai` untuk menghasilkan tabel audit evaluasi AI.")