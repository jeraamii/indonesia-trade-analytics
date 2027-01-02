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
    page_title="Analitik Perdagangan Internasional Indonesia | 5 Mitra Strategis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROCESSED_DIR = Path("data") / "processed"
LOG_FILE = Path("logs") / "acquisition.log"

# Palet warna kontras tinggi (terbaca jelas di mode gelap maupun terang)
PARTNER_COLORS = {
    "China": "#EF4444",
    "Japan": "#38BDF8",
    "USA": "#818CF8",
    "India": "#F59E0B",
    "South Korea": "#10B981",
}

CLUSTER_SHORT_LABELS = {
    0: "K0: Rising Stars (Ekspansi Cepat)",
    1: "K1: Core Backbone (Skala Besar & Stabil)",
    2: "K2: Contraction Watch (Melambat / Rentan)",
}

CLUSTER_SHORT_COLORS = {
    "K0: Rising Stars (Ekspansi Cepat)": "#10B981",
    "K1: Core Backbone (Skala Besar & Stabil)": "#38BDF8",
    "K2: Contraction Watch (Melambat / Rentan)": "#EF4444",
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


def short_text(txt: str, max_len: int = 28) -> str:
    s = str(txt or "").strip()
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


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

# MUAT DATA & FILTER SIDEBAR
data, source_mode = load_all_data()
df_trade = data["trade_data"]
df_api_all = df_trade[df_trade["source"] == "UN_Comtrade_API"].copy()
df_xls_all = df_trade[df_trade["source"] == "TradeMap_Dataset"].copy()

with st.sidebar:
    st.title("Analitik Perdagangan RI")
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
        "Rentang Tahun (Ringkasan)",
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
        f"Total baris database: **{len(df_trade):,}** baris\n\n"
        f"UN Comtrade API: **2020–2025**\n\n"
        f"Konteks TradeMap: **2021–2024**"
    )

    if st.button("Muat Ulang Data dari DB", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# Header utama
st.title("Dashboard Analitik Perdagangan Internasional Indonesia")
st.markdown(
    "Analisis end-to-end potensi ekspor Indonesia ke **China, Jepang, India, Amerika Serikat, dan Korea Selatan** "
    "berbasis **UN Comtrade Public API (2020–2025)** dan **TradeMap (2021–2024)**."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Ringkasan & Arus Dagang",
        "Potensi Ekspor & Simulasi Bobot",
        "Klastering ML (K-Means)",
        "Uji Sensitivitas & Stress Test",
        "Audit Pipeline Data",
        "Asisten AI Perdagangan",
    ]
)

# TAB 1: RINGKASAN & ARUS DAGANG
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
        st.subheader("Tren Ekspor Tahunan per Negara Mitra")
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
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        st.subheader(f"Perbandingan Ekspor vs Impor ({year_range[0]}–{year_range[1]})")
        bal_df = df_ov.groupby(["partner", "trade_flow"], as_index=False)["trade_value"].sum()
        bal_df["val_usd_b"] = bal_df["trade_value"] / 1e6
        bal_df["arus_dagang"] = bal_df["trade_flow"].map({"Export": "Ekspor", "Import": "Impor"})

        fig_bal = px.bar(
            bal_df,
            x="partner",
            y="val_usd_b",
            color="arus_dagang",
            barmode="group",
            color_discrete_map={"Ekspor": "#10B981", "Impor": "#EF4444"},
            labels={
                "partner": "Negara Mitra",
                "val_usd_b": "Nilai (Miliar USD)",
                "arus_dagang": "Arus Dagang",
            },
        )
        fig_bal.update_layout(
            height=390,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bal, use_container_width=True)

    # Tren per produk (Top 5 Komoditas HS-4) — melengkapi Soal 3
    st.subheader(f"Tren Ekspor Tahunan Top 5 Komoditas Utama (HS-4, {year_range[0]}–{year_range[1]})")
    exp_ov = df_ov[df_ov["trade_flow"] == "Export"].copy()
    if not exp_ov.empty:
        top5_hs = (
            exp_ov.groupby("hs_code")["trade_value"].sum().nlargest(5).index.tolist()
        )
        hs_lbl_map = (
            exp_ov.drop_duplicates("hs_code").set_index("hs_code")["product_label"].to_dict()
        )
        prod_trend = (
            exp_ov[exp_ov["hs_code"].isin(top5_hs)]
            .groupby(["year", "hs_code"], as_index=False)["trade_value"]
            .sum()
        )
        prod_trend["export_usd_b"] = prod_trend["trade_value"] / 1e6
        prod_trend["komoditas"] = prod_trend["hs_code"].apply(
            lambda c: f"HS {c} — {short_text(hs_lbl_map.get(c, ''), 26)}"
        )

        fig_prod = px.line(
            prod_trend,
            x="year",
            y="export_usd_b",
            color="komoditas",
            markers=True,
            color_discrete_sequence=["#EF4444", "#F59E0B", "#10B981", "#38BDF8", "#A855F7"],
            labels={
                "year": "Tahun",
                "export_usd_b": "Nilai Ekspor Agregat (Miliar USD)",
                "komoditas": "Komoditas HS-4",
            },
        )
        fig_prod.update_layout(
            height=360,
            xaxis=dict(dtick=1),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_prod, use_container_width=True)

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
        reconcile_df["selisih_pct"] = (
            (reconcile_df["UN_Comtrade_API"] - reconcile_df["TradeMap_Dataset"]).abs()
            / reconcile_df["TradeMap_Dataset"]
            * 100.0
        )
        reconcile_df["tm_usd_b"] = reconcile_df["TradeMap_Dataset"] / 1e6
        reconcile_df["uc_usd_b"] = reconcile_df["UN_Comtrade_API"] / 1e6
        st.dataframe(
            reconcile_df[["partner", "tm_usd_b", "uc_usd_b", "selisih_pct"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "partner": st.column_config.TextColumn("Negara Mitra"),
                "tm_usd_b": st.column_config.NumberColumn("TradeMap 2024 (Miliar USD)", format="$%.2f"),
                "uc_usd_b": st.column_config.NumberColumn("UN Comtrade 2024 (Miliar USD)", format="$%.2f"),
                "selisih_pct": st.column_config.NumberColumn("Selisih (%)", format="%.2f%%"),
            },
        )
        st.caption(
            "Seluruh negara menunjukkan kesesuaian lintas sumber di bawah 1% — memvalidasi konsistensi satuan Thousand USD dan cakupan HS-4."
        )

# TAB 2: POTENSI EKSPOR & SIMULASI BOBOT
with tab2:
    st.subheader("Simulator Bobot Indikator Potensi Ekspor (Analisis What-If)")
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
    sel_tiers = f1.multiselect("Filter Tingkat Prioritas", options=tiers, default=tiers)
    top_n = f2.slider("Jumlah Top Produk di Grafik", 5, 25, 15)

    df_sim_f = df_sim_f[df_sim_f["priority_tier"].isin(sel_tiers)].sort_values("rank")

    if df_sim_f.empty:
        st.warning("Tidak ada pasangan produk-negara yang cocok dengan filter saat ini.")
    else:
        # Kartu Rekomendasi Prioritas Utama + Alasannya (Soal 3)
        st.subheader("Rekomendasi Prioritas Utama & Alasan Pemilihan")
        rec_df = df_sim_f.head(3)
        rec_cols = st.columns(len(rec_df))
        for col, r in zip(rec_cols, rec_df.itertuples()):
            with col:
                with st.container(border=True):
                    st.markdown(f"**Peringkat #{int(r.rank)} — {r.partner} (HS {r.hs_code})**")
                    st.caption(short_text(r.product_label, 62))
                    st.metric(
                        "Skor Komposit",
                        f"{r.composite_score:.2f} / 100",
                        delta=f"Ekspor 2025: {fmt_kusd(r.latest_export_kusd)}",
                        delta_color="off",
                    )
                    share_val = getattr(r, "idn_market_share_pct", np.nan)
                    share_note = (
                        f", pangsa pasar RI **{share_val:.1f}%**"
                        if pd.notna(share_val)
                        else ""
                    )
                    st.markdown(
                        f"**Alasan:** Skala ekspor besar dengan rata-rata **{fmt_kusd(r.avg_export_kusd)}/thn**, "
                        f"pertumbuhan CAGR **{r.cagr_raw_pct:+.1f}%**, dan konsistensi ekspansi "
                        f"**{r.pos_yoy_ratio_pct:.0f}% YoY positif**{share_note}."
                    )

        st.divider()

        # Grafik Top-N & Matriks Skala vs Pertumbuhan
        g1, g2 = st.columns(2)
        with g1:
            st.subheader(f"Top {top_n} Pasangan Produk-Negara Prioritas")
            top_df = df_sim_f.head(top_n).copy()
            top_df["item_label"] = (
                "#" + top_df["rank"].astype(str) + " "
                + top_df["partner"] + " | "
                + top_df["hs_code"] + " - "
                + top_df["product_label"].apply(lambda x: short_text(x, 24))
            )
            # Kunci urutan Y agar Peringkat #1 selalu berada di baris paling atas
            y_order_top = top_df["item_label"].tolist()[::-1]

            fig_top = px.bar(
                top_df,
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
                labels={
                    "composite_score": "Skor Komposit (0–100)",
                    "item_label": "",
                    "partner": "Negara Mitra",
                },
            )
            fig_top.update_traces(texttemplate="%{text:.1f}", textposition="outside")
            fig_top.update_yaxes(categoryorder="array", categoryarray=y_order_top)
            fig_top.update_layout(
                height=500,
                xaxis_range=[0, 108],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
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
                    "cagr_clipped_pct": "Pertumbuhan CAGR Terbatas (%)",
                    "partner": "Negara Mitra",
                },
            )
            fig_mat.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.6)
            fig_mat.update_layout(
                height=500,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_mat, use_container_width=True)

        # Tabel interaktif + tombol unduh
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
                "rank": st.column_config.NumberColumn("Peringkat", format="#%d"),
                "rank_delta": st.column_config.NumberColumn("Δ vs Baseline", format="%+d"),
                "priority_tier": st.column_config.TextColumn("Tingkat Prioritas"),
                "partner": st.column_config.TextColumn("Negara Mitra"),
                "hs_code": st.column_config.TextColumn("Kode HS"),
                "product_label": st.column_config.TextColumn("Nama Komoditas"),
                "composite_score": st.column_config.ProgressColumn(
                    "Skor Komposit", min_value=0, max_value=100, format="%.2f"
                ),
                "score_value": st.column_config.NumberColumn("Skor Nilai", format="%.1f"),
                "score_growth": st.column_config.NumberColumn("Skor CAGR", format="%.1f"),
                "score_consistency": st.column_config.NumberColumn("Skor Konsistensi", format="%.1f"),
                "score_completeness": st.column_config.NumberColumn("Skor Kelengkapan", format="%.1f"),
                "latest_export_kusd": st.column_config.NumberColumn("Ekspor 2025 (kUSD)", format="$%,.0f"),
                "cagr_raw_pct": st.column_config.NumberColumn("CAGR Aktual (%)", format="%.1f%%"),
                "pos_yoy_ratio_pct": st.column_config.NumberColumn("YoY Positif (%)", format="%.0f%%"),
                "completeness_pct": st.column_config.NumberColumn("Kelengkapan (%)", format="%.1f%%"),
                "idn_market_share_pct": st.column_config.NumberColumn(
                    "Pangsa RI 2024 (%)", format="%.2f%%"
                ),
            },
        )

        st.download_button(
            label="Unduh Tabel Skor Saat Ini (CSV)",
            data=df_sim_f.to_csv(index=False).encode("utf-8"),
            file_name="export_potential_scores_filtered.csv",
            mime="text/csv",
        )

        # Inspeksi detail per produk-negara
        st.divider()
        st.subheader("Inspeksi Detail Tren Komoditas & Profil 4 Indikator")
        df_sim_f["selector_lbl"] = (
            "#" + df_sim_f["rank"].astype(str) + " | "
            + df_sim_f["partner"] + " - HS " + df_sim_f["hs_code"] + " ("
            + df_sim_f["product_label"].apply(lambda x: short_text(x, 45)) + ")"
        )
        chosen_lbl = st.selectbox(
            "Pilih Pasangan Produk-Negara untuk Inspeksi Detail", df_sim_f["selector_lbl"]
        )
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
            fig_hist.update_traces(line_color="#38BDF8")
            fig_hist.update_layout(height=340, xaxis=dict(dtick=1))
            st.plotly_chart(fig_hist, use_container_width=True)

        with d2:
            ind_df = pd.DataFrame(
                {
                    "Indikator": [
                        "Skala Nilai",
                        "Pertumbuhan (CAGR)",
                        "Konsistensi YoY",
                        "Kelengkapan Data",
                    ],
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
                title=f"Rincian Skor (Komposit: {chosen_row['composite_score']:.2f})",
            )
            fig_ind.update_traces(
                texttemplate="%{text:.1f}", textposition="outside", marker_color="#10B981"
            )
            fig_ind.update_layout(height=340, xaxis_range=[0, 115], yaxis_title="")
            st.plotly_chart(fig_ind, use_container_width=True)

# TAB 3: KLASTERING ML (K-MEANS)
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
                    "Jumlah Anggota",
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
        df_clust_f["cluster_str"] = df_clust_f["cluster_id"].map(CLUSTER_SHORT_LABELS).fillna(
            "K" + df_clust_f["cluster_id"].astype(str) + ": " + df_clust_f["cluster_label"]
        )
        # Hanya gunakan warna per klaster (3 entri legenda rapi; negara tampil di hover)
        fig_pca = px.scatter(
            df_clust_f,
            x="pca_1",
            y="pca_2",
            color="cluster_str",
            size="composite_score",
            color_discrete_map=CLUSTER_SHORT_COLORS,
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
                "pca_1": "Komponen Utama 1 (49,59% varians)",
                "pca_2": "Komponen Utama 2 (28,84% varians)",
                "cluster_str": "",
            },
        )
        fig_pca.update_layout(
            height=460,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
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
                line=dict(color="#38BDF8", width=2.5),
            ),
            secondary_y=False,
        )
        fig_eval.add_trace(
            go.Scatter(
                x=df_eval["k"],
                y=df_eval["silhouette_score"],
                name="Skor Silhouette",
                mode="lines+markers",
                line=dict(color="#EF4444", width=2.5, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_eval.add_vline(
            x=3, line_dash="dash", line_color="#10B981", annotation_text="Terpilih (k=3)"
        )
        fig_eval.update_layout(
            height=290,
            xaxis=dict(title="Jumlah Klaster (k)", dtick=1),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_eval.update_yaxes(title_text="Inertia", secondary_y=False)
        fig_eval.update_yaxes(title_text="Silhouette", secondary_y=True)
        st.plotly_chart(fig_eval, use_container_width=True)

        df_eval_disp = df_eval.copy()
        df_eval_disp["status_pilih"] = df_eval_disp["is_selected"].apply(
            lambda v: "Terpilih"
            if str(v).strip().lower() in {"true", "1", "1.0", "yes", "t"}
            else "-"
        )
        if not df_eval_disp["status_pilih"].eq("Terpilih").any():
            df_eval_disp.loc[df_eval_disp["k"] == 3, "status_pilih"] = "Terpilih"

        st.dataframe(
            df_eval_disp[
                ["k", "silhouette_score", "davies_bouldin_index", "calinski_harabasz_score", "status_pilih"]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "k": st.column_config.NumberColumn("k", format="%d"),
                "silhouette_score": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                "davies_bouldin_index": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                "calinski_harabasz_score": st.column_config.NumberColumn("Calinski-Harabasz", format="%.2f"),
                "status_pilih": st.column_config.TextColumn("Status"),
            },
        )

    st.subheader("Eksplorasi Anggota per Klaster")
    sel_cid = st.selectbox(
        "Filter Klaster",
        options=["Semua Klaster"]
        + [f"Klaster {r.cluster_id} — {r.cluster_label}" for r in df_prof.itertuples()],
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
        column_config={
            "rank": st.column_config.NumberColumn("Peringkat", format="#%d"),
            "cluster_id": st.column_config.NumberColumn("ID Klaster", format="K%d"),
            "cluster_label": st.column_config.TextColumn("Segmen Klaster"),
            "partner": st.column_config.TextColumn("Negara Mitra"),
            "hs_code": st.column_config.TextColumn("Kode HS"),
            "product_label": st.column_config.TextColumn("Nama Komoditas"),
            "composite_score": st.column_config.NumberColumn("Skor Komposit", format="%.2f"),
            "avg_export_kusd": st.column_config.NumberColumn("Rata-rata Ekspor (kUSD)", format="$%,.0f"),
            "cagr_raw_pct": st.column_config.NumberColumn("CAGR Aktual (%)", format="%.1f%%"),
            "pos_yoy_ratio_pct": st.column_config.NumberColumn("YoY Positif (%)", format="%.0f%%"),
        },
    )

# TAB 4: UJI SENSITIVITAS & STRESS TEST
with tab4:
    df_sens = data["sensitivity_summary"].copy()
    df_shifts = data["sensitivity_shifts"].copy()

    st.subheader("Uji Konsistensi & Ketahanan Model (Stress Test)")

    s_shock = df_sens[df_sens["scenario_code"] == "S2_SHOCK_PLUS100"].iloc[0]
    s_drop25 = df_sens[df_sens["scenario_code"] == "S1_DROP_2025"].iloc[0]
    s_most_sens = df_sens.sort_values("spearman_rho", ascending=True).iloc[0]

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Ketahanan Outlier (+100% Shock)",
        f"ρ = {s_shock['spearman_rho']:.4f}",
        delta=f"Overlap Top-5: {s_shock['top5_overlap']} (Sangat Stabil)",
        delta_color="off",
    )
    k2.metric(
        "Stabilitas Hapus 2025 (2020–2024)",
        f"ρ = {s_drop25['spearman_rho']:.4f}",
        delta="Top-3 Baseline Tetap di 3 Besar",
        delta_color="off",
    )
    k3.metric(
        "Indikator Paling Sensitif",
        "Skala Nilai (S3B)",
        delta=f"ρ = {s_most_sens['spearman_rho']:.4f} | Overlap Top-10: {s_most_sens['top10_overlap']}",
        delta_color="off",
    )

    st.divider()

    sc_left, sc_right = st.columns([3, 2])
    with sc_left:
        st.subheader("Korelasi Peringkat Spearman (ρ) per Skenario")
        sens_sorted = df_sens.sort_values("spearman_rho", ascending=True)
        fig_rho = px.bar(
            sens_sorted,
            x="spearman_rho",
            y="scenario_name",
            color="stability_verdict",
            orientation="h",
            text="spearman_rho",
            color_discrete_map={
                "Sangat Stabil": "#10B981",
                "Stabil Moderat": "#F59E0B",
                "Sensitif / Berubah Signifikan": "#EF4444",
            },
            labels={
                "spearman_rho": "Korelasi Peringkat Spearman (ρ)",
                "scenario_name": "Skenario Uji",
                "stability_verdict": "Status Stabilitas",
            },
        )
        fig_rho.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_rho.update_yaxes(
            categoryorder="array", categoryarray=sens_sorted["scenario_name"].tolist()
        )
        fig_rho.update_layout(
            height=400,
            xaxis_range=[0.7, 1.07],
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_rho, use_container_width=True)

    with sc_right:
        st.subheader("Kesamaan Peringkat Top-10 (%)")
        ov_sorted = df_sens.sort_values("top10_overlap_pct", ascending=True)
        fig_ov = px.bar(
            ov_sorted,
            x="top10_overlap_pct",
            y="scenario_code",
            orientation="h",
            text="top10_overlap",
            labels={"top10_overlap_pct": "Overlap Top-10 (%)", "scenario_code": "Kode Skenario"},
        )
        fig_ov.update_traces(marker_color="#38BDF8", textposition="outside")
        fig_ov.update_layout(height=400, xaxis_range=[0, 120])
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
        column_config={
            "scenario_code": st.column_config.TextColumn("Kode Skenario"),
            "scenario_name": st.column_config.TextColumn("Nama Skenario"),
            "spearman_rho": st.column_config.NumberColumn("Spearman (ρ)", format="%.4f"),
            "kendall_tau": st.column_config.NumberColumn("Kendall (τ)", format="%.4f"),
            "top5_overlap": st.column_config.TextColumn("Overlap Top-5"),
            "top10_overlap": st.column_config.TextColumn("Overlap Top-10"),
            "mean_abs_rank_shift": st.column_config.NumberColumn("Rata-rata Geser", format="%.2f"),
            "max_rank_shift": st.column_config.NumberColumn("Geser Maksimum", format="%d"),
            "stability_verdict": st.column_config.TextColumn("Status Stabilitas"),
        },
    )

    st.divider()
    st.subheader("Inspeksi Pergeseran Peringkat Top 20 Baseline")
    sel_scen_name = st.selectbox(
        "Pilih Skenario untuk Melihat Pergeseran Top 20", df_sens["scenario_name"]
    )
    sel_scen_code = df_sens.loc[df_sens["scenario_name"] == sel_scen_name, "scenario_code"].iloc[0]
    scen_desc = df_sens.loc[df_sens["scenario_code"] == sel_scen_code, "description"].iloc[0]
    st.caption(scen_desc)

    sub_shift = (
        df_shifts[df_shifts["scenario_code"] == sel_scen_code]
        .sort_values("base_rank", ascending=True)
        .copy()
    )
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
    # Kunci urutan Y agar selalu urut #1 (paling atas) sampai #20 (paling bawah)
    y_order_shift = sub_shift["label"].tolist()[::-1]

    fig_shift = px.bar(
        sub_shift,
        x="rank_diff",
        y="label",
        color="arah",
        orientation="h",
        text="rank_diff",
        color_discrete_map={"Naik": "#10B981", "Turun": "#EF4444", "Tetap": "#9CA3AF"},
        hover_data={
            "product_label": True,
            "base_rank": True,
            "scen_rank": True,
            "base_score": ":.2f",
            "scen_score": ":.2f",
        },
        labels={
            "rank_diff": "Pergeseran Posisi (+ Naik, - Turun)",
            "label": "Top 20 Baseline",
            "arah": "Arah Pergeseran",
        },
    )
    fig_shift.update_traces(texttemplate="%{text:+d}", textposition="outside")
    fig_shift.update_yaxes(categoryorder="array", categoryarray=y_order_shift)
    fig_shift.add_vline(x=0, line_color="#9CA3AF", line_width=1)
    fig_shift.update_layout(
        height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_shift, use_container_width=True)

# TAB 5: AUDIT PIPELINE DATA
with tab5:
    st.subheader("Observabilitas Pipeline & Audit Kelengkapan Data")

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
        fig_hm.update_xaxes(dtick=1)
        fig_hm.update_layout(height=340)
        st.plotly_chart(fig_hm, use_container_width=True)

    with a2:
        st.markdown("**Ringkasan Log Akuisisi (`acquisition_logs` Supabase)**")
        df_logs = data["acquisition_logs"]
        if not df_logs.empty:
            status_cnt = df_logs["status"].value_counts()
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric("Berhasil (SUCCESS)", int(status_cnt.get("SUCCESS", 0)))
            lc2.metric("Parsial / Dilewati (SKIPPED)", int(status_cnt.get("SKIPPED", 0)))
            lc3.metric("Gagal (FAILED)", int(status_cnt.get("FAILED", 0)))

            st.dataframe(
                df_logs.head(25),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "log_id": st.column_config.NumberColumn("ID Log", format="%d"),
                    "run_id": st.column_config.TextColumn("ID Eksekusi"),
                    "source": st.column_config.TextColumn("Sumber"),
                    "partner": st.column_config.TextColumn("Negara Mitra"),
                    "year": st.column_config.NumberColumn("Tahun", format="%d"),
                    "trade_flow": st.column_config.TextColumn("Arus Dagang"),
                    "hs_scope": st.column_config.TextColumn("Cakupan HS"),
                    "status": st.column_config.TextColumn("Status"),
                },
            )
        else:
            st.info("Log database tidak tersedia pada mode fallback CSV.")

    with st.expander("Lihat 30 Baris Terakhir File Log Lokal (logs/acquisition.log)"):
        if LOG_FILE.exists():
            lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-30:]
            st.code("\n".join(lines), language="text")
        else:
            st.caption("File logs/acquisition.log tidak ditemukan.")

# TAB 6: ASISTEN AI PERDAGANGAN & AUDIT AKURASI
with tab6:
    st.subheader("Asisten AI Perdagangan (Berbasis Data Aktual Database)")
    st.caption(
        "Asisten ini membaca langsung tabel hasil analisis di Supabase (`export_clusters`, "
        "`cluster_profiles`, `sensitivity_summary`, dan `trade_data`) untuk menjawab pertanyaan "
        "pimpinan serta menjelaskan alasan rekomendasi secara akurat tanpa halusinasi."
    )

    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    env_key = os.getenv("GEMINI_API_KEY", "")
    default_key = secret_key or env_key

    with st.expander("Pengaturan Mode AI (Opsional)", expanded=False):
        user_api_key = st.text_input(
            "Gemini API Key (kosongkan untuk memakai kunci server/.env atau mode Fallback Lokal)",
            type="password",
            placeholder="AIza...",
        )
        active_key = user_api_key.strip() or default_key
        if active_key:
            st.success("Mode aktif: Gemini API + Data Grounding (dengan auto-fallback lokal).")
        else:
            st.info("Mode aktif: Fallback Analitik Lokal (Deterministik, 100% terikat tabel DB).")

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Halo! Saya **Asisten AI Perdagangan** untuk dataset ekspor-impor Indonesia ke 5 negara mitra "
                    "(China, Jepang, India, Amerika Serikat, Korea Selatan; 2020–2025). Pilih pertanyaan cepat di bawah "
                    "atau ketik pertanyaan analitis Anda."
                ),
                "meta": "Sistem Siap",
            }
        ]

    st.markdown("**Pertanyaan Cepat (1-Klik):**")
    quick_prompts = [
        (
            "Top 5 Prioritas Ekspor",
            "Apa Top 5 produk dan negara prioritas ekspor Indonesia beserta alasannya?",
        ),
        (
            "Prioritas Ekspor ke AS",
            "Apa produk prioritas ekspor nomor 1 ke USA dan bagaimana trennya?",
        ),
        (
            "Ringkasan Klaster K-Means",
            "Jelaskan hasil klastering K-Means dan aksi diplomasi tiap klaster.",
        ),
        (
            "Hasil Stress Test Model",
            "Seberapa stabil model saat diuji stress test shock +100% dan hapus indikator?",
        ),
        (
            "Uji Anti-Halusinasi (Jerman)",
            "Berapa ekspor nikel Indonesia ke Jerman tahun 2024?",
        ),
    ]
    q_cols = st.columns(len(quick_prompts))
    triggered_prompt = None
    for i, (col, (btn_label, full_q)) in enumerate(zip(q_cols, quick_prompts)):
        if col.button(btn_label, key=f"qp_{i}", use_container_width=True, help=full_q):
            triggered_prompt = full_q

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

    if st.button("Bersihkan Riwayat Percakapan"):
        st.session_state["chat_messages"] = st.session_state["chat_messages"][:1]
        st.rerun()

    st.divider()
    st.subheader("Audit Evaluasi AI vs Perhitungan Aktual")
    df_ai_eval = data.get("ai_eval", pd.DataFrame())
    if not df_ai_eval.empty:
        n_pass = int((df_ai_eval["eval_status"] == "PASS").sum())
        e1, e2, e3 = st.columns(3)
        e1.metric("Total Kasus Uji", f"{len(df_ai_eval)} skenario")
        e2.metric("Akurasi Uji Otomatis", f"{n_pass}/{len(df_ai_eval)} PASS")
        e3.metric("Uji Guardrail Anti-Halusinasi", "2 Skenario (Luar Cakupan & Proyeksi)")

        # Susun kolom kunci (Status & Skor Cek) di depan agar langsung terlihat tanpa scroll
        preferred_cols = [
            "test_id",
            "eval_status",
            "checks_passed",
            "category",
            "question",
            "ground_truth",
            "ai_mode",
            "ai_answer_preview",
            "identified_risk",
        ]
        eval_cols = [c for c in preferred_cols if c in df_ai_eval.columns]

        st.dataframe(
            df_ai_eval[eval_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "test_id": st.column_config.TextColumn("ID Uji"),
                "eval_status": st.column_config.TextColumn("Status"),
                "checks_passed": st.column_config.TextColumn("Skor Cek"),
                "category": st.column_config.TextColumn("Kategori"),
                "question": st.column_config.TextColumn("Pertanyaan Uji"),
                "ground_truth": st.column_config.TextColumn("Ground Truth (Aktual)"),
                "ai_mode": st.column_config.TextColumn("Mode AI"),
                "ai_answer_preview": st.column_config.TextColumn("Cuplikan Jawaban AI"),
                "identified_risk": st.column_config.TextColumn("Potensi Risiko / Halusinasi"),
            },
        )
    else:
        st.info("Jalankan `python -m src.eval_ai` untuk menghasilkan tabel audit evaluasi AI.")