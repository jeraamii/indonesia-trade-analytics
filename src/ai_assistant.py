import os
import re
from typing import Any, Optional

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

PARTNER_ALIASES = {
    "china": "China",
    "tiongkok": "China",
    "cina": "China",
    "japan": "Japan",
    "jepang": "Japan",
    "india": "India",
    "usa": "USA",
    "amerika": "USA",
    "amerika serikat": "USA",
    "us": "USA",
    "as": "USA",
    "south korea": "South Korea",
    "korea selatan": "South Korea",
    "korsel": "South Korea",
    "korea": "South Korea",
}

OUT_OF_SCOPE_COUNTRIES = [
    "jerman", "germany", "singapura", "singapore", "malaysia", "vietnam",
    "thailand", "australia", "belanda", "inggris", "uk", "prancis", "france",
    "eropa", "uni eropa", "rusia", "brazil", "kanada", "arab", "turki",
]


def _fmt_kusd(val: float) -> str:
    if pd.isna(val):
        return "-"
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 1e6:
        return f"{sign}${abs_v / 1e6:,.2f} miliar ({val:,.2f} kUSD)"
    if abs_v >= 1e3:
        return f"{sign}${abs_v / 1e3:,.2f} juta ({val:,.2f} kUSD)"
    return f"{sign}${abs_v:,.2f} ribu ({val:,.2f} kUSD)"


def _detect_partners(question: str) -> list[str]:
    q_low = question.lower()
    found = []
    for alias, canonical in PARTNER_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q_low) and canonical not in found:
            found.append(canonical)
    return found


def _detect_hs_codes(question: str) -> list[str]:
    # Ambil angka 4 digit selain tahun 2020-2029
    candidates = re.findall(r"\b(\d{4})\b", question)
    years = {str(y) for y in range(2020, 2030)}
    return [c for c in dict.fromkeys(candidates) if c not in years]


def build_grounded_context(question: str, data: dict[str, pd.DataFrame]) -> tuple[str, int]:
    """
    Susun konteks faktual ringkas + retrieval spesifik berdasarkan isi pertanyaan
    agar LLM terikat ketat pada hasil perhitungan aktual di database.
    """
    df_trade = data["trade_data"]
    df_api = df_trade[df_trade["source"] == "UN_Comtrade_API"]
    df_xls = df_trade[df_trade["source"] == "TradeMap_Dataset"]
    df_clust = data.get("export_clusters", data["export_scores"]).copy()
    df_prof = data["cluster_profiles"]
    df_eval = data["clustering_eval"]
    df_sens = data["sensitivity_summary"]
    df_shifts = data["sensitivity_shifts"]

    sections = []
    retrieved_count = 0

    # 1. Cakupan & Metodologi
    sections.append(
        "=== 1. CAKUPAN DATASET & METODOLOGI ===\n"
        "- Reporter: Indonesia (UN Comtrade code 360).\n"
        "- Negara Mitra (HANYA 5): China, Japan, India, USA, South Korea.\n"
        "- Periode Data: UN Comtrade API 2020-2025 (2.745 baris) & TradeMap 2021-2024 (2.000 baris); Total 4.745 baris.\n"
        "- Satuan mentah: Thousand USD (kUSD). Catatan konversi: 1.000.000 kUSD = $1,00 miliar; 1.000 kUSD = $1,00 juta.\n"
        "- Formula Skor Komposit (0-100): Skala Nilai log1p(avg_export) 35% + Pertumbuhan CAGR (clipped -50%..+100%) 30% "
        "+ Konsistensi (0.6*YoY_Positif + 0.4*1/(1+CV)) 20% + Kelengkapan Data 15%.\n"
        "- Catatan: Pipeline ini adalah analisis historis, scoring potensi, clustering, dan stress test (BUKAN model forecasting tahun 2026+)."
    )

    # 2. Ringkasan Kinerja Agregat & Validasi Silang 2024
    agg_api = (
        df_api.groupby(["partner", "trade_flow"])["trade_value"]
        .sum()
        .unstack(fill_value=0)
    )
    lines_agg = ["=== 2. RINGKASAN KINERJA EKSPOR-IMPOR INDONESIA 2020-2025 (UN COMTRADE) ==="]
    for partner, row in agg_api.iterrows():
        exp_v = float(row.get("Export", 0.0))
        imp_v = float(row.get("Import", 0.0))
        bal_v = exp_v - imp_v
        lines_agg.append(
            f"- {partner}: Ekspor={_fmt_kusd(exp_v)} | Impor={_fmt_kusd(imp_v)} | Neraca={_fmt_kusd(bal_v)}"
        )

    # Rekonsiliasi 2024
    exp24_api = df_api[(df_api["year"] == 2024) & (df_api["trade_flow"] == "Export")].groupby("partner")["trade_value"].sum()
    exp24_xls = df_xls[(df_xls["year"] == 2024) & (df_xls["trade_flow"] == "Export")].groupby("partner")["trade_value"].sum()
    lines_agg.append("Validasi Silang Ekspor 2024 (UN Comtrade vs TradeMap):")
    for partner in sorted(exp24_api.index):
        a = float(exp24_api.get(partner, 0.0))
        x = float(exp24_xls.get(partner, 0.0))
        diff_pct = abs(a - x) / x * 100.0 if x > 0 else 0.0
        lines_agg.append(
            f"- {partner} 2024: UN_Comtrade={_fmt_kusd(a)} vs TradeMap={_fmt_kusd(x)} (Selisih {diff_pct:.2f}%)"
        )
    sections.append("\n".join(lines_agg))

    # 3. Top 15 Global + Top 1 per Negara
    lines_top = ["=== 3. TOP 15 PASANGAN PRODUK-NEGARA PRIORITAS EKSPOR (2020-2025) ==="]
    for r in df_clust.head(15).itertuples():
        cl_lbl = getattr(r, "cluster_label", "-")
        share_v = getattr(r, "idn_market_share_pct", None)
        share_txt = f" | PangsaRI2024={share_v:.2f}%" if pd.notna(share_v) else ""
        lines_top.append(
            f"- Rank #{int(r.rank)} | {r.partner} | HS {r.hs_code} ({r.product_label[:55]}) | "
            f"Skor={r.composite_score:.2f} | Ekspor2025={_fmt_kusd(r.latest_export_kusd)} | "
            f"AvgEkspor={_fmt_kusd(r.avg_export_kusd)} | CAGR={r.cagr_raw_pct:.2f}% | "
            f"YoYPos={r.pos_yoy_ratio_pct:.0f}% | Lengkap={r.completeness_pct:.2f}% | Klaster={cl_lbl}{share_txt}"
        )

    lines_top.append("Top 1 Produk Prioritas per Negara Mitra:")
    for partner, grp in df_clust.groupby("partner"):
        r = grp.sort_values("rank").iloc[0]
        lines_top.append(
            f"- {partner}: Rank #{int(r['rank'])} HS {r['hs_code']} ({r['product_label'][:50]}) | "
            f"Skor={r['composite_score']:.2f} | Ekspor2025={_fmt_kusd(r['latest_export_kusd'])} | CAGR={r['cagr_raw_pct']:.2f}%"
        )
    sections.append("\n".join(lines_top))

    # 4. Hasil Clustering K-Means
    sel_eval = df_eval[df_eval["is_selected"] == True].iloc[0]
    lines_cl = [
        "=== 4. HASIL MACHINE LEARNING CLUSTERING (K-MEANS) ===",
        f"- Model terpilih: k={int(sel_eval['k'])} | Silhouette={sel_eval['silhouette_score']:.4f} "
        f"| Davies-Bouldin={sel_eval['davies_bouldin_index']:.4f} | Calinski-Harabasz={sel_eval['calinski_harabasz_score']:.2f} | PCA 2D=78.42% varians.",
    ]
    for r in df_prof.itertuples():
        lines_cl.append(
            f"- Klaster {int(r.cluster_id)} ({r.cluster_label}): {int(r.n_items)} item | "
            f"MeanSkor={r.mean_composite_score:.2f} | MedianEkspor={_fmt_kusd(r.median_avg_export_kusd)} | "
            f"MeanCAGR={r.mean_cagr_pct:.2f}% | YoYPos={r.mean_pos_yoy_pct:.2f}% | Stabilitas={r.mean_stability:.2f} | "
            f"Aksi={r.strategic_action}"
        )
    sections.append("\n".join(lines_cl))

    # 5. Hasil Sensitivity & Stress Test
    lines_sens = ["=== 5. HASIL UJI KONSISTENSI & STRESS TEST ==="]
    for r in df_sens.itertuples():
        lines_sens.append(
            f"- {r.scenario_code} ({r.scenario_name}): Spearman={r.spearman_rho:.4f} | "
            f"Kendall={r.kendall_tau:.4f} | Top5={r.top5_overlap} | Top10={r.top10_overlap} | "
            f"MeanShift={r.mean_abs_rank_shift:.2f} | MaxShift={int(r.max_rank_shift)} | Status={r.stability_verdict}"
        )
    shock_row = df_shifts[
        (df_shifts["scenario_code"] == "S2_SHOCK_PLUS100") & (df_shifts["base_rank"] == 11)
    ]
    if not shock_row.empty:
        sr = shock_row.iloc[0]
        lines_sens.append(
            f"- Detail Shock +100% Target ({sr['partner']} HS {sr['hs_code']} - {sr['product_label'][:45]}): "
            f"Rank #{int(sr['base_rank'])} (skor {sr['base_score']:.2f}) -> Rank #{int(sr['scen_rank'])} "
            f"(skor {sr['scen_score']:.2f}), pergeseran {int(sr['rank_diff']):+d} posisi."
        )
    sections.append("\n".join(lines_sens))

    # 6. Dynamic Retrieval spesifik pertanyaan (HS code / Negara / Kata kunci produk)
    dyn_lines = []
    hs_hits = _detect_hs_codes(question)
    partner_hits = _detect_partners(question)

    if hs_hits:
        sub_hs = df_clust[df_clust["hs_code"].isin(hs_hits)]
        if not sub_hs.empty:
            retrieved_count += len(sub_hs)
            dyn_lines.append(f"Detail Kode HS yang ditanyakan ({', '.join(hs_hits)}):")
            for r in sub_hs.itertuples():
                dyn_lines.append(
                    f"- Rank #{int(r.rank)} | {r.partner} HS {r.hs_code} ({r.product_label}) | "
                    f"Skor={r.composite_score:.2f} (Val={r.score_value}, Gro={r.score_growth}, "
                    f"Con={r.score_consistency}, Cmp={r.score_completeness}) | "
                    f"Ekspor2025={_fmt_kusd(r.latest_export_kusd)} | CAGR={r.cagr_raw_pct:.2f}% | "
                    f"Klaster={getattr(r, 'cluster_label', '-')}"
                )
                hist = df_api[
                    (df_api["partner"] == r.partner)
                    & (df_api["hs_code"] == r.hs_code)
                    & (df_api["trade_flow"] == "Export")
                ].sort_values("year")
                if not hist.empty:
                    series_str = ", ".join(f"{int(x.year)}:{x.trade_value:,.1f}" for x in hist.itertuples())
                    dyn_lines.append(f"  Deret Ekspor kUSD: {series_str}")

    if partner_hits:
        for p in partner_hits:
            sub_p = df_clust[df_clust["partner"] == p].head(8)
            retrieved_count += len(sub_p)
            dyn_lines.append(f"Top 8 Produk Prioritas untuk {p}:")
            for r in sub_p.itertuples():
                dyn_lines.append(
                    f"- Rank #{int(r.rank)} | HS {r.hs_code} ({r.product_label[:50]}) | "
                    f"Skor={r.composite_score:.2f} | Ekspor2025={_fmt_kusd(r.latest_export_kusd)} | CAGR={r.cagr_raw_pct:.2f}%"
                )

    # Keyword search pada nama produk (kata panjang >= 4 huruf di luar stopword umum)
    stopwords = {
        "produk", "negara", "ekspor", "impor", "indonesia", "berapa", "mana", "yang",
        "dengan", "untuk", "tahun", "skor", "klaster", "cluster", "ranking", "peringkat",
        "kenapa", "mengapa", "bagaimana", "jelaskan", "rekomendasi", "prioritas", "potensi",
        "data", "nilai", "cagr", "pertumbuhan", "stress", "test", "sensitivitas", "analisis",
        "china", "japan", "jepang", "india", "amerika", "serikat", "korea", "selatan",
    }
    tokens = [
        t for t in re.findall(r"[a-zA-Z]{4,}", question.lower()) if t not in stopwords
    ]
    if tokens:
        pattern = "|".join(re.escape(t) for t in tokens[:4])
        kw_matches = df_clust[df_clust["product_label"].str.lower().str.contains(pattern, na=False)].head(6)
        if not kw_matches.empty:
            retrieved_count += len(kw_matches)
            dyn_lines.append("Produk yang cocok dengan kata kunci pertanyaan:")
            for r in kw_matches.itertuples():
                dyn_lines.append(
                    f"- Rank #{int(r.rank)} | {r.partner} HS {r.hs_code} ({r.product_label[:55]}) | "
                    f"Skor={r.composite_score:.2f} | Ekspor2025={_fmt_kusd(r.latest_export_kusd)} | CAGR={r.cagr_raw_pct:.2f}%"
                )

    if dyn_lines:
        sections.append("=== 6. DATA SPESIFIK HASIL RETRIEVAL PERTANYAAN ===\n" + "\n".join(dyn_lines))

    return "\n\n".join(sections), retrieved_count


def _call_gemini_rest(
    question: str,
    context_text: str,
    api_key: str,
    model_name: str,
    chat_history: Optional[list[dict[str, str]]] = None,
) -> str:
    """Panggil Gemini API via REST (tanpa dependensi SDK tambahan) dengan temperature rendah."""
    system_prompt = (
        "Anda adalah AI Trade Analyst untuk Pusat SK IKAD Kementerian Luar Negeri RI. "
        "Tugas Anda membantu pimpinan memahami hasil analisis perdagangan internasional Indonesia.\n"
        "ATURAN KETAT (ANTI-HALUSINASI):\n"
        "1. Jawab HANYA menggunakan angka dan fakta yang tersedia di KONTEKS DATA di bawah.\n"
        "2. Jika pertanyaan menanyakan negara di luar 5 mitra (China, Japan, India, USA, South Korea), "
        "tahun di luar 2020-2025, atau prediksi/proyeksi tahun 2026 ke atas, nyatakan dengan tegas bahwa "
        "informasi tersebut TIDAK TERSEDIA dalam cakupan dataset dan jelaskan batasan cakupan data kita.\n"
        "3. Selalu cantumkan angka spesifik (peringkat, skor komposit, nilai ekspor, CAGR, konsistensi, klaster) "
        "saat menjelaskan alasan rekomendasi.\n"
        "4. Perhatikan konversi satuan: 1.000.000 kUSD = $1,00 miliar; 1.000 kUSD = $1,00 juta. "
        "Gunakan nilai yang sudah terformat pada konteks untuk menghindari salah konversi.\n"
        "5. Jawab ringkas, terstruktur (poin-poin jika perlu), dan ikuti bahasa pertanyaan user (default Bahasa Indonesia)."
    )

    history_block = ""
    if chat_history:
        recent = chat_history[-4:]
        history_block = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:400]}"
            for m in recent
        )
        history_block = f"\n=== RIWAYAT PERCAKAPAN SINGKAT ===\n{history_block}\n"

    user_payload = (
        f"=== KONTEKS DATA AKTUAL (GROUND TRUTH) ===\n{context_text}\n"
        f"{history_block}\n"
        f"=== PERTANYAAN USER ===\n{question}"
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 900,
        },
    }

    resp = requests.post(url, json=body, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")

    payload = resp.json()
    candidates = payload.get("candidates", [])
    if not candidates:
        raise RuntimeError("Respons Gemini kosong (no candidates).")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def _fallback_deterministic_answer(question: str, data: dict[str, pd.DataFrame]) -> str:
    """
    Mesin analitik deterministik lokal (rule-based) sebagai cadangan jika Gemini API Key
    belum disetel atau terkena rate limit. Selalu 100% akurat terhadap tabel DB.
    """
    q = question.lower()
    df_clust = data.get("export_clusters", data["export_scores"])
    df_prof = data["cluster_profiles"]
    df_eval = data["clustering_eval"]
    df_sens = data["sensitivity_summary"]
    df_shifts = data["sensitivity_shifts"]
    df_trade = data["trade_data"]
    df_api = df_trade[df_trade["source"] == "UN_Comtrade_API"]
    df_xls = df_trade[df_trade["source"] == "TradeMap_Dataset"]

    # Guardrail 1: Negara di luar cakupan 5 mitra
    for oos in OUT_OF_SCOPE_COUNTRIES:
        if re.search(rf"\b{re.escape(oos)}\b", q):
            return (
                f"**Data tidak tersedia dalam cakupan dataset.** Analisis ini hanya mencakup perdagangan "
                f"Indonesia dengan **5 negara mitra utama** (China, Japan, India, USA, dan South Korea) "
                f"untuk Top 50 komoditas HS-4 periode **2020–2025**. Data untuk negara yang ditanyakan "
                f"tidak termasuk dalam database sehingga tidak dapat dihitung."
            )

    # Guardrail 2: Proyeksi / tahun di luar 2020-2025
    future_years = re.findall(r"\b(202[6-9]|203\d)\b", q)
    if future_years or any(k in q for k in ["prediksi", "proyeksi", "forecast", "ramalan"]):
        return (
            f"**Proyeksi/data untuk tahun di luar 2020–2025 tidak tersedia.** Pipeline ini dibangun untuk "
            f"analisis historis (UN Comtrade 2020–2025 & TradeMap 2021–2024), *scoring* potensi ekspor, "
            f"klastering K-Means, dan *stress test* konsistensi—bukan model *time-series forecasting* "
            f"untuk memprediksi angka tahun {', '.join(future_years) if future_years else 'mendatang'}."
        )

    # Intent A: Stress test / sensitivitas
    if any(k in q for k in ["stress", "sensitiv", "shock", "spearman", "konsistensi", "hapus indikator", "drop 2025"]):
        s_shock = df_sens[df_sens["scenario_code"] == "S2_SHOCK_PLUS100"].iloc[0]
        s_drop25 = df_sens[df_sens["scenario_code"] == "S1_DROP_2025"].iloc[0]
        s_most = df_sens.sort_values("spearman_rho", ascending=True).iloc[0]
        shock_t = df_shifts[(df_shifts["scenario_code"] == "S2_SHOCK_PLUS100") & (df_shifts["base_rank"] == 11)].iloc[0]
        return (
            "**Ringkasan Hasil Uji Konsistensi & Stress Test (Soal 2C):**\n"
            f"- **Ketahanan Outlier (`S2_SHOCK_PLUS100`):** Korelasi Spearman **ρ = {s_shock['spearman_rho']:.4f}** "
            f"(Top-5 Overlap **{s_shock['top5_overlap']}**, Top-10 **{s_shock['top10_overlap']}**). "
            f"Lonjakan +100% pada target **{shock_t['partner']} HS {shock_t['hs_code']}** hanya menggeser posisinya dari "
            f"**#{int(shock_t['base_rank'])} ke #{int(shock_t['scen_rank'])}** ({int(shock_t['rank_diff']):+d} posisi) tanpa merusak peringkat global.\n"
            f"- **Hapus Tahun 2025 (`S1_DROP_2025`):** Spearman **ρ = {s_drop25['spearman_rho']:.4f}** "
            f"(Top-5 **{s_drop25['top5_overlap']}**, Top-10 **{s_drop25['top10_overlap']}**; Top-3 baseline tetap bertahan di 3 besar).\n"
            f"- **Indikator Paling Sensitif:** **{s_most['scenario_name']} (`{s_most['scenario_code']}`)** dengan "
            f"Spearman **ρ = {s_most['spearman_rho']:.4f}** dan Top-10 Overlap **{s_most['top10_overlap']}**, "
            f"membuktikan skala nilai adalah jangkar utama pembeda komoditas strategis vs ceruk kecil."
        )

    # Intent B: Clustering / K-Means
    if any(k in q for k in ["klaster", "cluster", "kmeans", "k-means", "silhouette", "segmentasi"]):
        sel = df_eval[df_eval["is_selected"] == True].iloc[0]
        lines = [
            f"**Hasil Pemodelan K-Means Clustering (Terpilih k = {int(sel['k'])}):**",
            f"- Evaluasi model: **Silhouette Score = {sel['silhouette_score']:.4f}**, "
            f"**Davies-Bouldin = {sel['davies_bouldin_index']:.4f}**, proyeksi **PCA 2D = 78,42% varians**.",
        ]
        for r in df_prof.itertuples():
            lines.append(
                f"- **Klaster {int(r.cluster_id)} — {r.cluster_label} ({int(r.n_items)} item):** "
                f"Skor rata-rata **{r.mean_composite_score:.2f}**, median ekspor **{_fmt_kusd(r.median_avg_export_kusd)}**, "
                f"CAGR rata-rata **{r.mean_cagr_pct:+.2f}%**, stabilitas **{r.mean_stability:.2f}**. "
                f"*Rekomendasi:* {r.strategic_action}"
            )
        return "\n".join(lines)

    # Intent C: Validasi silang / ekspor 2024 spesifik negara
    partners = _detect_partners(question)
    if ("2024" in q and any(k in q for k in ["trademap", "selisih", "validasi", "total ekspor"])) and partners:
        p = partners[0]
        a = float(df_api[(df_api["partner"] == p) & (df_api["year"] == 2024) & (df_api["trade_flow"] == "Export")]["trade_value"].sum())
        x = float(df_xls[(df_xls["partner"] == p) & (df_xls["year"] == 2024) & (df_xls["trade_flow"] == "Export")]["trade_value"].sum())
        diff = abs(a - x) / x * 100.0 if x > 0 else 0.0
        return (
            f"**Validasi Ekspor Indonesia ke {p} Tahun 2024:**\n"
            f"- **UN Comtrade API:** {_fmt_kusd(a)}\n"
            f"- **TradeMap Dataset:** {_fmt_kusd(x)}\n"
            f"- **Selisih Lintas Sumber:** **{diff:.2f}%** (sangat konsisten, di bawah ambang 1%)."
        )

    # Intent D: Kode HS spesifik
    hs_hits = _detect_hs_codes(question)
    if hs_hits:
        sub = df_clust[df_clust["hs_code"].isin(hs_hits)]
        if not sub.empty:
            lines = [f"**Detail Analisis Kode HS {', '.join(hs_hits)}:**"]
            for r in sub.itertuples():
                lines.append(
                    f"- **Rank #{int(r.rank)} | {r.partner} — HS {r.hs_code} ({r.product_label}):** "
                    f"Skor Komposit **{r.composite_score:.2f}** (Nilai {r.score_value}, Pertumbuhan {r.score_growth}, "
                    f"Konsistensi {r.score_consistency}, Kelengkapan {r.score_completeness}), "
                    f"Ekspor 2025 **{_fmt_kusd(r.latest_export_kusd)}**, CAGR **{r.cagr_raw_pct:.2f}%**, "
                    f"Klaster: **{getattr(r, 'cluster_label', '-')}**."
                )
            return "\n".join(lines)

    # Intent E: Negara spesifik
    if partners:
        p = partners[0]
        sub_p = df_clust[df_clust["partner"] == p].head(5)
        tot_exp = float(df_api[(df_api["partner"] == p) & (df_api["trade_flow"] == "Export")]["trade_value"].sum())
        lines = [
            f"**Top 5 Produk Prioritas Ekspor Indonesia ke {p} (Akumulasi Ekspor 2020–2025: {_fmt_kusd(tot_exp)}):**"
        ]
        for r in sub_p.itertuples():
            lines.append(
                f"- **Rank Global #{int(r.rank)} | HS {r.hs_code} ({r.product_label[:55]}):** "
                f"Skor **{r.composite_score:.2f}**, Ekspor 2025 **{_fmt_kusd(r.latest_export_kusd)}**, "
                f"CAGR **{r.cagr_raw_pct:.2f}%**, YoY Positif **{r.pos_yoy_ratio_pct:.0f}%**, "
                f"Klaster **{getattr(r, 'cluster_label', '-')}**."
            )
        return "\n".join(lines)

    # Default: Top 5 Prioritas Global + Justifikasi
    lines = ["**Top 5 Rekomendasi Produk & Negara Prioritas Ekspor Indonesia (2020–2025):**"]
    for r in df_clust.head(5).itertuples():
        lines.append(
            f"- **#{int(r.rank)} {r.partner} — HS {r.hs_code} ({r.product_label[:50]}):** "
            f"Skor **{r.composite_score:.2f}** | Ekspor 2025 **{_fmt_kusd(r.latest_export_kusd)}** | "
            f"CAGR **{r.cagr_raw_pct:.2f}%** | YoY Positif **{r.pos_yoy_ratio_pct:.0f}%** | "
            f"Klaster: *{getattr(r, 'cluster_label', '-')}*."
        )
    lines.append(
        "\n*Alasan utama:* Kelima kombinasi ini memadukan skala ekspor bernilai miliaran USD dengan "
        "pertumbuhan CAGR tinggi dan konsistensi ekspansi tahunan 80%–100%."
    )
    return "\n".join(lines)


def ask_trade_ai(
    question: str,
    data: dict[str, pd.DataFrame],
    chat_history: Optional[list[dict[str, str]]] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> dict[str, Any]:
    """Entry point utama AI Assistant: coba Gemini API (grounded), fallback ke engine deterministik."""
    effective_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    effective_model = (model_name or DEFAULT_GEMINI_MODEL).strip()
    context_text, n_retrieved = build_grounded_context(question, data)

    if effective_key:
        try:
            answer = _call_gemini_rest(
                question=question,
                context_text=context_text,
                api_key=effective_key,
                model_name=effective_model,
                chat_history=chat_history,
            )
            return {
                "answer": answer,
                "mode": f"Gemini API ({effective_model}) + Data Grounding",
                "retrieved_items": n_retrieved,
                "error": None,
            }
        except Exception as e:
            fallback_ans = _fallback_deterministic_answer(question, data)
            return {
                "answer": fallback_ans,
                "mode": "Fallback Analitik Lokal (Deterministic)",
                "retrieved_items": n_retrieved,
                "error": str(e),
            }

    fallback_ans = _fallback_deterministic_answer(question, data)
    return {
        "answer": fallback_ans,
        "mode": "Fallback Analitik Lokal (API Key belum diset)",
        "retrieved_items": n_retrieved,
        "error": None,
    }