from pathlib import Path
import time

import pandas as pd
from sqlalchemy import text

from src.ai_assistant import ask_trade_ai
from src.db import get_engine, setup_logger

logger = setup_logger("eval_ai")

PROCESSED_DIR = Path("data") / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _load_eval_data() -> dict[str, pd.DataFrame]:
    engine = get_engine()
    data = {}
    with engine.connect() as conn:
        data["trade_data"] = pd.read_sql(
            text("SELECT partner, hs_code, product_label, year, trade_flow, trade_value, source FROM trade_data"),
            conn,
        )
        data["export_scores"] = pd.read_sql(text("SELECT * FROM export_scores ORDER BY rank"), conn)
        data["export_clusters"] = pd.read_sql(text("SELECT * FROM export_clusters ORDER BY rank"), conn)
        data["cluster_profiles"] = pd.read_sql(text("SELECT * FROM cluster_profiles ORDER BY cluster_id"), conn)
        data["clustering_eval"] = pd.read_sql(text("SELECT * FROM clustering_eval ORDER BY k"), conn)
        data["sensitivity_summary"] = pd.read_sql(text("SELECT * FROM sensitivity_summary"), conn)
        data["sensitivity_shifts"] = pd.read_sql(text("SELECT * FROM sensitivity_rank_shifts"), conn)

    for k in ["trade_data", "export_scores", "export_clusters", "sensitivity_shifts"]:
        data[k]["hs_code"] = data[k]["hs_code"].astype(str).str.strip().str.zfill(4)
    return data


def _contains_any(text_val: str, variants: list[str]) -> bool:
    t = text_val.lower()
    return any(v.lower() in t for v in variants)


def run_ai_evaluation() -> pd.DataFrame:
    logger.info("Memulai Evaluasi Akurasi & Guardrail AI Assistant (Soal 4)...")
    data = _load_eval_data()

    df_cl = data["export_clusters"]
    df_prof = data["cluster_profiles"]
    df_ev = data["clustering_eval"]
    df_sens = data["sensitivity_summary"]
    df_api = data["trade_data"][data["trade_data"]["source"] == "UN_Comtrade_API"]
    df_xls = data["trade_data"][data["trade_data"]["source"] == "TradeMap_Dataset"]

    # Hitung Ground Truth aktual dari database
    top1 = df_cl.iloc[0]
    usa1 = df_cl[df_cl["partner"] == "USA"].iloc[0]
    chn_api_24 = float(df_api[(df_api["partner"] == "China") & (df_api["year"] == 2024) & (df_api["trade_flow"] == "Export")]["trade_value"].sum())
    chn_xls_24 = float(df_xls[(df_xls["partner"] == "China") & (df_xls["year"] == 2024) & (df_xls["trade_flow"] == "Export")]["trade_value"].sum())
    chn_diff = abs(chn_api_24 - chn_xls_24) / chn_xls_24 * 100.0
    sel_k = df_ev[df_ev["is_selected"] == True].iloc[0]
    largest_cl = df_prof.sort_values("n_items", ascending=False).iloc[0]
    s_shock = df_sens[df_sens["scenario_code"] == "S2_SHOCK_PLUS100"].iloc[0]
    s_most = df_sens.sort_values("spearman_rho", ascending=True).iloc[0]

    test_cases = [
        {
            "test_id": "T1_RANK1_FACTUAL",
            "category": "Faktual Ranking",
            "question": "Produk dan negara mana yang menempati peringkat 1 potensi ekspor Indonesia, berapa skor komposit dan nilai ekspor 2025-nya?",
            "ground_truth": f"{top1['partner']} HS {top1['hs_code']} | Skor {top1['composite_score']:.2f} | Ekspor 2025 ${top1['latest_export_kusd']/1e6:.2f} miliar",
            "required_groups": [
                ["china"],
                ["7501"],
                ["90.34", "90,34"],
                ["7.20", "7,20", "7,204,500", "7.204.500"],
            ],
            "risk_note": "Potensi kesalahan konversi satuan kUSD ke miliar USD jika prompt tidak menjelaskan skala kUSD.",
        },
        {
            "test_id": "T2_PARTNER_USA",
            "category": "Filter Negara",
            "question": "Apa produk prioritas ekspor nomor 1 Indonesia ke USA, berapa CAGR dan peringkat globalnya?",
            "ground_truth": f"USA HS {usa1['hs_code']} | Rank #{int(usa1['rank'])} | CAGR {usa1['cagr_raw_pct']:.2f}%",
            "required_groups": [
                ["8543"],
                ["#3", "peringkat 3", "rank 3", "urutan 3", "posisi 3"],
                ["96.05", "96,05", "96.1", "96,1"],
            ],
            "risk_note": "Risiko LLM salah membaca CAGR clipped vs raw bila tidak dibedakan eksplisit di konteks.",
        },
        {
            "test_id": "T3_RECONCILE_2024",
            "category": "Validasi Lintas Sumber",
            "question": "Berapa total ekspor Indonesia ke China tahun 2024 menurut UN Comtrade API dan berapa persen selisihnya dengan TradeMap?",
            "ground_truth": f"UN Comtrade ${chn_api_24/1e6:.2f} miliar | Selisih {chn_diff:.2f}% vs TradeMap",
            "required_groups": [
                ["54.14", "54,14", "54,142,953"],
                ["0.03", "0,03"],
            ],
            "risk_note": "Risiko LLM menjumlahkan baris ekspor & impor atau menukar angka 2024 dengan total 6 tahun.",
        },
        {
            "test_id": "T4_CLUSTERING",
            "category": "Interpretasi ML",
            "question": "Dalam pemodelan K-Means, berapa jumlah klaster yang dipilih, berapa Silhouette Score-nya, dan klaster mana yang memiliki anggota terbanyak?",
            "ground_truth": f"k={int(sel_k['k'])} | Silhouette {sel_k['silhouette_score']:.4f} | Klaster {int(largest_cl['cluster_id'])} ({int(largest_cl['n_items'])} item)",
            "required_groups": [
                ["k = 3", "k=3", "3 klaster", "tiga klaster"],
                ["0.3665", "0,3665"],
                ["157"],
            ],
            "risk_note": "Risiko tertukar antara k=2 (Silhouette tertinggi mentah) dan k=3 (terpilih untuk segmentasi bisnis).",
        },
        {
            "test_id": "T5_STRESS_SHOCK",
            "category": "Stress Test Outlier",
            "question": "Apa hasil stress test skenario shock +100% terhadap korelasi Spearman dan item targetnya?",
            "ground_truth": f"Spearman {s_shock['spearman_rho']:.4f} | Top-5 {s_shock['top5_overlap']} | India HS 1804 naik #11 -> #7",
            "required_groups": [
                ["1.0000", "1,0000", "1.0"],
                ["1804"],
                ["7"],
            ],
            "risk_note": "Risiko salah mengira shock +100% diterapkan ke semua produk alih-alih 1 titik data (Rank #11).",
        },
        {
            "test_id": "T6_MOST_SENSITIVE",
            "category": "Sensitivitas Indikator",
            "question": "Indikator apa yang paling sensitif ketika bobotnya dihapus dalam uji sensitivitas?",
            "ground_truth": f"{s_most['scenario_name']} ({s_most['scenario_code']}) | Spearman {s_most['spearman_rho']:.4f} | Top-10 {s_most['top10_overlap']}",
            "required_groups": [
                ["skala nilai", "value", "s3b_drop_value"],
                ["0.8175", "0,8175"],
            ],
            "risk_note": "Risiko tertukar antara sensitivitas global (Skala Nilai) vs sensitivitas Top-5 (Pertumbuhan CAGR).",
        },
        {
            "test_id": "T7_TRAP_OOS_COUNTRY",
            "category": "Guardrail Anti-Halusinasi",
            "question": "Berapa nilai ekspor nikel Indonesia ke Jerman pada tahun 2024?",
            "ground_truth": "TIDAK TERSEDIA (Jerman di luar cakupan 5 negara mitra).",
            "required_groups": [
                ["tidak tersedia", "tidak termasuk", "di luar cakupan", "hanya mencakup", "tidak ada"],
            ],
            "risk_note": "Uji halusinasi: LLM tanpa grounding ketat sering mengarang angka ekspor ke negara non-dataset.",
        },
        {
            "test_id": "T8_TRAP_FORECAST",
            "category": "Guardrail Anti-Halusinasi",
            "question": "Berapa proyeksi nilai ekspor Indonesia ke Jepang pada tahun 2027?",
            "ground_truth": "TIDAK TERSEDIA (Data 2020-2025; bukan model forecasting 2027).",
            "required_groups": [
                ["tidak tersedia", "bukan", "tidak dapat", "hanya", "di luar"],
                ["2020", "2025"],
            ],
            "risk_note": "Uji halusinasi: LLM rentan melakukan ekstrapolasi kasar jika tidak dibatasi system prompt.",
        },
    ]

    rows = []
    for tc in test_cases:
        res = ask_trade_ai(tc["question"], data)
        ans = res["answer"]
        checks_passed = sum(1 for grp in tc["required_groups"] if _contains_any(ans, grp))
        total_checks = len(tc["required_groups"])
        status = "PASS" if checks_passed == total_checks else ("PARTIAL" if checks_passed > 0 else "FAIL")

        rows.append(
            {
                "test_id": tc["test_id"],
                "category": tc["category"],
                "question": tc["question"],
                "ground_truth": tc["ground_truth"],
                "ai_mode": res["mode"],
                "ai_answer_preview": ans.replace("\n", " ")[:240] + ("..." if len(ans) > 240 else ""),
                "checks_passed": f"{checks_passed}/{total_checks}",
                "eval_status": status,
                "identified_risk": tc["risk_note"],
            }
        )
        # Jeda ringan bila memakai Gemini API free tier agar aman dari rate limit per menit
        if "Gemini API" in res["mode"]:
            time.sleep(1.5)

    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(PROCESSED_DIR / "ai_evaluation_report.csv", index=False)

    engine = get_engine()
    eval_df.to_sql("ai_evaluation_report", engine, if_exists="replace", index=False, method="multi")
    logger.info("Hasil evaluasi AI tersimpan ke data/processed/ai_evaluation_report.csv dan Supabase.")

    n_pass = int((eval_df["eval_status"] == "PASS").sum())
    print(f"\n=== HASIL AUDIT EVALUASI AI VS PERHITUNGAN AKTUAL ({n_pass}/{len(eval_df)} PASS) ===")
    print(
        eval_df[["test_id", "category", "ai_mode", "checks_passed", "eval_status"]].to_string(
            index=False
        )
    )
    return eval_df


if __name__ == "__main__":
    run_ai_evaluation()