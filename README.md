# Indonesia International Trade Analytics & AI Assistant

End-to-end data engineering pipeline, quantitative trade scoring, machine learning segmentation, consistency stress-testing, interactive dashboard, and data-grounded AI assistant analyzing Indonesia's bilateral trade performance (**2020–2025**) with five strategic partner countries: **China, Japan, India, USA, and South Korea**.

> **Live Dashboard:** [https://indonesia-trade-analytics.streamlit.app](https://indonesia-trade-analytics.streamlit.app)

---

## Executive Highlights

- **Automated Multi-Source Warehouse:** `4,745` records stored in **Supabase PostgreSQL** combining **UN Comtrade Public API (2020–2025)** (`2,745` rows) and **TradeMap Global Context (2021–2024)** (`2,000` rows) for Indonesia (`reporterCode = 360`) across Top 50 HS-4 commodities per partner.
- **Cross-Source Verification:** 2024 bilateral export reconciliation between TradeMap and UN Comtrade achieves **< 0.8% variance** across all 5 partners (`0.03%` China to `0.78%` USA).
- **Robustness Proven via Stress Testing:** Outlier shock (`+100%` on Rank #11) maintains **Spearman ρ = 1.0000** and **5/5 Top-5 overlap**; dropping 2025 keeps all baseline **Top-3 commodities locked in the Top 3** (`ρ = 0.8708`).
- **Zero-Hallucination AI Assistant:** Grounded **Gemini API (`gemini-3.5-flash-lite`)** chatbot tied directly to database tables with dynamic HS/partner retrieval and a deterministic local fallback—achieving **8/8 PASS** on automated factual, analytical, and anti-hallucination audits.

---

## System Architecture & Methodology

### 1. Automated Data Acquisition & Warehouse (`src/acquire_api.py`, `src/db.py`)
- Automated ingestion from the **UN Comtrade Public API** covering 5 partner countries × 6 years (`2020–2025`) × 2 flows (`Export`, `Import`), merged with processed TradeMap context tables (`partner_world_trade`, `reporter_world_trade`).
- **Idempotent `UPSERT`:** Safe re-runs without duplicate records via composite uniqueness constraints.
- **Observability & Audit Trail:** Every ingestion batch logs status (`SUCCESS`, `SKIPPED`, `FAILED`), row counts, and errors to both Supabase (`acquisition_logs`) and `logs/acquisition.log`.
- **Data Engineering Audit Fix:** Resolved UN Comtrade partner-code discrepancy for India (`356` → `699`) identified through pipeline log auditing.

#### Cross-Source Export Reconciliation (2024)
| Partner | TradeMap 2024 ($B) | UN Comtrade 2024 ($B) | Variance (%) |
| :--- | :---: | :---: | :---: |
| China | 54.13 | 54.14 | 0.03% |
| India | 16.28 | 16.32 | 0.26% |
| Japan | 16.05 | 16.06 | 0.08% |
| South Korea | 7.88 | 7.89 | 0.20% |
| USA | 15.35 | 15.47 | 0.78% |

---

### 2. Export Potential Scoring (`src/scoring.py`)
Evaluates **243 active product–partner pairs** on a `0–100` composite score using four weighted dimensions:
- **Export Value Scale (`35%`):** Min-Max normalized `log1p(avg_export_2020_2025)` so mega-commodities do not compress mid-sized growth sectors.
- **Growth Momentum (`30%`):** Min-Max normalized CAGR clipped to `[-50%, +100%]` to control small-base percentage distortion.
- **Growth Consistency (`20%`):** `0.6 × Positive YoY Ratio + 0.4 × 1/(1 + CV)`.
- **Data Completeness (`15%`):** Proportion of active export years across the `2020–2025` window.

Enriched with 2024 partner world import volume (`partner_world_trade`) to derive Indonesia's bilateral market share.

#### Top 5 Priority Export Opportunities (Baseline 2020–2025)
| Rank | Partner | HS-4 | Commodity | Composite Score | 2025 Export | CAGR (Raw) | ML Segment |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | China | `7501` | Nickel mattes & oxide sinters | **90.34** | $7.20B | +119.31% | High-Growth Rising Stars |
| **2** | China | `1516` | Animal/vegetable fats & oils | **90.04** | $1.63B | +88.21% | High-Growth Rising Stars |
| **3** | USA | `8543` | Electrical machines & apparatus | **88.44** | $1.01B | +96.05% | High-Growth Rising Stars |
| **4** | China | `2603` | Copper ores & concentrates | **82.32** | $3.06B | +34.46% | High-Growth Rising Stars |
| **5** | China | `7202` | Ferro-alloys | **82.31** | $15.81B | +28.31% | Core Backbone / Cash Cows |

---

### 3. Machine Learning Segmentation (`src/modeling.py`)
- Built with `scikit-learn` (`SimpleImputer` → `StandardScaler` → `KMeans`) evaluated across `k = 2..6` via Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, and Elbow inertia.
- Selected **`k = 3`** (`Silhouette = 0.3665`, `Davies-Bouldin = 1.1012`, PCA 2D explaining **`78.42%`** total variance):
  - **Cluster 0 — High-Growth Rising Stars (`42` items):** Mean CAGR `+50.15%`, YoY positive `71.9%`, median export `$16.1M/yr`. *Policy focus: aggressive market expansion & supply-chain scaling.*
  - **Cluster 1 — Core Backbone / Cash Cows (`157` items):** Median export `$166.1M/yr`, mean CAGR `+6.29%`, highest stability (`0.79`). *Policy focus: trade defense, tariff protection, and long-term buyer retention.*
  - **Cluster 2 — Contraction & Volatility Watch (`44` items):** Mean CAGR `-29.48%`, YoY positive `23.2%`, median export `$2.4M/yr`. *Policy focus: bottleneck diagnostics, value-added downstreaming, or market diversification.*

---

### 4. Consistency & Stress Testing (`src/sensitivity.py`)
Benchmarks model stability across **6 perturbation scenarios** using Spearman's rank correlation (ρ), Kendall's τ, and Top-5 / Top-10 overlap:
- **Outlier Shock `+100%` (`S2_SHOCK_PLUS100`):** `ρ = 1.0000`, Top-5 overlap `5/5`. Doubling 2025 exports for target Rank #11 (`India HS 1804`) shifts only itself (`#11 → #7`) without distorting global rankings.
- **Temporal Window Cut (`S1_DROP_2025`, 2020–2024 only):** `ρ = 0.8708`; baseline Top 3 (`China-7501`, `China-1516`, `USA-8543`) remain unchanged in the Top 3.
- **Leave-One-Indicator-Out (`S3A`–`S3D`):** Value Scale (`S3B_DROP_VALUE`, `ρ = 0.8175`, Top-10 `5/10`) is the primary structural anchor differentiating strategic scale from small-base niches, while Growth (`S3A_DROP_GROWTH`) separates rapid-expansion winners from mature cash cows.

---

### 5. Interactive 6-Tab Dashboard (`app.py`)
Connected live to **Supabase PostgreSQL** with `@st.cache_data` caching and automatic fallback to local CSV snapshots in `data/processed/`:
1. **Overview & Trade Flow:** Aggregate KPIs (Export, Import, Trade Balance), 2020–2025 partner trajectories, trade balance comparisons, and 2024 cross-source reconciliation.
2. **Export Potential & What-If Simulator:** Real-time indicator weight sliders invoking `compute_export_scores`, log-scale vs. CAGR scatter matrix, CSV download, and per-HS trend drill-down.
3. **ML Clustering (K-Means):** Strategic segment cards, interactive 2D PCA map, `k = 2..6` diagnostic charts, and cluster member explorer.
4. **Sensitivity & Stress Test:** Stability benchmarks and Top-20 rank-shift breakdown per scenario.
5. **Pipeline Audit:** `5 partners × 6 years` data coverage heatmap, live `acquisition_logs` monitor, and local log viewer.
6. **AI Trade Analyst:** Data-grounded Q&A chatbot with 1-click executive prompts and embedded automated evaluation audit table.

---

### 6. Data-Grounded AI Trade Analyst & Evaluation (`src/ai_assistant.py`, `src/eval_ai.py`)
- **RAG / Grounding Pattern:** Injects aggregated facts from `export_clusters`, `cluster_profiles`, `sensitivity_summary`, and `trade_data` alongside dynamic retrieval triggered by HS-4 codes, partner aliases, and commodity keywords.
- **LLM & Resilience:** Powered by **Google Gemini API (`gemini-3.5-flash-lite`, `temperature = 0.1`)**, with an automatic **deterministic local analytical fallback** if no API key is configured or rate limits occur.
- **Automated Accuracy & Guardrail Audit (`python -m src.eval_ai`):** Verified against Python ground-truth calculations across **8 test cases** (**8/8 PASS**):

| Test ID | Category | Active Mode | Checks | Status |
| :--- | :--- | :--- | :---: | :---: |
| `T1_RANK1_FACTUAL` | Factual Ranking | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 4/4 | **PASS** |
| `T2_PARTNER_USA` | Partner Filter | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 3/3 | **PASS** |
| `T3_RECONCILE_2024` | Cross-Source Validation | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 2/2 | **PASS** |
| `T4_CLUSTERING` | ML Interpretation | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 3/3 | **PASS** |
| `T5_STRESS_SHOCK` | Outlier Stress Test | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 3/3 | **PASS** |
| `T6_MOST_SENSITIVE` | Indicator Sensitivity | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 2/2 | **PASS** |
| `T7_TRAP_OOS_COUNTRY` | Anti-Hallucination (Germany) | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 1/1 | **PASS** |
| `T8_TRAP_FORECAST` | Anti-Hallucination (2027 Forecast) | Gemini API (`gemini-3.5-flash-lite`) + Grounding | 2/2 | **PASS** |

---

## Project Structure

```text
indonesia-trade-analytics/
├── app.py                        # 6-tab interactive Streamlit dashboard
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template (no secrets)
├── sql/
│   └── schema.sql                # PostgreSQL schema definitions
├── src/
│   ├── db.py                     # SQLAlchemy connection & structured logger
│   ├── acquire_api.py            # Automated UN Comtrade API ingestion (2020-2025)
│   ├── scoring.py                # 4-indicator export potential scoring engine
│   ├── modeling.py               # K-Means clustering, PCA, & evaluation
│   ├── sensitivity.py            # 6-scenario stress test & rank correlation
│   ├── ai_assistant.py           # Grounded Gemini chatbot + deterministic fallback
│   └── eval_ai.py                # Automated AI vs ground-truth evaluation suite
├── data/
│   └── processed/                # Exported CSV snapshots (pipeline outputs & fallback)
└── logs/
    └── acquisition.log           # Execution audit trail
```

---

## Setup & Execution

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/jeraamii/indonesia-trade-analytics.git](https://github.com/jeraamii/indonesia-trade-analytics.git)
cd indonesia-trade-analytics
python -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and populate your credentials:
```env
DATABASE_URL=postgresql://user:password@host:port/dbname
GEMINI_API_KEY=your_google_ai_studio_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```
> **Graceful Fallback:** If `DATABASE_URL` or `GEMINI_API_KEY` is not set, the app automatically operates using local CSV snapshots in `data/processed/` and the deterministic local analytical engine.

### 3. Run the End-to-End Pipeline
```bash
# Step 1 (Task 1): Automated UN Comtrade API ingestion
python -m src.acquire_api

# Step 2 (Task 2): Scoring, K-Means clustering, & sensitivity stress testing
python -m src.scoring
python -m src.modeling
python -m src.sensitivity

# Step 3 (Task 4): Automated AI evaluation audit (generates Tab 6 audit table)
python -m src.eval_ai

# Step 4 (Task 3): Launch interactive dashboard
streamlit run app.py
```

---

## Deployment (Streamlit Community Cloud)
1. Connect `jeraamii/indonesia-trade-analytics` on Streamlit Community Cloud with `app.py` as the entry point.
2. Add `DATABASE_URL`, `GEMINI_API_KEY`, and `GEMINI_MODEL = "gemini-3.5-flash-lite"` under **App Settings → Secrets**.

---

- **Deklarasi Etika & Log Penggunaan AI:** [`AI_USAGE_LOG.md`](./AI_USAGE_LOG.md)

---

## Author
**Michael Yeremia** — [Portfolio](https://jeraamii.github.io/) | [GitHub](https://github.com/jeraamii)