[⬅️ Back to Main AI Program Portfolio](https://github.com/BrandonLee-98/AI-Portfolio-Brandon-Matias)

# 🏙️ ITAI-2277: AI Capstone — *ZipCost* (Non-Mortgage Living Expense Estimator)

**Course:** ITAI-2277 — Artificial Intelligence Capstone (Fall 2026)  
**Institution:** Houston City College (HCC)  
**Team (Group 5):** Brandon Matias, Jonah Joseph, Khadijah Patience, Taki Eddine Boubekri

> **🔗 Quick Links:**  
> * **Production Application Repository:** [BrandonLee-98/living-expense-capstone](https://github.com/BrandonLee-98/living-expense-capstone) *(lean deployment repo containing `app.py`, `living_costs.db`, and `xgboost_cost_model.joblib`)*  
> * **Live Web Application:** [living-expense-capstone.streamlit.app](https://living-expense-capstone.streamlit.app)  
> * **Main AI Program Hub:** [BrandonLee-98/AI-Portfolio-Brandon-Matias](https://github.com/BrandonLee-98/AI-Portfolio-Brandon-Matias)

---

## 📖 Repository Overview

This repository serves as the **complete semester archive and research workspace** for **ITAI-2277: AI Capstone**. It houses all raw and engineered datasets (tracked with DVC), exploratory data analysis (EDA) notebooks, weekly phase documentation, presentation decks, and recorded video demonstrations produced across Phases 01–05.

For the lean, production-ready deployment codebase containing only the runtime artifacts required to host the web application on Streamlit Community Cloud, visit the dedicated **[Final Project Repository (`living-expense-capstone`)](https://github.com/BrandonLee-98/living-expense-capstone)**.

---

## 🎯 Project Summary: *ZipCost*

Traditional real estate portals focus almost exclusively on home listing prices and mortgage payments, overlooking **$900–$1,400+/month** in hyper-local carrying costs that determine true long-term affordability. Across **279 canonical ZIP codes** in **Harris, Fort Bend, and Galveston counties**, crossing a single administrative boundary can trigger steep cost jumps due to coastal windstorm mandates, unincorporated water district taxes, and flood exposure.

**ZipCost** bridges this gap by combining multi-target machine learning, spatial proximity math, and generative AI into an interactive decision-support dashboard:

* **Multi-Factor Expense Modeling:** Simultaneously predicts five recurring monthly or annualized non-mortgage expenses—**Groceries & Food** (scaled across 4 USDA tiers), **Electricity**, **Water**, **Natural Gas**, and optional **Subdivision/HOA Dues**—plus statutory **$125/mo TWIA coastal windstorm surcharges**.
* **Spatial Arbitrage Engine:** Uses Haversine Great-Circle distance math to scan neighboring ZIP codes and identify lower-cost alternatives just miles away outside Municipal Utility District (MUD) tax zones or TWIA boundaries.
* **5-Year Cost & Risk Outlook:** Models multi-year expense growth under Conservative, Baseline, and Stress Test inflation scenarios (adjusted for local 5-year population growth) alongside FEMA NFIP historical flood claims, 100-year floodplain exposure, and local utility grid tariffs.
* **AI Executive PDF Briefings:** Synthesizes verified model outputs and arbitrage savings into a plain-English 3-sentence briefing via OpenAI (`gpt-4o-mini`) with strict zero-hallucination guardrails, exported via ReportLab.

---

## 📊 Data Sources & Modeling Pipeline

1. **Authoritative Data Ingestion:** Consolidated 7 public/regulatory datasets across 279 tri-county ZIP codes (224 Harris, 31 Fort Bend, 24 Galveston): HUD-USPS ZIP Crosswalk, USDA Food Plans & BLS Houston Food CPI, EIA & CenterPoint/TNMP utility delivery tariffs, TCEQ MUD boundaries, TDI/TWIA coastal schedules, FEMA NFIP flood claims/100-year floodplain GIS layers, and U.S. Census ACS 5-year population growth.
2. **Feature Store & Preprocessing:** Standardized 5-digit zero-padded ZIP keys (`str.zfill(5)`), verified zero nulls across 29 columns, pruned zero-variance constants, and built a `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`, `remainder='drop'`) exported to Parquet and an indexed SQLite database (`living_costs.db`).
3. **Unsupervised Archetype Segmentation:** Benchmarked $k = 2 \dots 6$ via Elbow (WCSS), Silhouette Score, and Davies-Bouldin Index—selecting **$k = 4$** (`Silhouette = 0.6670`, `Davies-Bouldin = 0.6986`).
4. **Supervised Multi-Target Regression & XAI:** Trained a tuned `MultiOutputRegressor(XGBRegressor)` (`150` estimators, `max_depth=8`, `learning_rate=0.08`, `subsample=1.0`), achieving a cross-validation MAE of **`$0.30/month`** (down from a `$14.50/month` baseline) with full **SHAP** feature attribution analysis.

---

## 🛠️ Tech Stack

* **Language & Data:** Python 3.10+, Pandas, NumPy, SQLite, DVC (Data Version Control)
* **Machine Learning & XAI:** XGBoost (`MultiOutputRegressor`), Scikit-Learn (`ColumnTransformer`, K-Means), SHAP, Joblib
* **Web App, Visualization & GenAI:** Streamlit, Altair, OpenAI API (`gpt-4o-mini`), ReportLab

---

## 📂 Repository Architecture

```text
ITAI-2277-AI-Capstone/
├── .dvc/                       # DVC configuration and remote cache tracking
├── Data/                       # Raw, intermediate, and clustered Parquet/SQLite datasets (.dvc tracked)
├── Demos/                      # Recorded video demonstrations and walkthroughs
├── Documentation/              # Weekly technical PDF documentation across Phases 01–05
├── Notebooks/                  # Exploratory Data Analysis (EDA), clustering validation & model training notebooks
├── Presentations/              # Phase milestone and Final Phase 05 presentation slide decks
├── .dvcignore                  # DVC ignore rules
└── README.md                   # Course hub documentation (this file)
```

> 🚀 **Looking for the production application code (`app.py`, `living_costs.db`, `xgboost_cost_model.joblib`, and `figures/`)?**  
> Head over to the **[Final Project Repository (`living-expense-capstone`)](https://github.com/BrandonLee-98/living-expense-capstone)**.

---

## 🧭 Navigation

* [⬅️ Return to Main AI Program Portfolio (`AI-Portfolio-Brandon-Matias`)](https://github.com/BrandonLee-98/AI-Portfolio-Brandon-Matias)
* [🚀 View Production App Repository (`living-expense-capstone`)](https://github.com/BrandonLee-98/living-expense-capstone)
* [🌐 Launch Live ZipCost Web App](https://living-expense-capstone.streamlit.app)