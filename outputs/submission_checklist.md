# IBM AI Project Submission Audit Checklist — Retail Sales Forecasting

**Project Path:** `c:\Users\Govind Singh\Desktop\Retail_Sales_Forecasting`  
**Audit Date:** 2026-12-19  
**Note:** No uploaded IBM AI Project Submission Guidelines PDF/document was found in the workspace; this audit evaluates the 7 requested submission criteria.

---

## Summary Table

| # | Audit Criterion | Status | Key Findings |
|---|---|---|---|
| 1 | Complete Python source code | **COMPLETE** | All 4 pipeline scripts (`src/`), `app/main.py`, and executed EDA notebook (`notebooks/01_exploratory_data_analysis.ipynb`) are present and compile cleanly. |
| 2 | Dataset availability and documentation | **NEEDS IMPROVEMENT** | Raw CSVs (`data/raw/`) and processed parquets (`data/processed/`) plus EDA/preprocessing/feature reports in `outputs/` are present, but `README.md` lacks dataset source, schema, and download instructions. |
| 3 | `requirements.txt` | **NEEDS IMPROVEMENT** | Exists with 10 packages, but is missing `pyarrow` (used in `src/` and `app/main.py`) and has no pinned versions. |
| 4 | Working Streamlit application | **COMPLETE** | `app/main.py` loads `models/best_model.joblib` and `data/processed/val_features.parquet`, passes `AppTest` with 0 exceptions, and renders 4 tabs. |
| 5 | ML model training and evaluation | **COMPLETE** | `XGBRegressor` (best model), `RandomForestRegressor`, and `Naive_Lag_7` evaluated on chronological validation split; artifacts saved in `models/` and `outputs/`. (Minor: stale `outputs/model_evaluation_report.txt` from an earlier RF run remains.) |
| 6 | Project report PDF | **PENDING** | No `.pdf` project report exists in the repository. |
| 7 | GitHub submission readiness | **PENDING** | No `.git` repo initialized inside `Retail_Sales_Forecasting/`, no `.gitignore` (large `venv/`, CSVs, and Parquets exceed GitHub's 100 MB limit), and `README.md` only contains a directory tree. |

---

## Detailed Audit Findings

### 1. Complete Python Source Code — `COMPLETE`
- **Source scripts (`src/`):**
  - `src/data_inspection.py`
  - `src/data_preprocessing.py`
  - `src/feature_engineering.py`
  - `src/train_model.py`
- **Application (`app/`):**
  - `app/main.py` (1,210 lines)
- **Notebooks (`notebooks/`):**
  - `notebooks/01_exploratory_data_analysis.ipynb` (22 cells total; all 12 code cells executed)
- **Verification:** `python -m py_compile` passed with exit code `0` across all 5 `.py` files.

### 2. Dataset Availability and Documentation — `NEEDS IMPROVEMENT`
- **Available locally:**
  - `data/raw/`: `calendar.csv`, `sales_train_validation.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`, `sample_submission.csv`
  - `data/processed/`: `m5_sales_cleaned.parquet`, `train_features.parquet`, `val_features.parquet`
  - `outputs/`: `dataset_summary.txt`, `preprocessing_report.txt`, `feature_engineering_report.txt`, and `eda_01_sales_trends.png` through `eda_05_sell_prices_analysis.png`
- **Gaps:**
  - `README.md` does not document the dataset source (M5 Forecasting - Accuracy), Kaggle download instructions, or column/schema descriptions for users who clone the repository without the large data files.

### 3. `requirements.txt` — `NEEDS IMPROVEMENT`
- **Present:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `streamlit`, `plotly`, `joblib`, `jupyter`.
- **Missing:** `pyarrow` is imported in `src/data_preprocessing.py`, `src/feature_engineering.py`, `src/train_model.py`, and `app/main.py`, but is absent from `requirements.txt`.
- **Reproducibility:** Package versions are unpinned.

### 4. Working Streamlit Application — `COMPLETE`
- **Verification:** `streamlit.testing.v1.AppTest.from_file("app/main.py")` ran with `0` exceptions, loading `models/best_model.joblib`, `models/model_metadata.json`, `outputs/model_comparison.csv`, `outputs/training_evaluation_report.txt`, and `data/processed/val_features.parquet` (1 title, 5 subheaders, 4 tabs).

### 5. ML Model Training and Evaluation — `COMPLETE`
- **Models compared (`outputs/model_comparison.csv`):**
  - `Naive_Lag_7` (baseline): MAE `1.2054`, RMSE `2.6601`, WAPE `86.94%`
  - `RandomForestRegressor`: MAE `0.9783`, RMSE `1.9406`, WAPE `70.56%`
  - `XGBRegressor` (selected winner): MAE `0.9712`, RMSE `1.9242`, WAPE `70.05%`
- **Saved artifacts:** `models/best_model.joblib` (0.36 MB), `models/model_metadata.json`, `outputs/model_comparison.csv`, `outputs/validation_daily_forecast.csv`, `outputs/model_comparison_plot.png`, `outputs/training_evaluation_report.txt`.
- **Minor note:** `outputs/model_evaluation_report.txt` is a leftover from an earlier run where `RandomForestRegressor` was selected; `outputs/training_evaluation_report.txt` and `models/model_metadata.json` are the current outputs.

### 6. Project Report PDF — `PENDING`
- **Missing:** No `.pdf` project report file was found in `Retail_Sales_Forecasting/`.

### 7. GitHub Submission Readiness — `PENDING`
- **Missing `.git` in project root:** `git status` resolves to an unrelated parent repository at `C:\Users\Govind Singh\`. A dedicated Git repository needs to be initialized inside `Retail_Sales_Forecasting/`.
- **Missing `.gitignore`:** `venv/`, `data/raw/*.csv` (up to ~194 MB), and `data/processed/*.parquet` (up to ~324 MB) will exceed GitHub's 100 MB file size limit if committed.
- **Incomplete `README.md`:** Currently 22 lines showing only the folder structure. Needs project overview, dataset instructions, setup/install steps, pipeline execution commands, Streamlit launch command, and model results summary.

---

## Remaining Tasks Before Final Submission

1. **Create the Project Report PDF** covering problem statement, EDA insights, preprocessing & feature engineering, model comparison/evaluation, and Streamlit dashboard screenshots.
2. **Update `requirements.txt`** to add `pyarrow` (and ideally pin versions).
3. **Expand `README.md`** with project overview, dataset download/documentation, setup & run instructions, and evaluation results.
4. **Prepare for GitHub:**
   - Initialize `git init` inside `Retail_Sales_Forecasting/`.
   - Add a `.gitignore` excluding `venv/`, `__pycache__/`, `data/raw/*.csv`, and `data/processed/*.parquet` (or large binaries).
   - Optionally remove stale `outputs/model_evaluation_report.txt` so only the latest `outputs/training_evaluation_report.txt` remains.
   - Commit and push to GitHub.

