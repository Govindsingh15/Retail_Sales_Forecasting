# Retail Sales Forecasting (M5 Dataset)

An end-to-end machine learning pipeline and interactive Streamlit dashboard for forecasting daily retail unit sales across stores, categories, departments, and individual SKUs using the M5 Forecasting dataset.

---

## 1. Project Overview & Problem Statement

Retailers face high operational costs from both overstocking (holding costs, spoilage) and understocking (lost sales, poor customer experience). Accurate item-level demand forecasting across multiple stores and product categories is challenging due to intermittent sales, weekly seasonality, promotional/SNAP effects, calendar events, and price changes.

This project builds a leakage-free, memory-efficient forecasting pipeline on the M5 dataset—processing over 46 million historical item-day records—and deploys the winning `XGBRegressor` model in an interactive Streamlit web application for 7-day and 28-day demand forecasting.

---

## 2. Objectives & Key Features

### Objectives
- Perform exploratory data analysis (EDA) across stores, states, categories, prices, and calendar events.
- Build a low-memory, leakage-free preprocessing and feature engineering pipeline using Apache Parquet.
- Train and benchmark ML models against a seasonal baseline on a strict chronological 28-day holdout split.
- Deliver an interactive dashboard for business stakeholders to explore historical trends and generate SKU/store-level forecasts.

### Key Features
- **Leakage-Free Pipeline:** Strict chronological split (`d_num` 1521–1857 fit, 1858–1885 early stopping, 1886–1913 external validation), 1-day shifted rolling features, and training-only categorical encoding.
- **32 Engineered Features:** Sales lags (`1`, `7`, `28`), shifted rolling means (`7`, `28`), calendar/date attributes, SNAP indicators, event flags, price dynamics, and encoded hierarchy IDs.
- **Interactive Streamlit Dashboard:**
  - KPI overview and store/category/department/product filters.
  - Historical sales trends with rolling averages and seasonality views.
  - Live 7-day and 28-day forecasts with actual vs. predicted Plotly charts.
  - Model comparison metrics, feature importances, and CSV forecast export.

---

## 3. Dataset Description & Source

- **Source:** [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart unit sales dataset).
- **Scope:** 30,490 unique item-store time series across **10 stores** in **3 US states** (`CA`, `TX`, `WI`), spanning **3 categories** (`FOODS`, `HOBBIES`, `HOUSEHOLD`) and **7 departments**, covering `2011-01-29` to `2016-04-24` (`d_1`–`d_1913`).

| File | Location | Description |
|---|---|---|
| `calendar.csv` | `data/raw/` | Dates, `wm_yr_wk`, weekday, SNAP flags, and special events (1,969 rows) |
| `sell_prices.csv` | `data/raw/` | Weekly item sell prices per store (6,841,121 rows) |
| `sales_train_validation.csv` | `data/raw/` | Daily unit sales for 30,490 series across `d_1`–`d_1913` |
| `sales_train_evaluation.csv` | `data/raw/` | Extended evaluation file (`d_1`–`d_1941`, excluded from training to prevent leakage) |
| `m5_sales_cleaned.parquet` | `data/processed/` | Cleaned long-format dataset (46,027,957 rows × 25 columns) |
| `train_features.parquet` | `data/processed/` | Engineered training set (`d_num` 29–1885; 44,320,517 rows × 38 columns) |
| `val_features.parquet` | `data/processed/` | Engineered 28-day holdout set (`d_num` 1886–1913; 853,720 rows × 38 columns) |

---

## 4. Technologies & ML Algorithms Used

| Category | Tools / Algorithms |
|---|---|
| **Language** | Python |
| **Data Processing** | Pandas, NumPy, PyArrow (Parquet) |
| **Machine Learning** | XGBoost (`XGBRegressor`), Scikit-learn (`RandomForestRegressor`), `Naive_Lag_7` baseline |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Web Application** | Streamlit |
| **Serialization & Notebooks** | Joblib, Jupyter |

---

## 5. Project Folder Structure

```text
Retail_Sales_Forecasting/
├── app/
│   └── main.py                              # Streamlit forecasting dashboard
├── data/
│   ├── raw/                                 # Raw M5 CSV files
│   └── processed/                           # Cleaned & feature-engineered Parquet files
├── models/
│   ├── best_model.joblib                    # Saved winning XGBRegressor bundle (0.36 MB)
│   └── model_metadata.json                  # Feature list, encoders, splits, and metrics
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb   # Executed EDA notebook
├── outputs/
│   ├── dataset_summary.txt
│   ├── preprocessing_report.txt
│   ├── feature_engineering_report.txt
│   ├── training_evaluation_report.txt
│   ├── model_comparison.csv
│   ├── model_comparison_plot.png
│   ├── validation_daily_forecast.csv
│   ├── eda_01_sales_trends.png ... eda_05_sell_prices_analysis.png
│   └── submission_checklist.md
├── src/
│   ├── data_inspection.py                   # Raw CSV inspection & summary
│   ├── data_preprocessing.py                # Streaming wide-to-long cleaning & Parquet export
│   ├── feature_engineering.py               # Lag, rolling, calendar & price feature generation
│   └── train_model.py                       # Model training, evaluation & artifact export
├── requirements.txt
└── README.md
```

---

## 6. Installation & Setup

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1
   # Linux / macOS
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare data (if starting from raw M5 CSVs):**
   Place the M5 CSV files in `data/raw/`, then run the pipeline in order:
   ```bash
   python src/data_inspection.py
   python src/data_preprocessing.py
   python src/feature_engineering.py
   python src/train_model.py
   ```

---

## 7. Running the Streamlit Application

Launch the interactive dashboard from the project root:

```bash
streamlit run app/main.py
```

---

## 8. Model Evaluation Metrics

All models were evaluated on the full 28-day external validation holdout (`d_num` 1886–1913, **853,720 item-day rows** across all 10 stores). Negative predictions are clipped to `0`.

### Item-Day Validation Performance

| Model | Candidate | MAE | RMSE | WAPE (%) | Train Time (s) | Model Size |
|---|---|---|---|---|---|---|
| `Naive_Lag_7` (Baseline) | No | 1.2054 | 2.6601 | 86.94% | 0.0 | — |
| `RandomForestRegressor` | Yes | 0.9783 | 1.9406 | 70.56% | 59.3 | — |
| **`XGBRegressor` (Selected)** | **Yes** | **0.9712** | **1.9242** | **70.05%** | **9.0** | **0.36 MB** |

### Daily Aggregate Performance (`XGBRegressor`)
- **Daily Aggregate MAE:** `1,376.12`
- **Daily Aggregate RMSE:** `1,741.56`
- **Daily Aggregate WAPE:** `3.26%`

### Top Feature Importances (`XGBRegressor`)
1. `sales_rolling_mean_7` (`0.4395`)
2. `sales_rolling_mean_28` (`0.2487`)
3. `sales_lag_1` (`0.0581`)
4. `sales_lag_7` (`0.0319`)
5. `sales_lag_28` (`0.0282`)

---

## 9. Dashboard Screenshots & Visual Outputs

Generated EDA and model evaluation plots are stored in `outputs/`:
- `outputs/model_comparison_plot.png`
- `outputs/eda_01_sales_trends.png` through `outputs/eda_05_sell_prices_analysis.png`

> **Dashboard Screenshots:** Add captured screenshots of the running Streamlit app (`streamlit run app/main.py`) here prior to final submission (e.g., Sales Overview, Forecast Explorer, and Model Performance tabs).

---

## 10. Future Scope & Conclusion

### Future Scope
- Benchmark additional gradient boosting and sequence models (e.g., LightGBM, CatBoost, or temporal neural networks).
- Incorporate hierarchical reconciliation across store, category, and SKU levels.
- Automate hyperparameter tuning and scheduled model retraining on new sales batches.

### Conclusion
The project delivers a complete, reproducible retail demand forecasting system on the M5 dataset. `XGBRegressor` achieved the lowest validation error (`MAE = 0.9712`, `WAPE = 70.05%` at item-day level and `3.26%` WAPE at daily aggregate level) while training in `9.0s` with a `0.36 MB` serialized model footprint, enabling fast interactive forecasting in Streamlit.
