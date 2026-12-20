"""Memory-efficient, leakage-free model training and comparison pipeline.

Trains and compares:
  1. RandomForestRegressor
  2. XGBRegressor

using the engineered features in ``data/processed/train_features.parquet`` and
strict chronological validation on ``data/processed/val_features.parquet``
(last 28 days: d_1886..d_1913).

Memory & Leakage Design:
  - Streams ``train_features.parquet`` one row group at a time using PyArrow
    predicate pushdown on ``d_num`` so the full 44.3M-row table is never loaded
    into RAM at once.
  - Uses a recent chronological window (default: 365 days ending at d_1885):
      * Fit window:             d_num in [1521, 1857] (337 days)
      * Inner early-stop split: d_num in [1858, 1885] (28 days, XGBoost only)
      * External validation:    d_num in [1886, 1913] (28 days, untouched)
  - Feeds the exact same stratified chronological fit sample (float32) to both
    models for a fair apples-to-apples comparison.
  - Fits categorical encoders exclusively on training data.
  - Evaluates on all 853,720 validation rows using MAE, RMSE, and WAPE (%).
  - Selects the best model by lowest validation WAPE (tie-breaking on RMSE, MAE).
  - Saves the winning model bundle to ``models/`` and evaluation artifacts to
    ``outputs/``.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import time
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PARQUET = PROCESSED_DIR / "train_features.parquet"
VAL_PARQUET = PROCESSED_DIR / "val_features.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_CSV_PATH = OUTPUTS_DIR / "model_comparison.csv"
DAILY_FORECAST_CSV_PATH = OUTPUTS_DIR / "validation_daily_forecast.csv"
REPORT_PATH = OUTPUTS_DIR / "training_evaluation_report.txt"
PLOT_PATH = OUTPUTS_DIR / "model_comparison_plot.png"

TARGET_COL = "sales"
TIME_COL = "d_num"
CATEGORICAL_COLS = ["dept_id", "cat_id", "store_id", "state_id"]

NUMERIC_FEATURE_COLS = [
    # Lag features
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_28",
    # Rolling mean features (shifted by 1 day during feature engineering)
    "sales_rolling_mean_7",
    "sales_rolling_mean_28",
    # Date / time features
    "wday",
    "day_of_week",
    "day",
    "week_of_year",
    "month",
    "year",
    "day_of_year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    # Calendar / event / SNAP features
    "snap",
    "has_event",
    "has_event_2",
    "is_event_sporting",
    "is_event_cultural",
    "is_event_national",
    "is_event_religious",
    # Price features
    "sell_price",
    "price_missing",
    "price_lag_7",
    "price_change_7",
    "price_rolling_mean_28",
    "price_rel_28",
]

EXCLUDED_COLS = {"id", "item_id", "date", "d_num", "wm_yr_wk", TARGET_COL}
MIN_RECOMMENDED_RAM_GB = 1.0


def format_bytes(num_bytes: float) -> str:
    """Return a human-readable byte size string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def get_memory_info() -> Tuple[int, int]:
    """Return (total_bytes, available_bytes) of physical RAM."""
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return int(stat.ullTotalPhys), int(stat.ullAvailPhys)

    page_size = os.sysconf("SC_PAGE_SIZE")
    total_pages = os.sysconf("SC_PHYS_PAGES")
    avail_pages = os.sysconf("SC_AVPHYS_PAGES")
    return int(page_size * total_pages), int(page_size * avail_pages)


def log_memory(label: str = "") -> Dict[str, float]:
    """Print and return current physical RAM statistics."""
    total_b, avail_b = get_memory_info()
    avail_gb = avail_b / (1024 ** 3)
    total_gb = total_b / (1024 ** 3)
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}System RAM: {avail_gb:.2f} GB available / {total_gb:.2f} GB total",
        flush=True,
    )
    return {"total_gb": total_gb, "avail_gb": avail_gb}


def get_train_d_num_bounds(parquet_path: Path) -> Tuple[int, int]:
    """Scan row-group min/max of d_num without loading full columns."""
    pf = pq.ParquetFile(parquet_path)
    min_d = None
    max_d = None
    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=[TIME_COL])
        rg_min = pc.min(tbl[TIME_COL]).as_py()
        rg_max = pc.max(tbl[TIME_COL]).as_py()
        if rg_min is not None:
            min_d = rg_min if min_d is None else min(min_d, rg_min)
        if rg_max is not None:
            max_d = rg_max if max_d is None else max(max_d, rg_max)
        del tbl
    if min_d is None or max_d is None:
        raise ValueError(f"Could not determine {TIME_COL} bounds from {parquet_path}")
    return int(min_d), int(max_d)


def fit_categorical_encoders(
    parquet_path: Path, categorical_cols: List[str]
) -> Dict[str, Dict[str, int]]:
    """Discover unique categorical values from training parquet only."""
    pf = pq.ParquetFile(parquet_path)
    vocab: Dict[str, set[str]] = {c: set() for c in categorical_cols}
    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=categorical_cols)
        for col in categorical_cols:
            vals = pc.unique(tbl[col]).to_pylist()
            vocab[col].update(v for v in vals if v is not None)
        del tbl
    encoders: Dict[str, Dict[str, int]] = {}
    for col in categorical_cols:
        sorted_vals = sorted(vocab[col])
        encoders[col] = {val: idx for idx, val in enumerate(sorted_vals)}
    return encoders


def table_to_numpy(
    tbl: pa.Table,
    feature_cols: List[str],
    numeric_cols: List[str],
    categorical_cols: List[str],
    encoders: Dict[str, Dict[str, int]],
    include_target: bool = True,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Convert a PyArrow table slice into contiguous float32 feature matrix."""
    n_rows = tbl.num_rows
    n_feats = len(feature_cols)
    X = np.empty((n_rows, n_feats), dtype=np.float32)

    col_idx = 0
    for col in numeric_cols:
        arr = tbl[col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        X[:, col_idx] = arr
        col_idx += 1

    for col in categorical_cols:
        mapping = encoders[col]
        series = tbl[col].to_pandas()
        codes = series.map(mapping).fillna(-1).to_numpy(dtype=np.float32, copy=False)
        X[:, col_idx] = codes
        col_idx += 1

    y = None
    if include_target:
        y = tbl[TARGET_COL].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        if not np.isfinite(y).all():
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y


def stream_split_from_parquet(
    parquet_path: Path,
    fit_start_d: int,
    fit_end_d: int,
    es_start_d: int,
    es_end_d: int,
    max_fit_rows: int,
    max_es_rows: int,
    numeric_cols: List[str],
    categorical_cols: List[str],
    encoders: Dict[str, Dict[str, int]],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """Stream training parquet row-group by row-group into fit & inner-val arrays.

    Returns:
        X_fit, y_fit, X_es, y_es,
        fit_min_d, fit_max_d, es_min_d, es_max_d
    """
    pf = pq.ParquetFile(parquet_path)
    read_cols = numeric_cols + categorical_cols + [TIME_COL, TARGET_COL]
    feature_cols = numeric_cols + [f"{c}_enc" for c in categorical_cols]
    n_rg = pf.num_row_groups

    # First pass: count matching rows per split using only TIME_COL (very fast, tiny RAM)
    total_fit_rows = 0
    total_es_rows = 0
    for rg_idx in range(n_rg):
        d_col = pf.read_row_group(rg_idx, columns=[TIME_COL])[TIME_COL]
        fit_mask = pc.and_(pc.greater_equal(d_col, fit_start_d), pc.less_equal(d_col, fit_end_d))
        es_mask = pc.and_(pc.greater_equal(d_col, es_start_d), pc.less_equal(d_col, es_end_d))
        total_fit_rows += int(pc.sum(fit_mask).as_py() or 0)
        total_es_rows += int(pc.sum(es_mask).as_py() or 0)
        del d_col, fit_mask, es_mask

    fit_keep_prob = min(1.0, max_fit_rows / max(total_fit_rows, 1))
    es_keep_prob = min(1.0, max_es_rows / max(total_es_rows, 1))

    print(
        f"Streaming train pool: {total_fit_rows:,} fit rows "
        f"(sampling ~{fit_keep_prob*100:.2f}% -> <= {max_fit_rows:,}) | "
        f"{total_es_rows:,} inner-val rows "
        f"(sampling ~{es_keep_prob*100:.2f}% -> <= {max_es_rows:,})",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    X_fit_chunks: List[np.ndarray] = []
    y_fit_chunks: List[np.ndarray] = []
    X_es_chunks: List[np.ndarray] = []
    y_es_chunks: List[np.ndarray] = []

    fit_min_d, fit_max_d = fit_end_d, fit_start_d
    es_min_d, es_max_d = es_end_d, es_start_d

    # Slight oversampling factor so we hit close to target, then trim deterministically
    fit_sample_prob = min(1.0, fit_keep_prob * 1.03)
    es_sample_prob = min(1.0, es_keep_prob * 1.03)

    for rg_idx in range(n_rg):
        tbl = pf.read_row_group(rg_idx, columns=read_cols)
        d_col = tbl[TIME_COL]

        # Fit window
        fit_mask = pc.and_(pc.greater_equal(d_col, fit_start_d), pc.less_equal(d_col, fit_end_d))
        fit_tbl = tbl.filter(fit_mask)
        if fit_tbl.num_rows > 0:
            if fit_sample_prob < 1.0:
                keep = rng.random(fit_tbl.num_rows) < fit_sample_prob
                if keep.any():
                    fit_tbl = fit_tbl.filter(pa.array(keep))
                else:
                    fit_tbl = fit_tbl.slice(0, 0)
            if fit_tbl.num_rows > 0:
                fmin = int(pc.min(fit_tbl[TIME_COL]).as_py())
                fmax = int(pc.max(fit_tbl[TIME_COL]).as_py())
                fit_min_d = min(fit_min_d, fmin)
                fit_max_d = max(fit_max_d, fmax)
                X_c, y_c = table_to_numpy(
                    fit_tbl, feature_cols, numeric_cols, categorical_cols, encoders
                )
                X_fit_chunks.append(X_c)
                y_fit_chunks.append(y_c)
        del fit_tbl, fit_mask

        # Inner early-stopping window
        es_mask = pc.and_(pc.greater_equal(d_col, es_start_d), pc.less_equal(d_col, es_end_d))
        es_tbl = tbl.filter(es_mask)
        if es_tbl.num_rows > 0:
            if es_sample_prob < 1.0:
                keep = rng.random(es_tbl.num_rows) < es_sample_prob
                if keep.any():
                    es_tbl = es_tbl.filter(pa.array(keep))
                else:
                    es_tbl = es_tbl.slice(0, 0)
            if es_tbl.num_rows > 0:
                emin = int(pc.min(es_tbl[TIME_COL]).as_py())
                emax = int(pc.max(es_tbl[TIME_COL]).as_py())
                es_min_d = min(es_min_d, emin)
                es_max_d = max(es_max_d, emax)
                X_e, y_e = table_to_numpy(
                    es_tbl, feature_cols, numeric_cols, categorical_cols, encoders
                )
                X_es_chunks.append(X_e)
                y_es_chunks.append(y_e)
        del es_tbl, es_mask, d_col, tbl

        if (rg_idx + 1) % 10 == 0 or (rg_idx + 1) == n_rg:
            print(f"  Processed row groups: {rg_idx + 1}/{n_rg}", flush=True)
            gc.collect()

    X_fit = np.vstack(X_fit_chunks)
    y_fit = np.concatenate(y_fit_chunks)
    del X_fit_chunks, y_fit_chunks
    gc.collect()

    X_es = np.vstack(X_es_chunks)
    y_es = np.concatenate(y_es_chunks)
    del X_es_chunks, y_es_chunks
    gc.collect()

    # Exact cap if slightly oversampled
    if X_fit.shape[0] > max_fit_rows:
        idx = rng.choice(X_fit.shape[0], size=max_fit_rows, replace=False)
        X_fit = np.ascontiguousarray(X_fit[idx])
        y_fit = np.ascontiguousarray(y_fit[idx])
        gc.collect()

    if X_es.shape[0] > max_es_rows:
        idx = rng.choice(X_es.shape[0], size=max_es_rows, replace=False)
        X_es = np.ascontiguousarray(X_es[idx])
        y_es = np.ascontiguousarray(y_es[idx])
        gc.collect()

    return X_fit, y_fit, X_es, y_es, fit_min_d, fit_max_d, es_min_d, es_max_d


def load_validation_set(
    parquet_path: Path,
    numeric_cols: List[str],
    categorical_cols: List[str],
    encoders: Dict[str, Dict[str, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the full chronological validation set (853,720 rows)."""
    feature_cols = numeric_cols + [f"{c}_enc" for c in categorical_cols]
    read_cols = numeric_cols + categorical_cols + [TIME_COL, "date", TARGET_COL]
    if "sales_lag_7" not in read_cols:
        read_cols.append("sales_lag_7")
    tbl = pq.read_table(parquet_path, columns=read_cols)

    d_nums = tbl[TIME_COL].to_numpy(zero_copy_only=False).astype(np.int16)
    dates = tbl["date"].to_pandas().to_numpy()
    lag7_baseline = tbl["sales_lag_7"].to_numpy(zero_copy_only=False).astype(np.float32)

    X_val, y_val = table_to_numpy(
        tbl, feature_cols, numeric_cols, categorical_cols, encoders, include_target=True
    )
    del tbl
    gc.collect()
    return X_val, y_val, d_nums, dates, lag7_baseline


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and WAPE (%) on non-negative daily sales predictions."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    abs_err = np.abs(y_t - y_p)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    total_actual = float(np.sum(np.abs(y_t)))
    wape = float(100.0 * np.sum(abs_err) / total_actual) if total_actual > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "WAPE": wape}


def build_daily_comparison(
    dates: np.ndarray,
    d_nums: np.ndarray,
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Aggregate actual vs predicted daily total sales across all stores/items."""
    df = pd.DataFrame(
        {
            "d_num": d_nums,
            "date": pd.to_datetime(dates),
            "actual_sales": y_true.astype(np.float64),
        }
    )
    for name, preds in predictions.items():
        df[f"pred_{name}"] = preds.astype(np.float64)

    agg_cols = ["actual_sales"] + [f"pred_{name}" for name in predictions]
    daily = (
        df.groupby(["d_num", "date"], as_index=False)[agg_cols]
        .sum()
        .sort_values("d_num")
        .reset_index(drop=True)
    )
    return daily


def save_comparison_plot(
    results_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    feature_cols: List[str],
    best_model_name: str,
    best_model: Any,
    output_path: Path,
) -> None:
    """Create a 2x2 evaluation dashboard plot (MAE/RMSE, WAPE, time, daily sales)."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    fig.suptitle(
        f"M5 Retail Sales Forecasting — Model Evaluation & Comparison (Winner: {best_model_name})",
        fontsize=14,
        fontweight="bold",
    )

    model_rows = results_df[results_df["is_candidate"] == True].copy()  # noqa: E712
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    # Panel 1 (top-left): MAE & RMSE bar chart
    ax = axes[0, 0]
    metrics = ["MAE", "RMSE"]
    x = np.arange(len(metrics))
    width = 0.34
    for i, (_, row) in enumerate(model_rows.iterrows()):
        vals = [row["MAE"], row["RMSE"]]
        bars = ax.bar(
            x + (i - 0.5) * width,
            vals,
            width,
            label=row["model"],
            color=colors[i % len(colors)],
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Error (units)")
    ax.set_title("Validation Error (Item-Day MAE & RMSE)")
    max_bar = float(model_rows[["MAE", "RMSE"]].to_numpy().max())
    ax.set_ylim(0, max_bar * 1.25)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2 (top-right): WAPE (%) bar chart (item-day vs daily aggregate)
    ax = axes[0, 1]
    wape_cols = ["WAPE"]
    wape_labels = ["Item-Day WAPE (%)"]
    if "daily_WAPE" in model_rows.columns:
        wape_cols.append("daily_WAPE")
        wape_labels.append("Daily Agg. WAPE (%)")
    xw = np.arange(len(wape_cols))
    for i, (_, row) in enumerate(model_rows.iterrows()):
        vals = [float(row[c]) for c in wape_cols]
        bars = ax.bar(
            xw + (i - 0.5) * width,
            vals,
            width,
            label=row["model"],
            color=colors[i % len(colors)],
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax.set_xticks(xw)
    ax.set_xticklabels(wape_labels)
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Validation WAPE (%) — Lower is Better")
    max_wape = float(model_rows[wape_cols].to_numpy().max())
    ax.set_ylim(0, max_wape * 1.25)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3 (bottom-left): Training time (s) bar chart
    ax = axes[1, 0]
    names = model_rows["model"].tolist()
    times = model_rows["train_time_sec"].to_numpy(dtype=float)
    bars = ax.bar(names, times, color=colors[: len(names)], width=0.5)
    for bar, t_val in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(times) * 0.02,
            f"{t_val:.1f}s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison")
    ax.set_ylim(0, max(times) * 1.22 if len(times) else 1.0)
    ax.grid(axis="y", alpha=0.3)

    # Panel 4 (bottom-right): Daily aggregate actual vs predicted (28-day validation)
    ax = axes[1, 1]
    ax.plot(
        daily_df["date"],
        daily_df["actual_sales"],
        color="#111111",
        linewidth=2.0,
        label="Actual",
    )
    for i, (_, row) in enumerate(model_rows.iterrows()):
        col = f"pred_{row['model']}"
        if col in daily_df.columns:
            ax.plot(
                daily_df["date"],
                daily_df[col],
                linestyle="--",
                linewidth=1.7,
                color=colors[i % len(colors)],
                label=row["model"],
            )
    ax.set_title("Daily Total Sales (28-Day Validation)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Units Sold")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare RandomForestRegressor and XGBRegressor on M5 sales."
    )
    parser.add_argument(
        "--train-window-days",
        type=int,
        default=365,
        help="Number of most recent training days before validation to sample from (default: 365).",
    )
    parser.add_argument(
        "--inner-val-days",
        type=int,
        default=28,
        help="Trailing days of training window reserved for XGBoost early stopping (default: 28).",
    )
    parser.add_argument(
        "--max-fit-rows",
        type=int,
        default=1_500_000,
        help="Maximum number of fit rows kept in RAM (shared by both models, default: 1,500,000).",
    )
    parser.add_argument(
        "--max-es-rows",
        type=int,
        default=300_000,
        help="Maximum number of inner-validation rows for XGBoost early stopping (default: 300,000).",
    )
    parser.add_argument("--rf-estimators", type=int, default=60)
    parser.add_argument("--rf-max-depth", type=int, default=16)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=20)
    parser.add_argument("--rf-n-jobs", type=int, default=2)
    parser.add_argument("--xgb-estimators", type=int, default=350)
    parser.add_argument("--xgb-max-depth", type=int, default=8)
    parser.add_argument("--xgb-lr", type=float, default=0.05)
    parser.add_argument("--xgb-n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78, flush=True)
    print("M5 RETAIL SALES FORECASTING — MODEL TRAINING & COMPARISON", flush=True)
    print("=" * 78, flush=True)
    ram_start = log_memory("START")

    if not TRAIN_PARQUET.exists() or not VAL_PARQUET.exists():
        raise FileNotFoundError(
            "Processed feature parquet files not found. Run src/feature_engineering.py first."
        )

    # 1. Verify schema and feature list (prevent target/ID/time leakage)
    train_schema = pq.read_schema(TRAIN_PARQUET)
    available_cols = set(train_schema.names)
    numeric_cols = [c for c in NUMERIC_FEATURE_COLS if c in available_cols]
    categorical_cols = [c for c in CATEGORICAL_COLS if c in available_cols]
    feature_cols = numeric_cols + [f"{c}_enc" for c in categorical_cols]

    overlap = EXCLUDED_COLS.intersection(numeric_cols + categorical_cols)
    if overlap:
        raise ValueError(f"Leakage check failed — excluded columns in features: {overlap}")

    print(
        f"Features selected: {len(feature_cols)} "
        f"({len(numeric_cols)} numeric + {len(categorical_cols)} encoded categorical)",
        flush=True,
    )

    # 2. Compute chronological windows
    train_min_d, train_max_d = get_train_d_num_bounds(TRAIN_PARQUET)
    es_end_d = train_max_d
    es_start_d = es_end_d - args.inner_val_days + 1
    fit_end_d = es_start_d - 1
    fit_start_d = max(train_min_d, train_max_d - args.train_window_days + 1)

    if fit_start_d > fit_end_d:
        raise ValueError(
            f"Invalid window: fit_start_d={fit_start_d} > fit_end_d={fit_end_d}. "
            "Increase --train-window-days or reduce --inner-val-days."
        )

    print(
        f"Chronological splits (d_num): "
        f"Fit [{fit_start_d}..{fit_end_d}] | "
        f"Inner ES [{es_start_d}..{es_end_d}]",
        flush=True,
    )

    # 3. Fit categorical encoders ONLY on training data
    print("Fitting categorical encoders from training set only...", flush=True)
    encoders = fit_categorical_encoders(TRAIN_PARQUET, categorical_cols)
    for col, mapping in encoders.items():
        print(f"  {col}: {len(mapping)} categories", flush=True)

    # 4. Stream training & inner early-stopping matrices in float32
    t_load = time.perf_counter()
    (
        X_fit,
        y_fit,
        X_es,
        y_es,
        fit_min_seen,
        fit_max_seen,
        es_min_seen,
        es_max_seen,
    ) = stream_split_from_parquet(
        parquet_path=TRAIN_PARQUET,
        fit_start_d=fit_start_d,
        fit_end_d=fit_end_d,
        es_start_d=es_start_d,
        es_end_d=es_end_d,
        max_fit_rows=args.max_fit_rows,
        max_es_rows=args.max_es_rows,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        encoders=encoders,
        seed=args.seed,
    )
    print(
        f"Loaded X_fit={X_fit.shape} ({format_bytes(X_fit.nbytes)}), "
        f"X_es={X_es.shape} ({format_bytes(X_es.nbytes)}) "
        f"in {time.perf_counter() - t_load:.1f}s",
        flush=True,
    )
    log_memory("POST-TRAIN-LOAD")

    # 5. Load external chronological validation set (untouched during training/ES)
    t_val = time.perf_counter()
    X_val, y_val, val_d_nums, val_dates, lag7_baseline = load_validation_set(
        parquet_path=VAL_PARQUET,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        encoders=encoders,
    )
    val_min_d = int(val_d_nums.min())
    val_max_d = int(val_d_nums.max())
    print(
        f"Loaded X_val={X_val.shape} ({format_bytes(X_val.nbytes)}) | "
        f"d_num [{val_min_d}..{val_max_d}] in {time.perf_counter() - t_val:.1f}s",
        flush=True,
    )

    # Strict chronological leakage assertions
    assert fit_max_seen < es_min_seen, (
        f"Leakage detected: fit_max_d={fit_max_seen} >= es_min_d={es_min_seen}"
    )
    assert es_max_seen < val_min_d, (
        f"Leakage detected: es_max_d={es_max_seen} >= val_min_d={val_min_d}"
    )
    assert fit_max_seen < val_min_d, (
        f"Leakage detected: fit_max_d={fit_max_seen} >= val_min_d={val_min_d}"
    )
    print(
        f"Leakage checks PASSED: fit({fit_min_seen}..{fit_max_seen}) < "
        f"inner_es({es_min_seen}..{es_max_seen}) < val({val_min_d}..{val_max_d})",
        flush=True,
    )

    # Naive baseline for reference (not a candidate for model selection)
    baseline_pred = np.clip(lag7_baseline, 0.0, None)
    baseline_metrics = compute_metrics(y_val, baseline_pred)
    print(
        f"\n[Baseline] Naive sales_lag_7 | "
        f"MAE={baseline_metrics['MAE']:.4f} | "
        f"RMSE={baseline_metrics['RMSE']:.4f} | "
        f"WAPE={baseline_metrics['WAPE']:.2f}%",
        flush=True,
    )

    results: List[Dict[str, Any]] = [
        {
            "model": "Naive_Lag_7",
            "is_candidate": False,
            "MAE": baseline_metrics["MAE"],
            "RMSE": baseline_metrics["RMSE"],
            "WAPE": baseline_metrics["WAPE"],
            "train_time_sec": 0.0,
            "model_size_mb": 0.0,
            "notes": "Reference baseline (previous week same-day sales)",
        }
    ]
    predictions: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, Any] = {}

    # 6. Model 1: RandomForestRegressor
    print("\n" + "-" * 78, flush=True)
    print("Training 1/2: RandomForestRegressor", flush=True)
    print("-" * 78, flush=True)
    rf_model = RandomForestRegressor(
        n_estimators=args.rf_estimators,
        max_depth=args.rf_max_depth,
        min_samples_leaf=args.rf_min_samples_leaf,
        max_features="sqrt",
        n_jobs=args.rf_n_jobs,
        random_state=args.seed,
        verbose=0,
    )
    t_rf = time.perf_counter()
    rf_model.fit(X_fit, y_fit)
    rf_train_time = time.perf_counter() - t_rf

    rf_pred = np.clip(rf_model.predict(X_val).astype(np.float32), 0.0, None)
    rf_metrics = compute_metrics(y_val, rf_pred)
    predictions["RandomForestRegressor"] = rf_pred
    trained_models["RandomForestRegressor"] = rf_model

    print(
        f"RandomForestRegressor trained in {rf_train_time:.1f}s | "
        f"MAE={rf_metrics['MAE']:.4f} | RMSE={rf_metrics['RMSE']:.4f} | "
        f"WAPE={rf_metrics['WAPE']:.2f}%",
        flush=True,
    )
    log_memory("POST-RF")
    results.append(
        {
            "model": "RandomForestRegressor",
            "is_candidate": True,
            "MAE": rf_metrics["MAE"],
            "RMSE": rf_metrics["RMSE"],
            "WAPE": rf_metrics["WAPE"],
            "train_time_sec": round(rf_train_time, 2),
            "model_size_mb": 0.0,
            "notes": (
                f"n_estimators={args.rf_estimators}, max_depth={args.rf_max_depth}, "
                f"min_samples_leaf={args.rf_min_samples_leaf}, max_features='sqrt'"
            ),
        }
    )

    # 7. Model 2: XGBRegressor
    print("\n" + "-" * 78, flush=True)
    print("Training 2/2: XGBRegressor", flush=True)
    print("-" * 78, flush=True)
    xgb_model = XGBRegressor(
        n_estimators=args.xgb_estimators,
        max_depth=args.xgb_max_depth,
        learning_rate=args.xgb_lr,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        max_bin=256,
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=25,
        n_jobs=args.xgb_n_jobs,
        random_state=args.seed,
    )
    t_xgb = time.perf_counter()
    xgb_model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_es, y_es)],
        verbose=50,
    )
    xgb_train_time = time.perf_counter() - t_xgb
    best_iter = getattr(xgb_model, "best_iteration", args.xgb_estimators)

    xgb_pred = np.clip(xgb_model.predict(X_val).astype(np.float32), 0.0, None)
    xgb_metrics = compute_metrics(y_val, xgb_pred)
    predictions["XGBRegressor"] = xgb_pred
    trained_models["XGBRegressor"] = xgb_model

    print(
        f"XGBRegressor trained in {xgb_train_time:.1f}s (best_iteration={best_iter}) | "
        f"MAE={xgb_metrics['MAE']:.4f} | RMSE={xgb_metrics['RMSE']:.4f} | "
        f"WAPE={xgb_metrics['WAPE']:.2f}%",
        flush=True,
    )
    log_memory("POST-XGB")
    results.append(
        {
            "model": "XGBRegressor",
            "is_candidate": True,
            "MAE": xgb_metrics["MAE"],
            "RMSE": xgb_metrics["RMSE"],
            "WAPE": xgb_metrics["WAPE"],
            "train_time_sec": round(xgb_train_time, 2),
            "model_size_mb": 0.0,
            "notes": (
                f"tree_method='hist', n_estimators={args.xgb_estimators} "
                f"(best_iter={best_iter}), max_depth={args.xgb_max_depth}, lr={args.xgb_lr}"
            ),
        }
    )

    # Free training matrices before saving artifacts
    del X_fit, y_fit, X_es, y_es
    gc.collect()

    # 8. Build daily aggregates & enrich results with daily metrics
    daily_df = build_daily_comparison(val_dates, val_d_nums, y_val, {**predictions, "Naive_Lag_7": baseline_pred})
    daily_actual_all = daily_df["actual_sales"].to_numpy()
    for row in results:
        col = f"pred_{row['model']}"
        if col in daily_df.columns:
            dm = compute_metrics(daily_actual_all, daily_df[col].to_numpy())
            row["daily_MAE"] = round(dm["MAE"], 2)
            row["daily_RMSE"] = round(dm["RMSE"], 2)
            row["daily_WAPE"] = round(dm["WAPE"], 4)
        else:
            row["daily_MAE"] = float("nan")
            row["daily_RMSE"] = float("nan")
            row["daily_WAPE"] = float("nan")

    # Select best candidate model based on validation performance (WAPE, RMSE, MAE)
    results_df = pd.DataFrame(results)
    candidates_df = results_df[results_df["is_candidate"] == True].sort_values(  # noqa: E712
        by=["WAPE", "RMSE", "MAE"], ascending=[True, True, True]
    )
    best_row = candidates_df.iloc[0]
    best_model_name = str(best_row["model"])
    best_model = trained_models[best_model_name]
    best_metrics = {
        "MAE": float(best_row["MAE"]),
        "RMSE": float(best_row["RMSE"]),
        "WAPE": float(best_row["WAPE"]),
        "daily_WAPE": float(best_row["daily_WAPE"]),
    }

    # 9. Save winning model bundle in models/
    model_bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "categorical_encoders": encoders,
        "target_col": TARGET_COL,
        "validation_metrics": best_metrics,
        "train_config": vars(args),
        "splits": {
            "fit_d_num": [fit_min_seen, fit_max_seen],
            "inner_es_d_num": [es_min_seen, es_max_seen],
            "val_d_num": [val_min_d, val_max_d],
        },
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(model_bundle, BEST_MODEL_PATH, compress=3)
    best_size_mb = BEST_MODEL_PATH.stat().st_size / (1024 ** 2)
    results_df.loc[results_df["model"] == best_model_name, "model_size_mb"] = round(
        best_size_mb, 2
    )

    metadata = {
        "best_model_name": best_model_name,
        "model_path": str(BEST_MODEL_PATH),
        "model_size_mb": round(best_size_mb, 2),
        "validation_metrics": best_metrics,
        "feature_cols": feature_cols,
        "categorical_encoders": encoders,
        "splits": model_bundle["splits"],
        "train_config": vars(args),
        "trained_at": model_bundle["trained_at"],
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 10. Save evaluation outputs in outputs/
    results_df.to_csv(COMPARISON_CSV_PATH, index=False)
    daily_df.to_csv(DAILY_FORECAST_CSV_PATH, index=False)

    save_comparison_plot(
        results_df=results_df,
        daily_df=daily_df,
        feature_cols=feature_cols,
        best_model_name=best_model_name,
        best_model=best_model,
        output_path=PLOT_PATH,
    )

    # Top 10 features of winner
    top_features_lines: List[str] = []
    importances = getattr(best_model, "feature_importances_", None)
    if importances is not None and len(importances) == len(feature_cols):
        imp_df = (
            pd.DataFrame({"feature": feature_cols, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(10)
        )
        for _, frow in imp_df.iterrows():
            top_features_lines.append(f"  - {frow['feature']:<24s} {frow['importance']:.5f}")

    # Daily aggregate WAPE for winner
    daily_actual = daily_df["actual_sales"].to_numpy()
    daily_pred = daily_df[f"pred_{best_model_name}"].to_numpy()
    daily_metrics = compute_metrics(daily_actual, daily_pred)

    total_elapsed = time.perf_counter() - t0
    ram_end = log_memory("END")

    buf = StringIO()
    buf.write("M5 RETAIL SALES FORECASTING — MODEL TRAINING & EVALUATION REPORT\n")
    buf.write("=" * 78 + "\n")
    buf.write(f"Timestamp:         {model_bundle['trained_at']}\n")
    buf.write(f"Elapsed time:      {total_elapsed:.1f} seconds\n")
    buf.write(
        f"System RAM:        {ram_start['avail_gb']:.2f} GB start / "
        f"{ram_end['avail_gb']:.2f} GB end (total {ram_start['total_gb']:.2f} GB)\n"
    )
    buf.write(f"Train parquet:     {TRAIN_PARQUET}\n")
    buf.write(f"Val parquet:       {VAL_PARQUET}\n")
    buf.write(f"Best model saved:  {BEST_MODEL_PATH} ({best_size_mb:.2f} MB)\n")
    buf.write(f"Metadata saved:    {MODEL_METADATA_PATH}\n\n")

    buf.write("1. CHRONOLOGICAL SPLIT & LEAKAGE PREVENTION\n")
    buf.write("-" * 78 + "\n")
    buf.write(f"- Fit window:           d_num {fit_min_seen}..{fit_max_seen} ({args.max_fit_rows:,} max rows, float32)\n")
    buf.write(f"- Inner ES window:      d_num {es_min_seen}..{es_max_seen} ({args.max_es_rows:,} max rows, XGBoost only)\n")
    buf.write(f"- External validation:  d_num {val_min_d}..{val_max_d} ({len(y_val):,} rows, all 10 stores)\n")
    buf.write(f"- Features used:        {len(feature_cols)} ({len(numeric_cols)} numeric + {len(categorical_cols)} encoded categorical)\n")
    buf.write("- Excluded from X:      id, item_id, date, d_num, wm_yr_wk, sales\n")
    buf.write("- Encoders fit solely on training data; unknown categories mapped to -1.\n")
    buf.write("- Negative sales predictions clipped to 0.\n\n")

    buf.write("2. MODEL COMPARISON (EXTERNAL VALIDATION SET)\n")
    buf.write("-" * 78 + "\n")
    buf.write(f"{'Model':<24s} {'MAE':>10s} {'RMSE':>10s} {'WAPE (%)':>10s} {'Time (s)':>10s}\n")
    for _, row in results_df.iterrows():
        buf.write(
            f"{row['model']:<24s} "
            f"{row['MAE']:>10.4f} "
            f"{row['RMSE']:>10.4f} "
            f"{row['WAPE']:>10.2f} "
            f"{row['train_time_sec']:>10.1f}\n"
        )
    buf.write("\n")

    buf.write("3. SELECTED BEST MODEL\n")
    buf.write("-" * 78 + "\n")
    buf.write(f"Winner: {best_model_name} (lowest validation WAPE)\n")
    buf.write(
        f"Item-day metrics: MAE={best_metrics['MAE']:.4f} | "
        f"RMSE={best_metrics['RMSE']:.4f} | WAPE={best_metrics['WAPE']:.2f}%\n"
    )
    buf.write(
        f"Daily aggregate:  MAE={daily_metrics['MAE']:.2f} | "
        f"RMSE={daily_metrics['RMSE']:.2f} | WAPE={daily_metrics['WAPE']:.2f}%\n\n"
    )

    if top_features_lines:
        buf.write(f"4. TOP 10 FEATURE IMPORTANCES ({best_model_name})\n")
        buf.write("-" * 78 + "\n")
        buf.write("\n".join(top_features_lines) + "\n\n")

    buf.write("5. OUTPUT ARTIFACTS\n")
    buf.write("-" * 78 + "\n")
    buf.write(f"- {BEST_MODEL_PATH}\n")
    buf.write(f"- {MODEL_METADATA_PATH}\n")
    buf.write(f"- {COMPARISON_CSV_PATH}\n")
    buf.write(f"- {DAILY_FORECAST_CSV_PATH}\n")
    buf.write(f"- {PLOT_PATH}\n")
    buf.write(f"- {REPORT_PATH}\n")

    REPORT_PATH.write_text(buf.getvalue(), encoding="utf-8")

    print("\n" + "=" * 78, flush=True)
    print(f"WINNER: {best_model_name} (WAPE={best_metrics['WAPE']:.2f}%, RMSE={best_metrics['RMSE']:.4f}, MAE={best_metrics['MAE']:.4f})", flush=True)
    print(f"Saved model:  {BEST_MODEL_PATH} ({best_size_mb:.2f} MB)", flush=True)
    print(f"Saved report: {REPORT_PATH}", flush=True)
    print(f"Total elapsed time: {total_elapsed:.1f}s", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
