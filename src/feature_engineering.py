"""Memory-efficient, leakage-free feature engineering pipeline for the M5 dataset.

Reads ``data/processed/m5_sales_cleaned.parquet`` one store at a time to keep
RAM usage low, sorts each forecasting series chronologically, generates lag,
rolling, calendar, and price features without future-data leakage, handles
missing lag values cleanly, performs a chronological train-validation split
(last 28 days as validation), and saves the resulting feature sets to
``data/processed/train_features.parquet`` and
``data/processed/val_features.parquet`` along with a summary report in
``outputs/feature_engineering_report.txt``.
"""

from __future__ import annotations

import ctypes
import gc
import os
import platform
import time
from io import StringIO
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_PARQUET = PROCESSED_DIR / "m5_sales_cleaned.parquet"
TRAIN_PARQUET = PROCESSED_DIR / "train_features.parquet"
VAL_PARQUET = PROCESSED_DIR / "val_features.parquet"
REPORT_PATH = PROJECT_ROOT / "outputs" / "feature_engineering_report.txt"

VAL_HORIZON_DAYS = 28
MAX_TRAIN_D_NUM = 1913 - VAL_HORIZON_DAYS  # 1885 (val is d_1886..d_1913)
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
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return int(stat.ullTotalPhys), int(stat.ullAvailPhys)

    # POSIX fallback
    page_size = os.sysconf("SC_PAGE_SIZE")
    total_pages = os.sysconf("SC_PHYS_PAGES")
    avail_pages = os.sysconf("SC_AVPHYS_PAGES")
    return int(page_size * total_pages), int(page_size * avail_pages)


def check_available_memory(min_gb: float = MIN_RECOMMENDED_RAM_GB) -> Dict[str, float]:
    """Check available physical RAM and raise/warn if too low."""
    total_b, avail_b = get_memory_info()
    avail_gb = avail_b / (1024 ** 3)
    total_gb = total_b / (1024 ** 3)
    print(
        f"System RAM: {avail_gb:.2f} GB available / {total_gb:.2f} GB total",
        flush=True,
    )
    if avail_gb < 0.4:
        raise MemoryError(
            f"Critically low available RAM ({avail_gb:.2f} GB). "
            "Close other applications before running feature engineering."
        )
    if avail_gb < min_gb:
        print(
            f"WARNING: Available RAM ({avail_gb:.2f} GB) is below {min_gb:.1f} GB; "
            "processing store-by-store with aggressive garbage collection.",
            flush=True,
        )
    return {"total_gb": total_gb, "avail_gb": avail_gb}


def get_store_ids(parquet_path: Path) -> List[str]:
    """Discover unique store_id values without loading the full table."""
    pf = pq.ParquetFile(parquet_path)
    stores: set[str] = set()
    for rg_idx in range(pf.num_row_groups):
        col_tbl = pf.read_row_group(rg_idx, columns=["store_id"])
        stores.update(pc.unique(col_tbl["store_id"]).to_pylist())
        del col_tbl
    return sorted(stores)


def build_feature_schema() -> pa.Schema:
    """Define the explicit PyArrow schema for engineered feature Parquet files."""
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("item_id", pa.string()),
            pa.field("dept_id", pa.string()),
            pa.field("cat_id", pa.string()),
            pa.field("store_id", pa.string()),
            pa.field("state_id", pa.string()),
            pa.field("d_num", pa.int16()),
            pa.field("date", pa.date32()),
            pa.field("wm_yr_wk", pa.int16()),
            # Calendar & time features
            pa.field("wday", pa.int8()),
            pa.field("day_of_week", pa.int8()),
            pa.field("day", pa.int8()),
            pa.field("week_of_year", pa.int8()),
            pa.field("month", pa.int8()),
            pa.field("year", pa.int16()),
            pa.field("day_of_year", pa.int16()),
            pa.field("is_weekend", pa.int8()),
            pa.field("is_month_start", pa.int8()),
            pa.field("is_month_end", pa.int8()),
            pa.field("snap", pa.int8()),
            pa.field("has_event", pa.int8()),
            pa.field("has_event_2", pa.int8()),
            pa.field("is_event_sporting", pa.int8()),
            pa.field("is_event_cultural", pa.int8()),
            pa.field("is_event_national", pa.int8()),
            pa.field("is_event_religious", pa.int8()),
            # Price features (causal)
            pa.field("sell_price", pa.float32()),
            pa.field("price_missing", pa.int8()),
            pa.field("price_lag_7", pa.float32()),
            pa.field("price_change_7", pa.float32()),
            pa.field("price_rolling_mean_28", pa.float32()),
            pa.field("price_rel_28", pa.float32()),
            # Lag & shifted rolling target features (causal)
            pa.field("sales_lag_1", pa.float32()),
            pa.field("sales_lag_7", pa.float32()),
            pa.field("sales_lag_28", pa.float32()),
            pa.field("sales_rolling_mean_7", pa.float32()),
            pa.field("sales_rolling_mean_28", pa.float32()),
            # Target
            pa.field("sales", pa.int16()),
        ]
    )


def engineer_store_features(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, int]]:
    """Sort chronologically and compute per-series features for one store."""
    raw_rows = len(df)

    # Sort chronologically within each forecasting series
    df = df.sort_values(["id", "d_num"], kind="mergesort").reset_index(drop=True)
    if df.duplicated(subset=["id", "d_num"]).any():
        raise ValueError("Duplicate (id, d_num) keys detected during feature engineering.")

    # Calendar & time features
    date_dt = pd.to_datetime(df["date"])
    df["week_of_year"] = date_dt.dt.isocalendar().week.astype("int8")
    df["day_of_year"] = date_dt.dt.day_of_year.astype("int16")
    df["is_month_start"] = date_dt.dt.is_month_start.astype("int8")
    df["is_month_end"] = date_dt.dt.is_month_end.astype("int8")

    # Relevant event indicators
    df["has_event_2"] = (df["event_name_2"] != "None").astype("int8")
    df["is_event_sporting"] = (df["event_type_1"] == "Sporting").astype("int8")
    df["is_event_cultural"] = (df["event_type_1"] == "Cultural").astype("int8")
    df["is_event_national"] = (df["event_type_1"] == "National").astype("int8")
    df["is_event_religious"] = (df["event_type_1"] == "Religious").astype("int8")

    # Per-series lag features (1, 7, 28 days)
    grouped = df.groupby("id", sort=False)
    df["sales_lag_1"] = grouped["sales"].shift(1).astype("float32")
    df["sales_lag_7"] = grouped["sales"].shift(7).astype("float32")
    df["sales_lag_28"] = grouped["sales"].shift(28).astype("float32")

    # Shift target by 1 day BEFORE rolling calculations to prevent data leakage
    df["_shifted_sales"] = df["sales_lag_1"]
    shifted_grp = df.groupby("id", sort=False)["_shifted_sales"]
    df["sales_rolling_mean_7"] = (
        shifted_grp.rolling(7, min_periods=7)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )
    df["sales_rolling_mean_28"] = (
        shifted_grp.rolling(28, min_periods=28)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )
    df = df.drop(columns=["_shifted_sales"])

    # Causal price features per series
    price_lag_7 = grouped["sell_price"].shift(7).astype("float32")
    df["price_lag_7"] = price_lag_7
    valid_p7 = (price_lag_7 > 0) & df["sell_price"].notna()
    df["price_change_7"] = np.where(
        valid_p7, (df["sell_price"] - price_lag_7) / price_lag_7, 0.0
    ).astype("float32")

    price_rm_28 = (
        grouped["sell_price"]
        .rolling(28, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )
    df["price_rolling_mean_28"] = price_rm_28
    valid_prm = (price_rm_28 > 0) & df["sell_price"].notna()
    df["price_rel_28"] = np.where(
        valid_prm, df["sell_price"] / price_rm_28, 1.0
    ).astype("float32")

    # Handle missing lag values: drop initial 28-day burn-in rows per series
    lag_cols = [
        "sales_lag_1",
        "sales_lag_7",
        "sales_lag_28",
        "sales_rolling_mean_7",
        "sales_rolling_mean_28",
    ]
    valid_mask = df[lag_cols].notna().all(axis=1)
    dropped_burnin = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    stats = {
        "raw_rows": raw_rows,
        "dropped_burnin_rows": dropped_burnin,
        "kept_rows": len(df),
    }
    return df, stats


def validate_feature_parquet(parquet_path: Path, expected_rows: int) -> Dict[str, object]:
    """Validate saved feature Parquet file row-group by row-group."""
    pf = pq.ParquetFile(parquet_path)
    actual_rows = pf.metadata.num_rows
    min_d = None
    max_d = None
    lag_nulls = 0
    total_sales = 0
    lag_cols = [
        "sales_lag_1",
        "sales_lag_7",
        "sales_lag_28",
        "sales_rolling_mean_7",
        "sales_rolling_mean_28",
    ]

    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx)
        rg_min = pc.min(tbl["d_num"]).as_py()
        rg_max = pc.max(tbl["d_num"]).as_py()
        min_d = rg_min if min_d is None else min(min_d, rg_min)
        max_d = rg_max if max_d is None else max(max_d, rg_max)
        total_sales += int(pc.sum(tbl["sales"]).as_py())
        for c in lag_cols:
            lag_nulls += int(tbl[c].null_count)
        del tbl

    return {
        "rows": actual_rows,
        "rows_match": actual_rows == expected_rows,
        "cols": len(pf.schema_arrow.names),
        "min_d_num": int(min_d),
        "max_d_num": int(max_d),
        "lag_nulls": lag_nulls,
        "total_sales": total_sales,
        "size_bytes": parquet_path.stat().st_size,
    }


def main() -> None:
    t0 = time.perf_counter()
    if not CLEANED_PARQUET.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEANED_PARQUET}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    ram_info = check_available_memory()
    stores = get_store_ids(CLEANED_PARQUET)
    print(f"Discovered {len(stores)} stores: {', '.join(stores)}", flush=True)

    schema = build_feature_schema()
    ordered_cols = schema.names

    train_tmp = TRAIN_PARQUET.with_suffix(".parquet.tmp")
    val_tmp = VAL_PARQUET.with_suffix(".parquet.tmp")
    for p in (train_tmp, val_tmp):
        if p.exists():
            p.unlink()

    train_writer = pq.ParquetWriter(
        train_tmp, schema=schema, compression="snappy", use_dictionary=True
    )
    val_writer = pq.ParquetWriter(
        val_tmp, schema=schema, compression="snappy", use_dictionary=True
    )

    total_raw_rows = 0
    total_dropped_burnin = 0
    total_train_rows = 0
    total_val_rows = 0

    try:
        for idx, store_id in enumerate(stores, start=1):
            tbl = pq.read_table(
                CLEANED_PARQUET,
                filters=[("store_id", "==", store_id)],
            )
            store_df = tbl.to_pandas()
            del tbl

            feat_df, st_stats = engineer_store_features(store_df)
            del store_df

            total_raw_rows += st_stats["raw_rows"]
            total_dropped_burnin += st_stats["dropped_burnin_rows"]

            feat_df = feat_df[ordered_cols]
            train_mask = feat_df["d_num"] <= MAX_TRAIN_D_NUM
            train_df = feat_df.loc[train_mask]
            val_df = feat_df.loc[~train_mask]

            total_train_rows += len(train_df)
            total_val_rows += len(val_df)

            if len(train_df) > 0:
                train_tbl = pa.Table.from_pandas(
                    train_df, schema=schema, preserve_index=False
                )
                train_writer.write_table(train_tbl, row_group_size=1_000_000)
                del train_tbl

            if len(val_df) > 0:
                val_tbl = pa.Table.from_pandas(
                    val_df, schema=schema, preserve_index=False
                )
                val_writer.write_table(val_tbl, row_group_size=500_000)
                del val_tbl

            del feat_df, train_df, val_df
            gc.collect()

            print(
                f"  [{idx}/{len(stores)}] {store_id}: "
                f"train={total_train_rows:,}, val={total_val_rows:,}, "
                f"burn-in dropped={total_dropped_burnin:,}",
                flush=True,
            )
    except BaseException:
        train_writer.close()
        val_writer.close()
        for p in (train_tmp, val_tmp):
            if p.exists():
                p.unlink()
        raise
    else:
        train_writer.close()
        val_writer.close()

    train_tmp.replace(TRAIN_PARQUET)
    val_tmp.replace(VAL_PARQUET)

    print("Validating output Parquet files ...", flush=True)
    train_val = validate_feature_parquet(TRAIN_PARQUET, total_train_rows)
    val_val = validate_feature_parquet(VAL_PARQUET, total_val_rows)

    no_leakage_split = train_val["max_d_num"] < val_val["min_d_num"]
    all_passed = (
        train_val["rows_match"]
        and val_val["rows_match"]
        and train_val["lag_nulls"] == 0
        and val_val["lag_nulls"] == 0
        and no_leakage_split
    )

    elapsed_s = time.perf_counter() - t0
    report = StringIO()
    report.write("M5 RETAIL SALES FORECASTING — FEATURE ENGINEERING REPORT\n")
    report.write("=" * 78 + "\n")
    report.write(f"Elapsed time:   {elapsed_s:.1f} seconds\n")
    report.write(
        f"System RAM:     {ram_info['avail_gb']:.2f} GB available / "
        f"{ram_info['total_gb']:.2f} GB total\n"
    )
    report.write(f"Input Parquet:  {CLEANED_PARQUET}\n")
    report.write(f"Train Parquet:  {TRAIN_PARQUET}\n")
    report.write(f"Val Parquet:    {VAL_PARQUET}\n\n")

    report.write("1. FEATURE SET SUMMARY\n")
    report.write("-" * 78 + "\n")
    report.write(f"Total columns:  {len(ordered_cols)}\n")
    report.write("- Lag features:       sales_lag_1, sales_lag_7, sales_lag_28\n")
    report.write("- Rolling means:      sales_rolling_mean_7, sales_rolling_mean_28 (shifted by 1 day)\n")
    report.write("- Date/time features: wday, day_of_week, day, week_of_year, month, year, day_of_year, is_weekend, is_month_start, is_month_end\n")
    report.write("- Calendar features:  snap, has_event, has_event_2, is_event_sporting/cultural/national/religious\n")
    report.write("- Price features:     sell_price, price_missing, price_lag_7, price_change_7, price_rolling_mean_28, price_rel_28\n\n")

    report.write("2. LEAKAGE PREVENTION & MISSING LAG HANDLING\n")
    report.write("-" * 78 + "\n")
    report.write("- Processed store-by-store and sorted chronologically by (id, d_num).\n")
    report.write("- Target shifted by 1 day before computing rolling means.\n")
    report.write(f"- Dropped {total_dropped_burnin:,} initial 28-day burn-in rows with missing lag/rolling values.\n")
    report.write(f"- Chronological split: Train d_num <= {MAX_TRAIN_D_NUM}, Validation d_num > {MAX_TRAIN_D_NUM} ({VAL_HORIZON_DAYS} days).\n\n")

    report.write("3. OUTPUT VALIDATION\n")
    report.write("-" * 78 + "\n")
    report.write(
        f"Train: {train_val['rows']:,} rows x {train_val['cols']} cols | "
        f"d_num {train_val['min_d_num']}..{train_val['max_d_num']} | "
        f"lag_nulls={train_val['lag_nulls']} | size={format_bytes(train_val['size_bytes'])}\n"
    )
    report.write(
        f"Val:   {val_val['rows']:,} rows x {val_val['cols']} cols | "
        f"d_num {val_val['min_d_num']}..{val_val['max_d_num']} | "
        f"lag_nulls={val_val['lag_nulls']} | size={format_bytes(val_val['size_bytes'])}\n"
    )
    report.write(f"Validation status: {'PASS' if all_passed else 'FAIL'}\n")

    report_text = report.getvalue()
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"Saved feature engineering report to: {REPORT_PATH}")

    if not all_passed:
        raise SystemExit("ERROR: Feature engineering validation failed.")


if __name__ == "__main__":
    main()

