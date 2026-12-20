"""Memory-efficient, leakage-free preprocessing pipeline for the M5 dataset.

Reads raw CSVs from ``data/raw/`` without modifying them, streams
``sales_train_validation.csv`` in chunks, converts wide daily sales columns
(``d_1``..``d_1913``) to long format, merges with ``calendar.csv`` and
``sell_prices.csv``, handles missing values carefully without data leakage,
optimizes dtypes, writes a compressed Parquet dataset to
``data/processed/m5_sales_cleaned.parquet``, validates the final output, and
saves a detailed report to ``outputs/preprocessing_report.txt``.
"""

from __future__ import annotations

import ctypes
import gc
import os
import platform
import time
from io import StringIO
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PARQUET = PROCESSED_DIR / "m5_sales_cleaned.parquet"
REPORT_PATH = PROJECT_ROOT / "outputs" / "preprocessing_report.txt"

CALENDAR_PATH = RAW_DIR / "calendar.csv"
SALES_PATH = RAW_DIR / "sales_train_validation.csv"
PRICES_PATH = RAW_DIR / "sell_prices.csv"

CHUNK_ROWS = 1_000  # ~1.91M melted rows per chunk before pre-launch filtering
EVENT_COLS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
META_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def format_bytes(num_bytes: float) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def check_available_memory(min_gb: float = 1.0) -> Dict[str, float]:
    """Check available physical RAM before starting preprocessing."""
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
        total_b, avail_b = int(stat.ullTotalPhys), int(stat.ullAvailPhys)
    else:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_b = int(page_size * os.sysconf("SC_PHYS_PAGES"))
        avail_b = int(page_size * os.sysconf("SC_AVPHYS_PAGES"))

    total_gb = total_b / (1024 ** 3)
    avail_gb = avail_b / (1024 ** 3)
    print(f"System RAM: {avail_gb:.2f} GB available / {total_gb:.2f} GB total", flush=True)
    if avail_gb < 0.4:
        raise MemoryError(f"Critically low available RAM ({avail_gb:.2f} GB).")
    if avail_gb < min_gb:
        print(
            f"WARNING: Available RAM ({avail_gb:.2f} GB) is below {min_gb:.1f} GB; "
            "proceeding with chunked streaming.",
            flush=True,
        )
    return {"total_gb": total_gb, "avail_gb": avail_gb}


def prepare_calendar(calendar_path: Path) -> tuple[pd.DataFrame, Dict[str, object]]:
    """Load, clean, validate, and optimize calendar.csv (for d_1..d_1913)."""
    cal = pd.read_csv(calendar_path)
    stats: Dict[str, object] = {
        "raw_rows": len(cal),
        "duplicate_rows": int(cal.duplicated().sum()),
        "duplicate_d": int(cal["d"].duplicated().sum()),
        "duplicate_date": int(cal["date"].duplicated().sum()),
        "raw_missing": {c: int(cal[c].isna().sum()) for c in EVENT_COLS},
    }

    if stats["duplicate_rows"] or stats["duplicate_d"] or stats["duplicate_date"]:
        raise ValueError(f"Duplicate records detected in calendar.csv: {stats}")

    # Parse date cleanly and derive calendar integers
    cal["date"] = pd.to_datetime(cal["date"], format="%Y-%m-%d")
    cal["d_num"] = cal["d"].str.replace("d_", "", regex=False).astype("int16")
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int16")
    cal["wday"] = cal["wday"].astype("int8")
    cal["day_of_week"] = cal["date"].dt.day_of_week.astype("int8")  # 0=Mon .. 6=Sun
    cal["day"] = cal["date"].dt.day.astype("int8")
    cal["month"] = cal["month"].astype("int8")
    cal["year"] = cal["year"].astype("int16")
    cal["is_weekend"] = cal["day_of_week"].isin([5, 6]).astype("int8")

    # Fill missing event metadata with explicit "None" (meaning no event on that day)
    for col in EVENT_COLS:
        cal[col] = cal[col].fillna("None").astype("string")
    cal["has_event"] = (cal["event_name_1"] != "None").astype("int8")

    # Compact integer SNAP flags
    for col in ("snap_CA", "snap_TX", "snap_WI"):
        cal[col] = cal[col].astype("int8")

    keep_cols = [
        "d_num",
        "date",
        "wm_yr_wk",
        "weekday",
        "wday",
        "day_of_week",
        "day",
        "month",
        "year",
        "is_weekend",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "has_event",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]
    return cal[keep_cols].copy(), stats


def prepare_sell_prices(
    prices_path: Path, valid_weeks: Set[int]
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Load and validate sell_prices.csv restricted to train-validation weeks."""
    prices = pd.read_csv(
        prices_path,
        dtype={
            "store_id": "category",
            "item_id": "category",
            "wm_yr_wk": "int16",
            "sell_price": "float32",
        },
    )
    raw_rows = len(prices)
    raw_missing = int(prices["sell_price"].isna().sum())
    non_positive = int((prices["sell_price"] <= 0).sum())

    if raw_missing > 0:
        raise ValueError(f"Unexpected missing prices in sell_prices.csv: {raw_missing}")
    if non_positive > 0:
        raise ValueError(f"Unexpected non-positive prices in sell_prices.csv: {non_positive}")

    # Filter strictly to weeks appearing in sales_train_validation (d_1..d_1913)
    # to avoid pulling future evaluation-only price weeks into the training table.
    prices = prices[prices["wm_yr_wk"].isin(valid_weeks)].copy()

    # Check duplicate keys in the filtered pricing table
    dup_keys = int(prices.duplicated(subset=["store_id", "item_id", "wm_yr_wk"]).sum())
    if dup_keys > 0:
        raise ValueError(f"Duplicate (store_id, item_id, wm_yr_wk) keys in sell_prices: {dup_keys}")

    # Compute first available week per (store_id, item_id) (catalog launch metadata, not target!)
    release_weeks = (
        prices.groupby(["store_id", "item_id"], observed=True)["wm_yr_wk"]
        .min()
        .reset_index()
        .rename(columns={"wm_yr_wk": "release_wm_yr_wk"})
    )
    release_weeks["release_wm_yr_wk"] = release_weeks["release_wm_yr_wk"].astype("int16")

    # Verify whether there are any internal gaps between first and last recorded price week
    sorted_weeks = sorted(valid_weeks)
    wk_to_idx = {w: i for i, w in enumerate(sorted_weeks)}
    span_df = (
        prices.groupby(["store_id", "item_id"], observed=True)["wm_yr_wk"]
        .agg(min_wk="min", max_wk="max", n_wks="count")
        .reset_index()
    )
    expected_span = span_df["max_wk"].map(wk_to_idx) - span_df["min_wk"].map(wk_to_idx) + 1
    gap_pairs = int((expected_span > span_df["n_wks"]).sum())
    gap_weeks = int((expected_span - span_df["n_wks"]).sum())
    del span_df

    stats: Dict[str, object] = {
        "raw_rows": raw_rows,
        "train_val_rows": len(prices),
        "raw_missing": raw_missing,
        "non_positive_prices": non_positive,
        "duplicate_keys": dup_keys,
        "unique_store_item_pairs": len(release_weeks),
        "pairs_with_internal_gaps": gap_pairs,
        "missing_gap_weeks": gap_weeks,
        "price_min": float(prices["sell_price"].min()),
        "price_max": float(prices["sell_price"].max()),
        "price_mean": float(prices["sell_price"].mean()),
    }
    return prices, release_weeks, stats


def build_arrow_schema() -> pa.Schema:
    """Define a compact, explicit PyArrow schema for the final Parquet file."""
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
            pa.field("weekday", pa.string()),
            pa.field("wday", pa.int8()),
            pa.field("day_of_week", pa.int8()),
            pa.field("day", pa.int8()),
            pa.field("month", pa.int8()),
            pa.field("year", pa.int16()),
            pa.field("is_weekend", pa.int8()),
            pa.field("event_name_1", pa.string()),
            pa.field("event_type_1", pa.string()),
            pa.field("event_name_2", pa.string()),
            pa.field("event_type_2", pa.string()),
            pa.field("has_event", pa.int8()),
            pa.field("snap", pa.int8()),
            pa.field("sell_price", pa.float32()),
            pa.field("price_missing", pa.int8()),
            pa.field("sales", pa.int16()),
        ]
    )


def validate_parquet(
    parquet_path: Path,
    expected_rows: int,
    expected_total_sales: int,
    expected_min_date: pd.Timestamp,
    expected_max_date: pd.Timestamp,
) -> Dict[str, object]:
    """Read back and validate the saved Parquet file row-group by row-group."""
    pf = pq.ParquetFile(parquet_path)
    actual_rows = pf.metadata.num_rows
    num_row_groups = pf.num_row_groups
    schema_names = pf.schema_arrow.names

    total_sales_check = 0
    null_counts: Dict[str, int] = {name: 0 for name in schema_names}
    min_date_seen = None
    max_date_seen = None
    neg_sales = 0
    price_missing_flag_sum = 0
    unique_ids: Set[str] = set()

    for rg_idx in range(num_row_groups):
        table = pf.read_row_group(rg_idx)
        total_sales_check += int(pc.sum(table["sales"]).as_py())
        neg_sales += int(pc.sum(pc.less(table["sales"], 0)).as_py() or 0)
        price_missing_flag_sum += int(pc.sum(table["price_missing"]).as_py() or 0)

        for col_name in schema_names:
            null_counts[col_name] += int(table[col_name].null_count)

        rg_min_d = pc.min(table["date"]).as_py()
        rg_max_d = pc.max(table["date"]).as_py()
        min_date_seen = rg_min_d if min_date_seen is None else min(min_date_seen, rg_min_d)
        max_date_seen = rg_max_d if max_date_seen is None else max(max_date_seen, rg_max_d)

        unique_ids.update(pc.unique(table["id"]).to_pylist())
        del table

    # Read a tiny 5-row sample from row group 0 for visual verification
    sample_df = pf.read_row_group(0).slice(0, 5).to_pandas()

    checks = {
        "row_count_matches": actual_rows == expected_rows,
        "sales_sum_matches": total_sales_check == expected_total_sales,
        "no_negative_sales": neg_sales == 0,
        "min_date_matches": min_date_seen == expected_min_date.date(),
        "max_date_matches": max_date_seen == expected_max_date.date(),
        "unique_series_30490": len(unique_ids) == 30_490,
        "no_unexpected_nulls": all(
            cnt == 0 for col, cnt in null_counts.items() if col != "sell_price"
        ),
    }

    return {
        "parquet_size_bytes": parquet_path.stat().st_size,
        "num_row_groups": num_row_groups,
        "actual_rows": actual_rows,
        "actual_cols": len(schema_names),
        "unique_series": len(unique_ids),
        "total_sales": total_sales_check,
        "negative_sales": neg_sales,
        "min_date": str(min_date_seen),
        "max_date": str(max_date_seen),
        "null_counts_nonzero": {k: v for k, v in null_counts.items() if v > 0},
        "price_missing_flag_sum": price_missing_flag_sum,
        "checks": checks,
        "all_passed": all(checks.values()),
        "sample_df": sample_df,
    }


def main() -> None:
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ram_info = check_available_memory()

    print("Step 1/4: Loading and cleaning calendar.csv ...", flush=True)
    cal_df, cal_stats = prepare_calendar(CALENDAR_PATH)

    # Identify the exact day columns inside sales_train_validation.csv
    header_cols = pd.read_csv(SALES_PATH, nrows=0).columns.tolist()
    d_cols = [c for c in header_cols if c.startswith("d_")]
    d_nums = [int(c.replace("d_", "")) for c in d_cols]
    cal_train = cal_df[cal_df["d_num"].isin(d_nums)].copy()
    valid_weeks = set(cal_train["wm_yr_wk"].unique().tolist())

    min_expected_date = cal_train["date"].min()
    max_expected_date = cal_train["date"].max()
    # Keep a fast numpy lookup array for calendar join by d_num (1-indexed -> d_num - 1)
    cal_train = cal_train.sort_values("d_num").reset_index(drop=True)
    if not np.array_equal(cal_train["d_num"].to_numpy(), np.arange(1, len(d_cols) + 1)):
        raise ValueError("Calendar d_num values are not contiguous 1..1913.")

    print("Step 2/4: Loading and validating sell_prices.csv (train-val weeks) ...", flush=True)
    prices_df, release_weeks_df, price_stats = prepare_sell_prices(PRICES_PATH, valid_weeks)
    # Use plain string keys in price lookup dict for safe, fast, exact joins across chunks
    prices_df["store_id"] = prices_df["store_id"].astype("string")
    prices_df["item_id"] = prices_df["item_id"].astype("string")
    release_weeks_df["store_id"] = release_weeks_df["store_id"].astype("string")
    release_weeks_df["item_id"] = release_weeks_df["item_id"].astype("string")

    # Pre-split prices by store_id to keep each chunk merge tiny and fast
    prices_by_store: Dict[str, pd.DataFrame] = {
        str(st): grp[["item_id", "wm_yr_wk", "sell_price"]].copy()
        for st, grp in prices_df.groupby("store_id", observed=True)
    }
    release_by_store: Dict[str, pd.DataFrame] = {
        str(st): grp[["item_id", "release_wm_yr_wk"]].copy()
        for st, grp in release_weeks_df.groupby("store_id", observed=True)
    }
    del prices_df, release_weeks_df
    gc.collect()

    print(
        f"Step 3/4: Streaming {SALES_PATH.name} in chunks of {CHUNK_ROWS:,} series "
        f"-> {OUTPUT_PARQUET.name} ...",
        flush=True,
    )
    target_schema = build_arrow_schema()
    dtype_sales = {c: "string" for c in META_COLS}
    dtype_sales.update({c: "int16" for c in d_cols})

    # Write atomically via a temp file so partial failures never corrupt an existing output
    tmp_parquet = OUTPUT_PARQUET.with_suffix(".parquet.tmp")
    if tmp_parquet.exists():
        tmp_parquet.unlink()

    seen_ids: Set[str] = set()
    raw_wide_rows = 0
    raw_long_rows = 0
    kept_rows = 0
    dropped_pre_launch_zero = 0
    kept_pre_launch_nonzero = 0
    kept_post_launch_missing_price = 0
    raw_total_sales = 0
    kept_total_sales = 0
    raw_missing_sales = 0
    raw_negative_sales = 0
    duplicate_ids = 0

    writer = pq.ParquetWriter(
        tmp_parquet,
        schema=target_schema,
        compression="snappy",
        use_dictionary=True,
    )
    try:
        reader = pd.read_csv(SALES_PATH, chunksize=CHUNK_ROWS, dtype=dtype_sales)
        for chunk_idx, chunk in enumerate(reader, start=1):
            n_series = len(chunk)
            raw_wide_rows += n_series

            # Track unique series IDs across chunks (prevents duplicate (id, d_num) keys)
            chunk_ids = chunk["id"].tolist()
            for cid in chunk_ids:
                if cid in seen_ids:
                    duplicate_ids += 1
                seen_ids.add(cid)
            if duplicate_ids > 0:
                raise ValueError(f"Duplicate series ID(s) detected: {duplicate_ids}")

            sales_mat = chunk[d_cols].to_numpy(dtype=np.int16, copy=False)
            raw_missing_sales += int(chunk[d_cols].isna().sum().sum())
            raw_negative_sales += int((sales_mat < 0).sum())
            raw_total_sales += int(sales_mat.sum(dtype=np.int64))

            # Process one store slice at a time inside the chunk for clean price joins
            for store_val, st_df in chunk.groupby("store_id", sort=False):
                store_str = str(store_val)
                st_prices = prices_by_store[store_str]
                st_release = release_by_store[store_str]

                melted = st_df.melt(
                    id_vars=META_COLS,
                    value_vars=d_cols,
                    var_name="d",
                    value_name="sales",
                )
                melted["d_num"] = melted["d"].str.slice(2).astype("int16")
                melted = melted.drop(columns=["d"])
                melted["sales"] = melted["sales"].astype("int16")
                raw_long_rows += len(melted)

                # Join calendar attributes via contiguous integer index (very fast, low RAM)
                cal_idx = melted["d_num"].to_numpy() - 1
                melted["date"] = cal_train["date"].to_numpy()[cal_idx]
                melted["wm_yr_wk"] = cal_train["wm_yr_wk"].to_numpy()[cal_idx]
                melted["weekday"] = cal_train["weekday"].to_numpy()[cal_idx]
                melted["wday"] = cal_train["wday"].to_numpy()[cal_idx]
                melted["day_of_week"] = cal_train["day_of_week"].to_numpy()[cal_idx]
                melted["day"] = cal_train["day"].to_numpy()[cal_idx]
                melted["month"] = cal_train["month"].to_numpy()[cal_idx]
                melted["year"] = cal_train["year"].to_numpy()[cal_idx]
                melted["is_weekend"] = cal_train["is_weekend"].to_numpy()[cal_idx]
                melted["event_name_1"] = cal_train["event_name_1"].to_numpy()[cal_idx]
                melted["event_type_1"] = cal_train["event_type_1"].to_numpy()[cal_idx]
                melted["event_name_2"] = cal_train["event_name_2"].to_numpy()[cal_idx]
                melted["event_type_2"] = cal_train["event_type_2"].to_numpy()[cal_idx]
                melted["has_event"] = cal_train["has_event"].to_numpy()[cal_idx]

                # State-matched SNAP flag (avoids carrying 3 redundant state columns)
                state_str = str(st_df["state_id"].iloc[0])
                melted["snap"] = cal_train[f"snap_{state_str}"].to_numpy()[cal_idx]

                # Left-join release week & sell_price (never drop sales rows silently)
                melted = melted.merge(st_release, on="item_id", how="left")
                melted = melted.merge(st_prices, on=["item_id", "wm_yr_wk"], how="left")

                # Carefully classify any missing sell_price rows without inventing values
                price_na = melted["sell_price"].isna()
                is_pre_launch = melted["wm_yr_wk"] < melted["release_wm_yr_wk"]

                pre_launch_zero = price_na & is_pre_launch & (melted["sales"] == 0)
                pre_launch_nonzero = price_na & is_pre_launch & (melted["sales"] > 0)
                post_launch_na = price_na & (~is_pre_launch)

                dropped_pre_launch_zero += int(pre_launch_zero.sum())
                kept_pre_launch_nonzero += int(pre_launch_nonzero.sum())
                kept_post_launch_missing_price += int(post_launch_na.sum())

                # Keep all active rows + any real sales; only drop pre-launch zero rows
                melted = melted.loc[~pre_launch_zero].copy()
                melted["price_missing"] = melted["sell_price"].isna().astype("int8")
                melted = melted.drop(columns=["release_wm_yr_wk"])

                # Sort chronologically within each store/item for clean downstream lag creation
                melted = melted.sort_values(["item_id", "d_num"], kind="mergesort")

                kept_rows += len(melted)
                kept_total_sales += int(melted["sales"].to_numpy().sum(dtype=np.int64))

                # Enforce exact target column order and Arrow schema
                ordered_cols = target_schema.names
                melted = melted[ordered_cols]
                table = pa.Table.from_pandas(melted, schema=target_schema, preserve_index=False)
                writer.write_table(table, row_group_size=1_000_000)

                del melted, table

            if chunk_idx % 5 == 0 or raw_wide_rows == 30_490:
                print(
                    f"  Processed {raw_wide_rows:,} / 30,490 series "
                    f"(kept {kept_rows:,} rows, dropped {dropped_pre_launch_zero:,} pre-launch zero rows)",
                    flush=True,
                )
            gc.collect()
    except BaseException:
        writer.close()
        if tmp_parquet.exists():
            tmp_parquet.unlink()
        raise
    else:
        writer.close()

    tmp_parquet.replace(OUTPUT_PARQUET)

    print("Step 4/4: Validating final Parquet dataset ...", flush=True)
    val = validate_parquet(
        parquet_path=OUTPUT_PARQUET,
        expected_rows=kept_rows,
        expected_total_sales=raw_total_sales,
        expected_min_date=min_expected_date,
        expected_max_date=max_expected_date,
    )

    elapsed_s = time.perf_counter() - t0
    raw_disk_total = (
        CALENDAR_PATH.stat().st_size
        + SALES_PATH.stat().st_size
        + PRICES_PATH.stat().st_size
    )

    report = StringIO()
    report.write("M5 RETAIL SALES FORECASTING — DATA PREPROCESSING REPORT\n")
    report.write("=" * 78 + "\n")
    report.write(f"Elapsed time:     {elapsed_s:.1f} seconds\n")
    report.write(f"Output Parquet:   {OUTPUT_PARQUET}\n")
    report.write(f"Raw CSVs touched: NONE (read-only)\n\n")

    report.write("1. INPUT VALIDATION\n")
    report.write("-" * 78 + "\n")
    report.write(
        f"calendar.csv: {cal_stats['raw_rows']:,} rows | dup rows={cal_stats['duplicate_rows']}, "
        f"dup d={cal_stats['duplicate_d']}, dup date={cal_stats['duplicate_date']}\n"
    )
    report.write(f"  Raw missing event counts: {cal_stats['raw_missing']}\n")
    report.write(
        f"sell_prices.csv: {price_stats['raw_rows']:,} raw rows | "
        f"{price_stats['train_val_rows']:,} train-val week rows | "
        f"missing={price_stats['raw_missing']}, non_positive={price_stats['non_positive_prices']}, "
        f"dup_keys={price_stats['duplicate_keys']}\n"
    )
    report.write(
        f"  Internal price-week gaps after launch: {price_stats['pairs_with_internal_gaps']} pairs "
        f"({price_stats['missing_gap_weeks']} week-rows)\n"
    )
    report.write(
        f"  Price range: ${price_stats['price_min']:.2f} - ${price_stats['price_max']:.2f} "
        f"(mean ${price_stats['price_mean']:.2f})\n"
    )
    report.write(
        f"sales_train_validation.csv: {raw_wide_rows:,} series x {len(d_cols):,} days "
        f"= {raw_long_rows:,} raw long rows | missing={raw_missing_sales}, "
        f"negative={raw_negative_sales}, dup_ids={duplicate_ids}\n\n"
    )

    report.write("2. PREPROCESSING & LEAKAGE-PREVENTION DECISIONS\n")
    report.write("-" * 78 + "\n")
    report.write("- Wide-to-long streaming: melted 1,000 series per chunk (store-grouped) to stay low-RAM.\n")
    report.write("- Excluded sales_train_evaluation.csv (d_1914..d_1941) to avoid future target leakage.\n")
    report.write("- Filtered sell_prices.csv to train-val weeks only (d_1..d_1913).\n")
    report.write("- Calendar missing events (event_name_1/2, event_type_1/2) filled with explicit 'None' + has_event flag.\n")
    report.write("- Date column parsed to datetime and stored as Arrow date32; added d_num, day_of_week, day, is_weekend.\n")
    report.write("- Replaced snap_CA/snap_TX/snap_WI with a single state-matched 'snap' column (int8).\n")
    report.write("- Pre-launch missing prices (wm_yr_wk < first sell_price week) with sales == 0 were dropped:\n")
    report.write(f"    * Dropped pre-launch zero-sales rows:        {dropped_pre_launch_zero:,}\n")
    report.write(f"    * Kept pre-launch non-zero sales rows:       {kept_pre_launch_nonzero:,}\n")
    report.write(f"    * Kept post-launch missing-price rows (NaN): {kept_post_launch_missing_price:,}\n")
    report.write("- No backward-fill (bfill), no global mean/median imputation, no artificial sales created.\n")
    report.write("- Sorted chronologically by (store_id, item_id, d_num) for safe future lag/rolling features.\n")
    report.write("- Saved with Snappy compression + dictionary encoding + compact ints/float32.\n\n")

    report.write("3. FINAL PARQUET SUMMARY & VALIDATION\n")
    report.write("-" * 78 + "\n")
    report.write(f"Rows:          {val['actual_rows']:,} (reduced from {raw_long_rows:,}, "
                 f"-{(1 - val['actual_rows'] / raw_long_rows) * 100:.2f}%)\n")
    report.write(f"Columns:       {val['actual_cols']}\n")
    report.write(f"Unique series: {val['unique_series']:,}\n")
    report.write(f"Date range:    {val['min_date']} to {val['max_date']}\n")
    report.write(f"Row groups:    {val['num_row_groups']}\n")
    report.write(f"Total sales:   {val['total_sales']:,} (raw: {raw_total_sales:,})\n")
    report.write(f"Negative vals: {val['negative_sales']}\n")
    report.write(f"Non-zero nulls:{val['null_counts_nonzero'] or ' None'}\n")
    report.write(
        f"Disk size:     {format_bytes(val['parquet_size_bytes'])} "
        f"(vs {format_bytes(raw_disk_total)} raw CSVs combined)\n\n"
    )

    report.write("Validation Checks:\n")
    for check_name, passed in val["checks"].items():
        status = "PASS" if passed else "FAIL"
        report.write(f"  [{status}] {check_name}\n")

    report.write("\nSample Rows (first 5 rows read back from Parquet):\n")
    with pd.option_context("display.max_columns", 30, "display.width", 200):
        report.write(val["sample_df"].to_string(index=False) + "\n")

    report_text = report.getvalue()
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"Saved preprocessing report to: {REPORT_PATH}")

    if not val["all_passed"]:
        raise SystemExit("ERROR: One or more post-write validation checks FAILED.")


if __name__ == "__main__":
    main()

