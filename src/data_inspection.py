"""Memory-efficient inspection script for the M5 Forecasting Accuracy dataset.

Inspects all five raw CSV files in ``data/raw/``, prints a readable report,
and saves the full summary to ``outputs/dataset_summary.txt``.
"""

from __future__ import annotations

import gc
from io import StringIO
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "dataset_summary.txt"

DATASET_CONFIGS: List[Dict[str, object]] = [
    {
        "filename": "calendar.csv",
        "chunksize": 5_000,
        "key_cols": ["date", "d"],
        "is_wide": False,
        "description": "Daily calendar details, dates, SNAP flags, and special events.",
    },
    {
        "filename": "sales_train_validation.csv",
        "chunksize": 5_000,
        "key_cols": ["id"],
        "is_wide": True,
        "description": "Historical daily unit sales per product & store (d_1 to d_1913).",
    },
    {
        "filename": "sales_train_evaluation.csv",
        "chunksize": 5_000,
        "key_cols": ["id"],
        "is_wide": True,
        "description": "Extended historical daily unit sales including validation window (d_1 to d_1941).",
    },
    {
        "filename": "sell_prices.csv",
        "chunksize": 500_000,
        "key_cols": ["store_id", "item_id", "wm_yr_wk"],
        "is_wide": False,
        "description": "Weekly product selling prices per store.",
    },
    {
        "filename": "sample_submission.csv",
        "chunksize": 10_000,
        "key_cols": ["id"],
        "is_wide": True,
        "description": "Required submission template with 28 forecast columns (F1 to F28).",
    },
]


def format_bytes(num_bytes: float) -> str:
    """Return a human-readable file or memory size string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def build_optimized_dtypes(sample_df: pd.DataFrame) -> Dict[str, str]:
    """Infer safe, memory-efficient dtypes from a small sample DataFrame."""
    dtype_map: Dict[str, str] = {}
    for col in sample_df.columns:
        series = sample_df[col]
        # Avoid locking an all-NaN sample column to float32 in case later rows hold text.
        if series.isna().all():
            dtype_map[col] = "object"
        elif pd.api.types.is_integer_dtype(series.dtype):
            # Use float32 during chunked reading only if nulls might appear;
            # here we check values in pandas safely with nullable Int32 if needed.
            min_val = series.min()
            max_val = series.max()
            if min_val >= -128 and max_val <= 127:
                dtype_map[col] = "Int8"
            elif min_val >= -32_768 and max_val <= 32_767:
                dtype_map[col] = "Int16"
            else:
                dtype_map[col] = "Int32"
        elif pd.api.types.is_float_dtype(series.dtype):
            dtype_map[col] = "float32"
        else:
            # Keep string/object columns as object for consistent chunk hashing.
            dtype_map[col] = "object"
    return dtype_map


def count_hash_duplicates(hash_chunks: List[np.ndarray]) -> int:
    """Count duplicate 64-bit row hashes across all processed chunks."""
    if not hash_chunks:
        return 0
    all_hashes = np.concatenate(hash_chunks)
    unique_count = np.unique(all_hashes).size
    return int(all_hashes.size - unique_count)


def format_sample_rows(sample_df: pd.DataFrame, is_wide: bool, n_rows: int = 3) -> str:
    """Format sample rows cleanly, trimming middle columns for very wide tables."""
    head_df = sample_df.head(n_rows)
    if is_wide and len(head_df.columns) > 14:
        first_cols = list(head_df.columns[:9])
        last_cols = list(head_df.columns[-3:])
        preview = pd.concat(
            [
                head_df[first_cols],
                pd.DataFrame({"...": ["..."] * len(head_df)}, index=head_df.index),
                head_df[last_cols],
            ],
            axis=1,
        )
        note = f"  (Showing first 9 and last 3 of {len(head_df.columns)} columns for readability)"
    else:
        preview = head_df
        note = ""

    with pd.option_context(
        "display.max_columns",
        25,
        "display.width",
        160,
        "display.max_colwidth",
        30,
    ):
        table_str = preview.to_string(index=False)

    indented = "\n".join(f"  {line}" for line in table_str.splitlines())
    return f"{note}\n{indented}" if note else indented


def summarize_dtypes(
    columns: List[str],
    inferred_dtypes: Dict[str, str],
    optimized_dtypes: Dict[str, str],
    is_wide: bool,
) -> List[str]:
    """Summarize column data types concisely for both narrow and wide CSVs."""
    lines: List[str] = []
    if is_wide and len(columns) > 20:
        non_series_cols = [c for c in columns if not (c.startswith("d_") or c.startswith("F"))]
        series_cols = [c for c in columns if c.startswith("d_") or c.startswith("F")]

        lines.append("  ID / metadata columns:")
        for col in non_series_cols:
            lines.append(
                f"    - {col}: {inferred_dtypes[col]} (read as {optimized_dtypes[col]})"
            )

        if series_cols:
            series_inferred = sorted({inferred_dtypes[c] for c in series_cols})
            series_opt = sorted({optimized_dtypes[c] for c in series_cols})
            lines.append(
                f"  Time-series / forecast columns ({len(series_cols)} cols: "
                f"{series_cols[0]} .. {series_cols[-1]}):"
            )
            lines.append(
                f"    - inferred dtype(s): {', '.join(series_inferred)} "
                f"(read as {', '.join(series_opt)})"
            )
    else:
        for col in columns:
            lines.append(
                f"    - {col}: {inferred_dtypes[col]} (read as {optimized_dtypes[col]})"
            )
    return lines


def inspect_csv(config: Dict[str, object]) -> Tuple[str, Dict[str, object]]:
    """Inspect a single CSV file in chunks and return formatted report + metrics."""
    filename = str(config["filename"])
    chunksize = int(config["chunksize"])
    key_cols = list(config["key_cols"])
    is_wide = bool(config["is_wide"])
    description = str(config["description"])

    filepath = RAW_DATA_DIR / filename
    if not filepath.exists():
        msg = f"\n{'=' * 78}\nFILE: {filename}\nERROR: File not found at {filepath}\n"
        return msg, {"filename": filename, "exists": False}

    file_size_bytes = filepath.stat().st_size
    if file_size_bytes == 0:
        msg = f"\n{'=' * 78}\nFILE: {filename}\nWARNING: File is empty (0 bytes).\n"
        return msg, {"filename": filename, "exists": True, "empty": True}

    # Read a small sample first to capture natural dtypes, columns, and sample rows.
    sample_df = pd.read_csv(filepath, nrows=1_000, low_memory=False)
    columns = list(sample_df.columns)
    num_cols = len(columns)
    inferred_dtypes = {col: str(sample_df[col].dtype) for col in columns}
    optimized_dtypes = build_optimized_dtypes(sample_df)

    # Read full file in chunks with compact dtypes to keep memory usage low.
    total_rows = 0
    missing_counts = pd.Series(0, index=columns, dtype="int64")
    total_chunk_mem_bytes = 0
    row_hash_chunks: List[np.ndarray] = []
    key_hash_chunks: List[np.ndarray] = []
    valid_key_cols = [c for c in key_cols if c in columns]

    try:
        reader = pd.read_csv(
            filepath,
            chunksize=chunksize,
            dtype=optimized_dtypes,
            low_memory=True,
        )
        for chunk in reader:
            total_rows += len(chunk)
            missing_counts = missing_counts.add(chunk.isna().sum(), fill_value=0).astype("int64")
            total_chunk_mem_bytes += int(chunk.memory_usage(deep=False).sum())
            row_hash_chunks.append(
                pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64)
            )
            if valid_key_cols:
                key_hash_chunks.append(
                    pd.util.hash_pandas_object(chunk[valid_key_cols], index=False).to_numpy(
                        dtype=np.uint64
                    )
                )
    except (ValueError, TypeError):
        # Fallback if later chunks contain values outside the sample's compact integer range.
        total_rows = 0
        missing_counts = pd.Series(0, index=columns, dtype="int64")
        total_chunk_mem_bytes = 0
        row_hash_chunks.clear()
        key_hash_chunks.clear()
        optimized_dtypes = {col: "float32" if dt.startswith("Int") else dt for col, dt in optimized_dtypes.items()}
        reader = pd.read_csv(
            filepath,
            chunksize=chunksize,
            dtype=optimized_dtypes,
            low_memory=True,
        )
        for chunk in reader:
            total_rows += len(chunk)
            missing_counts = missing_counts.add(chunk.isna().sum(), fill_value=0).astype("int64")
            total_chunk_mem_bytes += int(chunk.memory_usage(deep=False).sum())
            row_hash_chunks.append(
                pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64)
            )
            if valid_key_cols:
                key_hash_chunks.append(
                    pd.util.hash_pandas_object(chunk[valid_key_cols], index=False).to_numpy(
                        dtype=np.uint64
                    )
                )

    duplicate_rows = count_hash_duplicates(row_hash_chunks)
    duplicate_keys = count_hash_duplicates(key_hash_chunks) if valid_key_cols else None

    # Gather missing value summary.
    cols_with_missing = missing_counts[missing_counts > 0].sort_values(ascending=False)
    total_missing_cells = int(missing_counts.sum())

    # Capture extra helpful domain stats from sample/first file without heavy RAM.
    extra_notes: List[str] = []
    if filename == "calendar.csv":
        cal_meta = pd.read_csv(filepath, usecols=["date", "d"])
        extra_notes.append(f"Date range: {cal_meta['date'].min()} to {cal_meta['date'].max()}")
        extra_notes.append(f"Day index range: {cal_meta['d'].iloc[0]} to {cal_meta['d'].iloc[-1]}")
        del cal_meta
    elif filename in ("sales_train_validation.csv", "sales_train_evaluation.csv"):
        d_cols = [c for c in columns if c.startswith("d_")]
        if d_cols:
            extra_notes.append(f"Daily sales columns: {len(d_cols)} ({d_cols[0]} to {d_cols[-1]})")
    elif filename == "sell_prices.csv":
        # Lightweight min/max check for week & price using a single pass of read_csv on 2 numeric cols.
        price_meta = pd.read_csv(
            filepath,
            usecols=["wm_yr_wk", "sell_price"],
            dtype={"wm_yr_wk": "Int32", "sell_price": "float32"},
        )
        extra_notes.append(
            f"Week ID range (wm_yr_wk): {int(price_meta['wm_yr_wk'].min())} to {int(price_meta['wm_yr_wk'].max())}"
        )
        extra_notes.append(
            f"Price range (sell_price): ${price_meta['sell_price'].min():.2f} to ${price_meta['sell_price'].max():.2f}"
        )
        del price_meta
    elif filename == "sample_submission.csv":
        f_cols = [c for c in columns if c.startswith("F")]
        if f_cols:
            extra_notes.append(f"Forecast horizon columns: {len(f_cols)} ({f_cols[0]} to {f_cols[-1]})")

    buf = StringIO()
    buf.write(f"\n{'=' * 78}\n")
    buf.write(f"FILE: {filename}\n")
    buf.write(f"Description: {description}\n")
    buf.write(f"Disk size: {format_bytes(file_size_bytes)} | ")
    buf.write(f"Chunksize used: {chunksize:,} | ")
    buf.write(f"Compact in-memory footprint (sum of chunks, shallow): {format_bytes(total_chunk_mem_bytes)}\n")
    buf.write(f"Shape: {total_rows:,} rows x {num_cols:,} columns\n")
    for note in extra_notes:
        buf.write(f"Note: {note}\n")

    buf.write("\nData Types:\n")
    for line in summarize_dtypes(columns, inferred_dtypes, optimized_dtypes, is_wide):
        buf.write(f"{line}\n")

    buf.write("\nSample Records (first 3 rows):\n")
    buf.write(format_sample_rows(sample_df, is_wide=is_wide, n_rows=3))
    buf.write("\n")

    buf.write("\nMissing Values:\n")
    if total_missing_cells == 0:
        buf.write("  None (0 missing values across all columns).\n")
    else:
        buf.write(
            f"  Total missing cells: {total_missing_cells:,} "
            f"across {len(cols_with_missing)} column(s):\n"
        )
        for col, cnt in cols_with_missing.head(20).items():
            pct = (cnt / total_rows * 100.0) if total_rows else 0.0
            buf.write(f"    - {col}: {int(cnt):,} ({pct:.2f}%)\n")
        if len(cols_with_missing) > 20:
            buf.write(f"    ... and {len(cols_with_missing) - 20} more column(s) with missing values.\n")

    buf.write("\nDuplicate Check (exact 64-bit hash-based across chunks):\n")
    buf.write(f"  Duplicate full rows: {duplicate_rows:,}\n")
    if valid_key_cols and duplicate_keys is not None:
        buf.write(f"  Duplicate key rows ({', '.join(valid_key_cols)}): {duplicate_keys:,}\n")

    # Free memory before moving to the next file.
    del row_hash_chunks, key_hash_chunks, sample_df
    gc.collect()

    metrics = {
        "filename": filename,
        "exists": True,
        "empty": False,
        "rows": total_rows,
        "cols": num_cols,
        "disk_bytes": file_size_bytes,
        "missing_cells": total_missing_cells,
        "missing_cols": len(cols_with_missing),
        "duplicate_rows": duplicate_rows,
        "duplicate_keys": duplicate_keys,
    }
    return buf.getvalue(), metrics


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    header = (
        "M5 FORECASTING ACCURACY DATASET INSPECTION REPORT\n"
        f"Data directory: {RAW_DATA_DIR}\n"
        f"Output file:    {OUTPUT_PATH}\n"
        f"Pandas version: {pd.__version__}\n"
        f"NumPy version:  {np.__version__}\n"
    )

    sections: List[str] = [header]
    overview_rows: List[Dict[str, object]] = []

    print(header)
    for config in DATASET_CONFIGS:
        print(f"Inspecting {config['filename']} ...", flush=True)
        section_text, metrics = inspect_csv(config)
        sections.append(section_text)
        overview_rows.append(metrics)
        print(section_text)

    # Append compact summary table.
    summary_buf = StringIO()
    summary_buf.write(f"\n{'=' * 78}\n")
    summary_buf.write("QUICK OVERVIEW SUMMARY\n")
    summary_buf.write(
        f"{'File':<30} {'Rows':>12} {'Cols':>6} {'Size':>10} {'Missing':>12} {'Dup Rows':>10}\n"
    )
    summary_buf.write(f"{'-' * 84}\n")
    for m in overview_rows:
        if not m.get("exists") or m.get("empty"):
            summary_buf.write(f"{m['filename']:<30} {'N/A':>12} {'N/A':>6} {'N/A':>10} {'N/A':>12} {'N/A':>10}\n")
        else:
            summary_buf.write(
                f"{m['filename']:<30} {m['rows']:>12,} {m['cols']:>6,} "
                f"{format_bytes(m['disk_bytes']):>10} {m['missing_cells']:>12,} {m['duplicate_rows']:>10,}\n"
            )
    summary_buf.write(f"{'=' * 78}\n")

    overview_text = summary_buf.getvalue()
    sections.append(overview_text)
    print(overview_text)

    full_report = "\n".join(sections)
    OUTPUT_PATH.write_text(full_report, encoding="utf-8")
    print(f"Saved inspection summary to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
