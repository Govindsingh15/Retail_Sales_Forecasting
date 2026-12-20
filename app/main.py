"""Professional Streamlit dashboard for M5 Retail Sales Forecasting.

Features:
  1. Sales overview (KPIs, store/category breakdowns, top products).
  2. Interactive store, category, department, and product selection.
  3. Memory-efficient historical sales charts with rolling averages & seasonality.
  4. Live 7-day and 28-day forecasts (validation + recursive forward horizon).
  5. Actual vs predicted comparison with interactive Plotly charts.
  6. Model performance metrics, comparison table, and feature importances.
  7. CSV prediction download buttons.

Loads the trained winning model bundle from ``models/best_model.joblib``.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.compute as pc
import pyarrow.parquet as pq
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_CSV_PATH = OUTPUTS_DIR / "model_comparison.csv"
REPORT_PATH = OUTPUTS_DIR / "training_evaluation_report.txt"
TRAIN_PARQUET = PROCESSED_DIR / "train_features.parquet"
VAL_PARQUET = PROCESSED_DIR / "val_features.parquet"

ALL_LABEL = "All"
MAX_VAL_D_NUM = 1913
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------------------------------------------------------------------------
# Data & Model Loaders (Cached, Memory-Efficient)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained forecasting model...")
def load_model_bundle(model_path: str) -> Dict[str, Any]:
    """Load the saved joblib model bundle from models/."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at `{path}`. Run `python src/train_model.py` first."
        )
    bundle = joblib.load(path)
    required_keys = {"model", "model_name", "feature_cols", "numeric_cols", "categorical_cols", "categorical_encoders"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle is missing required keys: {sorted(missing)}")
    return bundle


@st.cache_data(ttl=600, show_spinner=False)
def load_model_comparison(csv_path: str) -> Optional[pd.DataFrame]:
    path = Path(csv_path)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl=600, show_spinner=False)
def load_text_report(report_path: str) -> Optional[str]:
    path = Path(report_path)
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


@st.cache_data(ttl=600, show_spinner="Loading validation dataset...")
def load_validation_data(val_path: str) -> pd.DataFrame:
    """Load the 28-day validation feature parquet (853k rows, ~4.4 MB on disk)."""
    path = Path(val_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Validation parquet not found at `{path}`. Run `python src/feature_engineering.py` first."
        )
    df = pq.read_table(path).to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=600, show_spinner=False)
def get_filter_options(val_df: pd.DataFrame) -> Dict[str, Any]:
    """Extract sorted hierarchy values for sidebar selectors."""
    return {
        "stores": sorted(val_df["store_id"].dropna().unique().tolist()),
        "categories": sorted(val_df["cat_id"].dropna().unique().tolist()),
        "cat_to_depts": (
            val_df.groupby("cat_id")["dept_id"]
            .unique()
            .apply(lambda x: sorted(x.tolist()))
            .to_dict()
        ),
        "all_depts": sorted(val_df["dept_id"].dropna().unique().tolist()),
    }


@st.cache_data(ttl=300, max_entries=16, show_spinner="Loading historical sales...")
def load_historical_daily(
    train_path: str,
    lookback_days: int,
    store_id: str,
    cat_id: str,
    dept_id: str,
    item_id: str,
) -> pd.DataFrame:
    """Stream train_features.parquet row-group by row-group and aggregate daily sales.

    Never loads the full 44.3M-row parquet table into RAM.
    """
    path = Path(train_path)
    if not path.exists():
        return pd.DataFrame(columns=["d_num", "date", "sales"])

    val_start_d = MAX_VAL_D_NUM - 28 + 1  # 1886
    min_d = max(29, val_start_d - lookback_days)
    max_d = val_start_d - 1  # 1885

    cols = ["d_num", "date", "store_id", "cat_id", "dept_id", "item_id", "sales"]
    pf = pq.ParquetFile(path)
    agg_frames: List[pd.DataFrame] = []

    for rg_idx in range(pf.num_row_groups):
        # Fast pre-check on store_id if a specific store is selected
        if store_id != ALL_LABEL:
            st_col = pf.read_row_group(rg_idx, columns=["store_id"])["store_id"]
            if not pc.any(pc.equal(st_col, store_id)).as_py():
                del st_col
                continue
            del st_col

        tbl = pf.read_row_group(rg_idx, columns=cols)
        mask = pc.and_(pc.greater_equal(tbl["d_num"], min_d), pc.less_equal(tbl["d_num"], max_d))
        if store_id != ALL_LABEL:
            mask = pc.and_(mask, pc.equal(tbl["store_id"], store_id))
        if cat_id != ALL_LABEL:
            mask = pc.and_(mask, pc.equal(tbl["cat_id"], cat_id))
        if dept_id != ALL_LABEL:
            mask = pc.and_(mask, pc.equal(tbl["dept_id"], dept_id))
        if item_id != ALL_LABEL:
            mask = pc.and_(mask, pc.equal(tbl["item_id"], item_id))

        filtered = tbl.filter(mask)
        if filtered.num_rows > 0:
            chunk_df = filtered.select(["d_num", "date", "sales"]).to_pandas()
            chunk_df["date"] = pd.to_datetime(chunk_df["date"])
            agg_frames.append(
                chunk_df.groupby(["d_num", "date"], as_index=False)["sales"].sum()
            )
        del filtered, mask, tbl

    if not agg_frames:
        return pd.DataFrame(columns=["d_num", "date", "sales"])

    hist = (
        pd.concat(agg_frames, ignore_index=True)
        .groupby(["d_num", "date"], as_index=False)["sales"]
        .sum()
        .sort_values("d_num")
        .reset_index(drop=True)
    )
    return hist


# ---------------------------------------------------------------------------
# Feature Prep, Metrics & Forecasting Functions
# ---------------------------------------------------------------------------
def build_feature_matrix(df: pd.DataFrame, bundle: Dict[str, Any]) -> np.ndarray:
    """Build float32 feature matrix matching the exact training column order."""
    numeric_cols: List[str] = bundle["numeric_cols"]
    categorical_cols: List[str] = bundle["categorical_cols"]
    encoders: Dict[str, Dict[str, int]] = bundle["categorical_encoders"]
    feature_cols: List[str] = bundle["feature_cols"]

    X = np.empty((len(df), len(feature_cols)), dtype=np.float32)
    col_idx = 0
    for col in numeric_cols:
        arr = df[col].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        X[:, col_idx] = arr
        col_idx += 1

    for col in categorical_cols:
        mapping = encoders[col]
        codes = df[col].map(mapping).fillna(-1).to_numpy(dtype=np.float32, copy=False)
        X[:, col_idx] = codes
        col_idx += 1

    return X


def predict_sales(df: pd.DataFrame, bundle: Dict[str, Any]) -> np.ndarray:
    """Run model inference and clip negative sales predictions at 0."""
    if df.empty:
        return np.array([], dtype=np.float32)
    X = build_feature_matrix(df, bundle)
    preds = bundle["model"].predict(X).astype(np.float32)
    return np.clip(preds, 0.0, None)


LOW_SALES_TOTAL_THRESHOLD = 20.0


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and WAPE (%).

    WAPE formula: sum(abs(actual - predicted)) / sum(actual) * 100
    Returns ``nan`` for WAPE when total actual sales <= 0 to avoid division by zero.
    """
    y_t = np.nan_to_num(np.asarray(y_true, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_p = np.nan_to_num(np.asarray(y_pred, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if len(y_t) == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "WAPE": float("nan")}
    abs_err = np.abs(y_t - y_p)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    total_actual = float(np.sum(y_t))
    wape = float(100.0 * np.sum(abs_err) / total_actual) if total_actual > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "WAPE": wape}


def clean_dates_for_plot(dates: pd.Series) -> List[str]:
    """Convert dates to clean ISO YYYY-MM-DD strings to avoid Plotly bdata/resolution bugs."""
    parsed = pd.to_datetime(dates, errors="coerce")
    return parsed.dt.strftime("%Y-%m-%d").tolist()


def clean_values_for_plot(values: pd.Series) -> List[float]:
    """Convert numeric values to plain Python float list with NaN/inf replaced by 0.0."""
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.tolist()


def compute_y_axis_range(series_lists: List[List[float]]) -> List[float]:
    """Compute a safe, visible non-negative y-axis range for zero/low-sales charts."""
    all_vals = [v for s in series_lists for v in s if np.isfinite(v)]
    if not all_vals:
        return [0.0, 1.0]
    max_val = max(all_vals)
    if max_val <= 0.0:
        return [0.0, 1.0]
    if max_val < 1.0:
        return [0.0, max(1.0, max_val * 1.25)]
    return [0.0, max_val * 1.15]


def filter_validation_df(
    val_df: pd.DataFrame,
    store_id: str,
    cat_id: str,
    dept_id: str,
    item_id: str,
) -> pd.DataFrame:
    """Filter validation DataFrame according to sidebar selections."""
    mask = pd.Series(True, index=val_df.index)
    if store_id != ALL_LABEL:
        mask &= val_df["store_id"] == store_id
    if cat_id != ALL_LABEL:
        mask &= val_df["cat_id"] == cat_id
    if dept_id != ALL_LABEL:
        mask &= val_df["dept_id"] == dept_id
    if item_id != ALL_LABEL:
        mask &= val_df["item_id"] == item_id
    return val_df.loc[mask].copy()


def generate_future_forecast(
    scoped_val_df: pd.DataFrame,
    bundle: Dict[str, Any],
    horizon_days: int,
    max_series: int = 1000,
) -> Tuple[pd.DataFrame, bool]:
    """Generate recursive multi-step future daily forecasts beyond the validation end date.

    Uses the last 28 days of actual sales per series to seed lag/rolling features,
    updates calendar features per future date, and recursively feeds each day's
    predicted sales back into lag_1, lag_7, lag_28, rolling_mean_7, and rolling_mean_28.

    For performance and RAM safety on broad selections (e.g., all 30,490 series),
    automatically aggregates from the top ``max_series`` series by recent sales volume
    and returns a flag indicating whether scaling/sampling was applied.
    """
    if scoped_val_df.empty:
        return pd.DataFrame(columns=["date", "forecast_sales"]), False

    unique_ids = scoped_val_df["id"].unique()
    was_sampled = False
    work_df = scoped_val_df
    scale_factor = 1.0

    if len(unique_ids) > max_series:
        was_sampled = True
        series_totals = scoped_val_df.groupby("id")["sales"].sum()
        total_all = float(series_totals.sum())
        top_ids = series_totals.nlargest(max_series).index
        top_total = float(series_totals.loc[top_ids].sum())
        scale_factor = (total_all / top_total) if top_total > 0 else 1.0
        work_df = scoped_val_df[scoped_val_df["id"].isin(top_ids)].copy()

    work_df = work_df.sort_values(["id", "d_num"])
    last_date = pd.to_datetime(work_df["date"].max())

    # Build history buffer (n_series x 28) of most recent sales
    pivot = work_df.pivot(index="id", columns="d_num", values="sales").fillna(0.0)
    last_28_cols = sorted(pivot.columns)[-28:]
    history = pivot[last_28_cols].to_numpy(dtype=np.float32)
    if history.shape[1] < 28:
        pad = np.zeros((history.shape[0], 28 - history.shape[1]), dtype=np.float32)
        history = np.hstack([pad, history])

    # Static metadata & latest price row aligned with pivot index
    latest_rows = (
        work_df.sort_values("d_num")
        .groupby("id", as_index=True)
        .last()
        .loc[pivot.index]
        .copy()
    )

    future_records: List[Dict[str, Any]] = []
    for step in range(1, horizon_days + 1):
        fut_date = last_date + timedelta(days=step)
        dow_pandas = fut_date.weekday()  # Mon=0 .. Sun=6
        # M5 wday: Sat=1, Sun=2, Mon=3, Tue=4, Wed=5, Thu=6, Fri=7
        wday_m5 = ((dow_pandas + 2) % 7) + 1
        is_weekend = 1 if dow_pandas >= 5 else 0
        is_month_start = 1 if fut_date.is_month_start else 0
        is_month_end = 1 if fut_date.is_month_end else 0

        step_df = latest_rows.copy()
        step_df["wday"] = np.int8(wday_m5)
        step_df["day_of_week"] = np.int8(dow_pandas)
        step_df["day"] = np.int8(fut_date.day)
        step_df["week_of_year"] = np.int8(int(fut_date.isocalendar().week))
        step_df["month"] = np.int8(fut_date.month)
        step_df["year"] = np.int16(fut_date.year)
        step_df["day_of_year"] = np.int16(fut_date.timetuple().tm_yday)
        step_df["is_weekend"] = np.int8(is_weekend)
        step_df["is_month_start"] = np.int8(is_month_start)
        step_df["is_month_end"] = np.int8(is_month_end)
        # Future events/SNAP unknown ahead of calendar file -> neutral 0
        step_df["snap"] = np.int8(0)
        step_df["has_event"] = np.int8(0)
        step_df["has_event_2"] = np.int8(0)
        step_df["is_event_sporting"] = np.int8(0)
        step_df["is_event_cultural"] = np.int8(0)
        step_df["is_event_national"] = np.int8(0)
        step_df["is_event_religious"] = np.int8(0)

        # Update lag & rolling features strictly from past history buffer
        step_df["sales_lag_1"] = history[:, -1]
        step_df["sales_lag_7"] = history[:, -7]
        step_df["sales_lag_28"] = history[:, -28]
        step_df["sales_rolling_mean_7"] = history[:, -7:].mean(axis=1)
        step_df["sales_rolling_mean_28"] = history.mean(axis=1)

        preds = predict_sales(step_df, bundle)
        history = np.roll(history, shift=-1, axis=1)
        history[:, -1] = preds

        total_pred = float(preds.sum()) * scale_factor
        future_records.append(
            {
                "date": fut_date,
                "day_ahead": step,
                "forecast_sales": round(total_pred, 2),
            }
        )

    return pd.DataFrame(future_records), was_sampled


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def plot_sales_overview(daily_df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    if daily_df.empty:
        fig.add_annotation(
            text="No daily sales data available for the selected filters.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig.update_layout(title=title, template="plotly_white", height=380)
        return fig

    clean_df = daily_df.dropna(subset=["date"]).sort_values("date")
    x_dates = clean_dates_for_plot(clean_df["date"])
    y_actual = clean_values_for_plot(clean_df["actual_sales"])
    y_series: List[List[float]] = [y_actual]

    marker_size = 6 if len(x_dates) <= 28 else 4
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=y_actual,
            mode="lines+markers",
            name="Actual Sales",
            line=dict(color="#1f77b4", width=2.4),
            marker=dict(size=marker_size),
        )
    )
    if "predicted_sales" in clean_df.columns:
        y_pred = clean_values_for_plot(clean_df["predicted_sales"])
        y_series.append(y_pred)
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=y_pred,
                mode="lines+markers",
                name="Predicted Sales",
                line=dict(color="#ff7f0e", width=2.2, dash="dash"),
                marker=dict(size=marker_size),
            )
        )

    y_range = compute_y_axis_range(y_series)
    xaxis_cfg: Dict[str, Any] = dict(
        title="Date",
        type="date",
        tickformat="%b %d, %Y",
        hoverformat="%Y-%m-%d",
    )
    if len(x_dates) <= 14:
        xaxis_cfg["dtick"] = 86400000  # 1 day in ms; prevents sub-day HH:MM ticks

    fig.update_layout(
        title=title,
        xaxis=xaxis_cfg,
        yaxis=dict(title="Units Sold", range=y_range, rangemode="tozero"),
        hovermode="x unified",
        template="plotly_white",
        height=380,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_historical_sales(hist_df: pd.DataFrame, title: str) -> go.Figure:
    df = hist_df.dropna(subset=["date"]).sort_values("date").copy()
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce").fillna(0.0)
    df["rolling_7"] = df["sales"].rolling(7, min_periods=1).mean()
    df["rolling_28"] = df["sales"].rolling(28, min_periods=1).mean()

    x_dates = clean_dates_for_plot(df["date"])
    y_sales = clean_values_for_plot(df["sales"])
    y_r7 = clean_values_for_plot(df["rolling_7"])
    y_r28 = clean_values_for_plot(df["rolling_28"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=y_sales,
            mode="lines",
            name="Daily Sales",
            line=dict(color="#6baed6", width=1.5),
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=y_r7,
            mode="lines",
            name="7-Day Rolling Mean",
            line=dict(color="#08519c", width=2.3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=y_r28,
            mode="lines",
            name="28-Day Rolling Mean",
            line=dict(color="#d62728", width=2.1, dash="dot"),
        )
    )
    y_range = compute_y_axis_range([y_sales, y_r7, y_r28])
    fig.update_layout(
        title=title,
        xaxis=dict(
            title="Date",
            type="date",
            tickformat="%b %d, %Y",
            hoverformat="%Y-%m-%d",
        ),
        yaxis=dict(title="Units Sold", range=y_range, rangemode="tozero"),
        hovermode="x unified",
        template="plotly_white",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_forecast_timeline(
    hist_df: pd.DataFrame,
    val_daily_df: pd.DataFrame,
    future_df: pd.DataFrame,
    horizon_days: int,
) -> go.Figure:
    fig = go.Figure()
    y_series: List[List[float]] = []

    if not hist_df.empty:
        recent = hist_df.dropna(subset=["date"]).sort_values("date").tail(28)
        y_hist = clean_values_for_plot(recent["sales"])
        y_series.append(y_hist)
        fig.add_trace(
            go.Scatter(
                x=clean_dates_for_plot(recent["date"]),
                y=y_hist,
                mode="lines",
                name="Recent History",
                line=dict(color="#7f7f7f", width=2.0),
            )
        )
    if not val_daily_df.empty:
        vdf = val_daily_df.dropna(subset=["date"]).sort_values("date")
        x_val = clean_dates_for_plot(vdf["date"])
        y_act = clean_values_for_plot(vdf["actual_sales"])
        y_prd = clean_values_for_plot(vdf["predicted_sales"])
        y_series.extend([y_act, y_prd])
        fig.add_trace(
            go.Scatter(
                x=x_val,
                y=y_act,
                mode="lines+markers",
                name="Validation Actual",
                line=dict(color="#1f77b4", width=2.2),
                marker=dict(size=5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_val,
                y=y_prd,
                mode="lines+markers",
                name="Validation Predicted",
                line=dict(color="#ff7f0e", width=2.0, dash="dash"),
                marker=dict(size=5),
            )
        )
    if not future_df.empty:
        fdf = future_df.dropna(subset=["date"]).sort_values("date")
        y_fut = clean_values_for_plot(fdf["forecast_sales"])
        y_series.append(y_fut)
        fig.add_trace(
            go.Scatter(
                x=clean_dates_for_plot(fdf["date"]),
                y=y_fut,
                mode="lines+markers",
                name=f"Future {horizon_days}-Day Forecast",
                line=dict(color="#2ca02c", width=2.5, dash="dot"),
                marker=dict(size=5),
            )
        )

    y_range = compute_y_axis_range(y_series)
    fig.update_layout(
        title=f"Sales Timeline: History → Validation → {horizon_days}-Day Future Forecast",
        xaxis=dict(
            title="Date",
            type="date",
            tickformat="%b %d, %Y",
            hoverformat="%Y-%m-%d",
        ),
        yaxis=dict(title="Units Sold", range=y_range, rangemode="tozero"),
        hovermode="x unified",
        template="plotly_white",
        height=420,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_model_comparison(comp_df: pd.DataFrame) -> go.Figure:
    long_df = comp_df.melt(
        id_vars=["model"],
        value_vars=["MAE", "RMSE"],
        var_name="Metric",
        value_name="Error (units)",
    )
    fig = px.bar(
        long_df,
        x="Metric",
        y="Error (units)",
        color="model",
        barmode="group",
        text_auto=".3f",
        title="Model Comparison — Validation MAE & RMSE",
        template="plotly_white",
        color_discrete_sequence=["#9ecae1", "#4C78A8", "#F58518"],
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def plot_feature_importances(bundle: Dict[str, Any], top_n: int = 15) -> Optional[go.Figure]:
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    importances = getattr(model, "feature_importances_", None)
    if importances is None or len(importances) != len(feature_cols):
        return None
    imp_df = (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )
    fig = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top {top_n} Feature Importances ({bundle['model_name']})",
        template="plotly_white",
        color_discrete_sequence=["#2A9D8F"],
    )
    fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
        xaxis_title="Importance Score",
        yaxis_title="",
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar & Page Rendering Helpers
# ---------------------------------------------------------------------------
def render_sidebar(
    bundle: Dict[str, Any], options: Dict[str, Any], val_df: pd.DataFrame
) -> Dict[str, Any]:
    """Render sidebar controls and return selected filter parameters."""
    st.sidebar.markdown("## Forecast Controls")
    st.sidebar.markdown(
        f"""
        <div class="sidebar-model-card">
            <div class="sidebar-model-row">
                <span class="sidebar-model-key">Active Model</span>
                <span class="sidebar-model-val">{bundle['model_name']}</span>
            </div>
            <div class="sidebar-model-row">
                <span class="sidebar-model-key">Trained</span>
                <span class="sidebar-model-val">{bundle.get('trained_at', 'N/A')}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("### Data Filters")

    store_id = st.sidebar.selectbox("Store", [ALL_LABEL] + options["stores"])
    cat_id = st.sidebar.selectbox("Category", [ALL_LABEL] + options["categories"])

    if cat_id == ALL_LABEL:
        dept_choices = [ALL_LABEL] + options["all_depts"]
    else:
        dept_choices = [ALL_LABEL] + options["cat_to_depts"].get(cat_id, [])
    dept_id = st.sidebar.selectbox("Department", dept_choices)

    # Filter available items based on current store/cat/dept selection
    item_mask = pd.Series(True, index=val_df.index)
    if store_id != ALL_LABEL:
        item_mask &= val_df["store_id"] == store_id
    if cat_id != ALL_LABEL:
        item_mask &= val_df["cat_id"] == cat_id
    if dept_id != ALL_LABEL:
        item_mask &= val_df["dept_id"] == dept_id
    item_choices = [ALL_LABEL] + sorted(val_df.loc[item_mask, "item_id"].unique().tolist())
    item_id = st.sidebar.selectbox("Product (Item ID)", item_choices)

    st.sidebar.markdown("### Forecast Settings")
    horizon_days = st.sidebar.radio(
        "Forecast Horizon",
        options=[7, 28],
        index=1,
        format_func=lambda d: f"{d}-Day",
        horizontal=True,
    )
    lookback_days = st.sidebar.slider(
        "Historical Lookback (days)",
        min_value=30,
        max_value=180,
        value=90,
        step=15,
    )

    return {
        "store_id": store_id,
        "cat_id": cat_id,
        "dept_id": dept_id,
        "item_id": item_id,
        "horizon_days": horizon_days,
        "lookback_days": lookback_days,
    }


def scope_label(params: Dict[str, Any]) -> str:
    parts = []
    if params["store_id"] != ALL_LABEL:
        parts.append(params["store_id"])
    if params["item_id"] != ALL_LABEL:
        parts.append(params["item_id"])
    elif params["dept_id"] != ALL_LABEL:
        parts.append(params["dept_id"])
    elif params["cat_id"] != ALL_LABEL:
        parts.append(params["cat_id"])
    return " | ".join(parts) if parts else "All Stores & Products"


def main() -> None:
    st.set_page_config(
        page_title="Retail Sales Forecasting Dashboard",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # High-contrast, theme-safe typography & card polish
    st.markdown(
        """
        <style>
        /* Layout & Typography */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
            max-width: 1440px;
        }
        h1 {
            font-size: 2rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem !important;
        }
        h2 {
            font-size: 1.35rem !important;
            font-weight: 650 !important;
            margin-top: 0.75rem !important;
            margin-bottom: 0.5rem !important;
        }
        h3 {
            font-size: 1.05rem !important;
            font-weight: 600 !important;
            margin-top: 1rem !important;
            margin-bottom: 0.4rem !important;
        }

        /* High-Contrast Light KPI Cards (readable in both light & dark themes) */
        [data-testid="stMetric"] {
            background-color: #ffffff !important;
            color: #111111 !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 10px !important;
            padding: 16px 18px !important;
            min-height: 112px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 4px;
        }
        [data-testid="stMetric"] [data-testid="stMetricLabel"],
        [data-testid="stMetric"] [data-testid="stMetricLabel"] *,
        [data-testid="stMetric"] [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] p {
            color: #222222 !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.015em;
            line-height: 1.35;
            opacity: 1 !important;
            white-space: normal !important;
        }
        [data-testid="stMetric"] [data-testid="stMetricValue"],
        [data-testid="stMetric"] [data-testid="stMetricValue"] *,
        [data-testid="stMetric"] [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p {
            color: #111111 !important;
            font-size: 1.60rem !important;
            font-weight: 700 !important;
            line-height: 1.25;
            opacity: 1 !important;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stMetric"] [data-testid="stMetricDelta"],
        [data-testid="stMetric"] [data-testid="stMetricDelta"] *,
        [data-testid="stMetric"] [data-testid="stMetricDelta"] [data-testid="stMarkdownContainer"] p {
            color: #374151 !important;
            font-size: 0.80rem !important;
            font-weight: 600 !important;
            line-height: 1.25;
            opacity: 1 !important;
        }
        [data-testid="stMetric"] [data-testid="stMetricDelta"] svg {
            fill: #374151 !important;
            stroke: #374151 !important;
        }

        /* Consistent Sidebar Controls & Model Info Card */
        section[data-testid="stSidebar"] .block-container,
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
            padding-bottom: 1.5rem;
        }
        section[data-testid="stSidebar"] h2 {
            font-size: 1.2rem !important;
            font-weight: 700 !important;
            margin-top: 0 !important;
            margin-bottom: 0.6rem !important;
        }
        section[data-testid="stSidebar"] h3 {
            font-size: 0.82rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.85;
            margin-top: 1.1rem !important;
            margin-bottom: 0.45rem !important;
            padding-top: 0.75rem;
            border-top: 1px solid rgba(148, 163, 184, 0.35);
        }
        section[data-testid="stSidebar"] div[data-testid="stSelectbox"],
        section[data-testid="stSidebar"] div[data-testid="stRadio"],
        section[data-testid="stSidebar"] div[data-testid="stSlider"] {
            margin-bottom: 0.35rem;
        }
        section[data-testid="stSidebar"] label p {
            font-size: 0.85rem !important;
            font-weight: 600 !important;
        }
        .sidebar-model-card {
            background-color: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 0.5rem;
        }
        .sidebar-model-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            font-size: 0.80rem;
            line-height: 1.6;
        }
        .sidebar-model-key {
            color: #475569;
            font-weight: 600;
        }
        .sidebar-model-val {
            color: #0f172a;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.76rem;
        }

        /* Tabs spacing & readability */
        button[data-baseweb="tab"] p {
            font-size: 0.92rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stPlotlyChart"] {
            width: 100% !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Retail Sales Forecasting Dashboard")
    st.caption(
        "M5 Walmart Daily Sales • Chronological Validation • "
        "Powered by trained scikit-learn / XGBoost pipeline"
    )

    # Load model & data with clean error handling
    try:
        bundle = load_model_bundle(str(BEST_MODEL_PATH))
    except Exception as exc:
        st.error(f"Failed to load trained model: {exc}")
        st.stop()

    try:
        val_df = load_validation_data(str(VAL_PARQUET))
    except Exception as exc:
        st.error(f"Failed to load validation dataset: {exc}")
        st.stop()

    options = get_filter_options(val_df)
    params = render_sidebar(bundle, options, val_df)
    current_scope = scope_label(params)

    # Filter validation set & run live inference for the selected horizon
    scoped_val = filter_validation_df(
        val_df, params["store_id"], params["cat_id"], params["dept_id"], params["item_id"]
    )
    if scoped_val.empty:
        st.warning("No records match the selected filters. Adjust your sidebar selections.")
        st.stop()

    horizon_days = params["horizon_days"]
    min_val_d = int(scoped_val["d_num"].min())
    horizon_val = scoped_val[scoped_val["d_num"] < min_val_d + horizon_days].copy()
    horizon_val["predicted_sales"] = predict_sales(horizon_val, bundle)

    # Aggregate daily actual vs predicted
    val_daily = (
        horizon_val.groupby(["d_num", "date"], as_index=False)[["sales", "predicted_sales"]]
        .sum()
        .rename(columns={"sales": "actual_sales"})
        .sort_values("d_num")
        .reset_index(drop=True)
    )
    val_daily["error"] = val_daily["predicted_sales"] - val_daily["actual_sales"]
    val_daily["abs_error"] = val_daily["error"].abs()

    item_metrics = compute_metrics(
        horizon_val["sales"].to_numpy(), horizon_val["predicted_sales"].to_numpy()
    )
    daily_metrics = compute_metrics(
        val_daily["actual_sales"].to_numpy(), val_daily["predicted_sales"].to_numpy()
    )

    total_actual = float(val_daily["actual_sales"].sum())
    total_pred = float(val_daily["predicted_sales"].sum())
    if total_actual > 0:
        bias_pct_str = f"{((total_pred - total_actual) / total_actual * 100.0):+.2f}% vs actual"
    else:
        bias_pct_str = "N/A (0 actual sales)"

    wape_val = daily_metrics["WAPE"]
    wape_display = f"{wape_val:.2f}%" if np.isfinite(wape_val) else "N/A"

    # Top KPI row
    st.markdown(f"**Scope:** `{current_scope}` • **Horizon:** Next `{horizon_days}` days")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Actual Sales (units)", f"{total_actual:,.0f}")
    k2.metric(
        "Predicted Sales (units)",
        f"{total_pred:,.0f}",
        delta=bias_pct_str,
        delta_color="off",
    )
    k3.metric("Daily Aggregate WAPE", wape_display)
    k4.metric("Item-Day MAE", f"{item_metrics['MAE']:.4f}")
    k5.metric("Item-Day RMSE", f"{item_metrics['RMSE']:.4f}")

    # Warn when zero or very low actual sales make percentage metrics unreliable
    low_sales_threshold = max(LOW_SALES_TOTAL_THRESHOLD, float(horizon_days))
    if total_actual <= 0:
        st.warning(
            "Total actual sales for this selection are **0 units**. "
            "Percentage metrics (**WAPE** and bias %) are undefined and displayed as **N/A**. "
            "Use **MAE** and **RMSE** (unit error) to evaluate forecast accuracy."
        )
    elif total_actual < low_sales_threshold:
        st.warning(
            f"Low actual sales volume (**{total_actual:,.0f} units** over {horizon_days} days). "
            "Percentage metrics like **WAPE** can appear unusually high or unstable on "
            "sparse/intermittent demand. Rely on **MAE** and **RMSE** (unit error) instead."
        )

    # Load historical daily sales lazily for history & forecast timeline
    hist_df = load_historical_daily(
        str(TRAIN_PARQUET),
        params["lookback_days"],
        params["store_id"],
        params["cat_id"],
        params["dept_id"],
        params["item_id"],
    )

    # Tabs
    tab_overview, tab_history, tab_forecast, tab_models = st.tabs(
        [
            "Sales Overview",
            "Historical Sales",
            "Forecast & Comparison",
            "Model Performance",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Sales Overview
    # ------------------------------------------------------------------
    with tab_overview:
        st.plotly_chart(
            plot_sales_overview(
                val_daily,
                f"Daily Actual vs Predicted Sales — {current_scope} ({horizon_days} days)",
            ),
            width="stretch",
        )

        c_left, c_right = st.columns(2)
        with c_left:
            store_agg = (
                horizon_val.groupby("store_id", as_index=False)[["sales", "predicted_sales"]]
                .sum()
                .sort_values("sales", ascending=False)
            )
            fig_store = px.bar(
                store_agg,
                x="store_id",
                y="sales",
                title="Sales by Store (Selected Horizon)",
                template="plotly_white",
                color_discrete_sequence=["#4C78A8"],
                text_auto=".2s",
            )
            fig_store.update_layout(height=340, xaxis_title="Store", yaxis_title="Units Sold")
            st.plotly_chart(fig_store, width="stretch")

        with c_right:
            cat_agg = (
                horizon_val.groupby("cat_id", as_index=False)["sales"]
                .sum()
                .sort_values("sales", ascending=False)
            )
            fig_cat = px.pie(
                cat_agg,
                names="cat_id",
                values="sales",
                hole=0.45,
                title="Sales Share by Category",
                template="plotly_white",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_cat.update_layout(height=340)
            st.plotly_chart(fig_cat, width="stretch")

        st.subheader("Top 10 Selling Products (Selected Scope)")
        top_products = (
            horizon_val.groupby(["item_id", "dept_id", "cat_id"], as_index=False)[
                ["sales", "predicted_sales"]
            ]
            .sum()
            .sort_values("sales", ascending=False)
            .head(10)
            .rename(
                columns={
                    "item_id": "Item ID",
                    "dept_id": "Department",
                    "cat_id": "Category",
                    "sales": "Actual Sales",
                    "predicted_sales": "Predicted Sales",
                }
            )
        )
        top_products["Predicted Sales"] = top_products["Predicted Sales"].round(1)
        st.dataframe(top_products, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Tab 2: Historical Sales
    # ------------------------------------------------------------------
    with tab_history:
        if hist_df.empty:
            st.info(
                "Historical parquet file is unavailable or returned no rows for the current filter."
            )
        else:
            st.plotly_chart(
                plot_historical_sales(
                    hist_df,
                    f"Historical Daily Sales — {current_scope} (Last {params['lookback_days']} Days)",
                ),
                width="stretch",
            )

            h_left, h_right = st.columns(2)
            with h_left:
                dow_df = hist_df.copy()
                dow_df["dow_idx"] = dow_df["date"].dt.day_of_week
                dow_agg = dow_df.groupby("dow_idx", as_index=False)["sales"].mean()
                dow_agg["day_name"] = dow_agg["dow_idx"].map(lambda i: DOW_NAMES[i])
                fig_dow = px.bar(
                    dow_agg,
                    x="day_name",
                    y="sales",
                    title="Average Daily Sales by Day of Week",
                    template="plotly_white",
                    color_discrete_sequence=["#2A9D8F"],
                )
                fig_dow.update_layout(
                    height=320, xaxis_title="Day of Week", yaxis_title="Avg Units Sold"
                )
                st.plotly_chart(fig_dow, width="stretch")

            with h_right:
                st.subheader("Historical Summary Statistics")
                hist_stats = pd.DataFrame(
                    {
                        "Metric": [
                            "Date Range",
                            "Total Days",
                            "Total Units Sold",
                            "Daily Average",
                            "Daily Median",
                            "Peak Day Sales",
                            "Lowest Day Sales",
                        ],
                        "Value": [
                            f"{hist_df['date'].min().date()} to {hist_df['date'].max().date()}",
                            f"{len(hist_df):,}",
                            f"{hist_df['sales'].sum():,.0f}",
                            f"{hist_df['sales'].mean():,.1f}",
                            f"{hist_df['sales'].median():,.1f}",
                            f"{hist_df['sales'].max():,.0f}",
                            f"{hist_df['sales'].min():,.0f}",
                        ],
                    }
                )
                st.dataframe(hist_stats, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Tab 3: Forecast & Actual vs Predicted Comparison
    # ------------------------------------------------------------------
    with tab_forecast:
        with st.spinner(f"Generating recursive {horizon_days}-day future forecast..."):
            future_df, was_sampled = generate_future_forecast(
                scoped_val, bundle, horizon_days=horizon_days, max_series=1000
            )

        if was_sampled:
            st.info(
                "Note: For fast interactive performance on broad selections, the recursive "
                "future forecast is computed from the top 1,000 series by recent volume and "
                "scaled proportionally to the full selected scope."
            )

        st.plotly_chart(
            plot_forecast_timeline(hist_df, val_daily, future_df, horizon_days),
            width="stretch",
        )

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.subheader(f"Actual vs Predicted ({horizon_days}-Day Validation)")
            display_val = val_daily[["date", "actual_sales", "predicted_sales", "error"]].copy()
            display_val["date"] = display_val["date"].dt.strftime("%Y-%m-%d")
            display_val["predicted_sales"] = display_val["predicted_sales"].round(2)
            display_val["error"] = display_val["error"].round(2)
            st.dataframe(display_val, width="stretch", hide_index=True)

            val_csv = display_val.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download {horizon_days}-Day Actual vs Predicted CSV",
                data=val_csv,
                file_name=f"actual_vs_predicted_{horizon_days}d.csv",
                mime="text/csv",
            )

        with f_col2:
            st.subheader(f"Future {horizon_days}-Day Forecast (Recursive)")
            display_fut = future_df.copy()
            display_fut["date"] = pd.to_datetime(display_fut["date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(display_fut, width="stretch", hide_index=True)

            fut_csv = display_fut.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download {horizon_days}-Day Future Forecast CSV",
                data=fut_csv,
                file_name=f"future_forecast_{horizon_days}d.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # Tab 4: Model Performance
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader("Saved Model Evaluation Metrics")
        val_meta = bundle.get("validation_metrics", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Winning Model", bundle["model_name"])
        m2.metric("Validation MAE", f"{val_meta.get('MAE', float('nan')):.4f}")
        m3.metric("Validation RMSE", f"{val_meta.get('RMSE', float('nan')):.4f}")
        m4.metric("Validation WAPE", f"{val_meta.get('WAPE', float('nan')):.2f}%")

        comp_df = load_model_comparison(str(COMPARISON_CSV_PATH))
        p_left, p_right = st.columns(2)
        with p_left:
            if comp_df is not None and not comp_df.empty:
                st.plotly_chart(plot_model_comparison(comp_df), width="stretch")
                st.dataframe(
                    comp_df[["model", "MAE", "RMSE", "WAPE", "train_time_sec", "model_size_mb"]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("`outputs/model_comparison.csv` not found.")

        with p_right:
            imp_fig = plot_feature_importances(bundle, top_n=15)
            if imp_fig is not None:
                st.plotly_chart(imp_fig, width="stretch")
            else:
                st.info("Feature importances are not available for the loaded model.")

        report_text = load_text_report(str(REPORT_PATH))
        if report_text:
            with st.expander("View Full Training & Evaluation Report"):
                st.code(report_text, language="text")


if __name__ == "__main__":
    main()
