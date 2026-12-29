"""Gemini AI Data Analyst engine with safe Python execution and deterministic local fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd

from core.config import DEFAULT_GEMINI_MODEL
from core.data_loader import get_column_types
from core.eda import (
    compute_correlation_matrix,
    detect_outliers_iqr,
    find_key_columns,
    generate_factual_highlights,
)
from core.ml_lab import forecast_time_series, run_isolation_forest

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}

FORBIDDEN_PATTERNS = [
    r"\bimport\b", r"__", r"\bopen\s*\(", r"\beval\s*\(", r"\bexec\s*\(",
    r"\bcompile\s*\(", r"\bglobals\s*\(", r"\blocals\s*\(", r"\bgetattr\s*\(",
    r"\bsetattr\s*\(", r"\bdelattr\s*\(", r"\bos\.", r"\bsys\.",
    r"\bsubprocess\.", r"\.to_csv\s*\(", r"\.to_excel\s*\(", r"\.to_pickle\s*\(",
]


def _validate_generated_code(code: str) -> None:
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, code):
            raise ValueError(f"Generated code blocked by safety validator (matched pattern: {pat}).")


def _safe_exec_pandas(df: pd.DataFrame, code: str) -> tuple[Any, pd.DataFrame | None]:
    _validate_generated_code(code)
    local_env: dict[str, Any] = {"df": df.copy(), "pd": pd, "np": np, "result": None, "result_df": None}
    exec(code, {"__builtins__": SAFE_BUILTINS}, local_env)
    return local_env.get("result"), local_env.get("result_df")


def _schema_summary_text(df: pd.DataFrame) -> str:
    lines = [f"Shape: {df.shape[0]} rows x {df.shape[1]} columns", "Columns:"]
    for col in df.columns:
        lines.append(
            f"- {col} ({df[col].dtype}): {df[col].nunique(dropna=True)} unique, "
            f"{df[col].isna().sum()} missing, samples={df[col].dropna().unique()[:4].tolist()}"
        )
    return "\n".join(lines)


def _format_result_for_prompt(result: Any, result_df: pd.DataFrame | None) -> str:
    parts = []
    if result is not None:
        if isinstance(result, pd.DataFrame):
            parts.append(result.head(20).to_string(index=False))
        elif isinstance(result, pd.Series):
            parts.append(result.head(20).to_string())
        else:
            parts.append(str(result))
    if isinstance(result_df, pd.DataFrame) and not result_df.empty:
        parts.append("Result Table:\n" + result_df.head(20).to_string(index=False))
    return "\n\n".join(parts) if parts else "No computed output."


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def _build_gemini_client(api_key: str):
    from google import genai  # type: ignore

    return genai.Client(api_key=api_key)


def test_gemini_connection(api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> tuple[bool, str]:
    if not api_key or len(api_key.strip()) < 10:
        return False, "Please enter a valid Gemini API key."
    try:
        client = _build_gemini_client(api_key.strip())
        resp = client.models.generate_content(model=model, contents="Reply with OK only.")
        return True, f"Connected ({model}): {(getattr(resp, 'text', '') or 'OK').strip()[:40]}"
    except Exception as exc:
        return False, f"Gemini connection failed: {exc}"


def ask_data_analyst(
    df: pd.DataFrame,
    question: str,
    *,
    history: list[dict[str, Any]] | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    effective_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if effective_key and effective_key != "your_gemini_api_key_here":
        try:
            return _ask_with_gemini(df, question, history or [], effective_key, model)
        except Exception as exc:
            fallback = _ask_local_engine(df, question)
            fallback["explanation"] = (
                f"Note: Gemini API unavailable ({exc}). Answered using the verified local Python engine.\n\n"
                + fallback.get("explanation", "")
            )
            fallback["mode"] = "local (fallback)"
            return fallback
    return _ask_local_engine(df, question)


def _ask_with_gemini(
    df: pd.DataFrame,
    question: str,
    history: list[dict[str, Any]],
    api_key: str,
    model: str,
) -> dict[str, Any]:
    client = _build_gemini_client(api_key)
    schema = _schema_summary_text(df)
    history_snippet = "\n".join(
        f"{m['role'].upper()}: {str(m['content'])[:300]}"
        for m in history[-6:]
        if m.get("role") in ("user", "assistant")
    )

    plan_prompt = f"""You are DataGenius AI, a senior data scientist.
Given the user's question and pandas DataFrame `df` schema, produce a STRICT JSON object with:
- "python_code": safe pandas/numpy code (NO imports, NO file/network access) using `df` (already loaded), `pd`, and `np`. Store the main computed answer in variable `result` and optionally a clean summary table in `result_df` (DataFrame).
- "explanation_plan": brief 1-2 sentence explanation of which columns and calculation you are using.
- "chart_spec": null or an object with keys from: "type" (bar|line|pie|scatter|histogram|heatmap|box), "x", "y", "color" (optional), "agg" (sum|mean|count), "title", "freq" (optional, e.g. "ME").

Use exact column names from the schema. Never invent values.
For pandas 3.x compatibility, use freq="ME" instead of "M" for month-end resampling.

Schema:
{schema}

Recent conversation:
{history_snippet or '(none)'}

User question: {question}

Respond with JSON only."""

    plan_resp = client.models.generate_content(model=model, contents=plan_prompt)
    plan_json = _extract_json_block(plan_resp.text or "")

    python_code = str(plan_json.get("python_code", "")).strip()
    chart_spec = plan_json.get("chart_spec")
    explanation_plan = str(plan_json.get("explanation_plan", "")).strip()
    if not python_code:
        raise ValueError("Gemini did not produce executable analysis code.")

    result, result_df = _safe_exec_pandas(df, python_code)
    computed_text = _format_result_for_prompt(result, result_df)

    synth_prompt = f"""You are DataGenius AI. Answer the user's question clearly and concisely using ONLY the verified Python output below.
NEVER invent or extrapolate any numbers not present in the computed output.
Format numbers cleanly with commas and 2 decimals where appropriate.
Distinguish observed facts from brief business takeaways.

User question: {question}
Calculation method: {explanation_plan}
Verified Python output:
{computed_text}
"""
    synth_resp = client.models.generate_content(model=model, contents=synth_prompt)
    table_df = result_df if isinstance(result_df, pd.DataFrame) else (result if isinstance(result, pd.DataFrame) else None)
    return {
        "answer": (synth_resp.text or "").strip(),
        "explanation": explanation_plan or "Computed directly on the uploaded dataset using Gemini-planned Python.",
        "code": python_code,
        "chart_spec": chart_spec if isinstance(chart_spec, dict) else None,
        "table": table_df.head(25) if isinstance(table_df, pd.DataFrame) else None,
        "mode": f"gemini ({model})",
    }


def _match_mentioned_column(q_lower: str, cols: list[str]) -> str | None:
    for col in sorted(cols, key=lambda c: len(str(c)), reverse=True):
        c_low = str(col).lower()
        if c_low in q_lower or c_low.replace("_", " ") in q_lower:
            return col
    return None


def _ask_local_engine(df: pd.DataFrame, question: str) -> dict[str, Any]:
    q = question.strip().lower()
    types = get_column_types(df)
    keys = find_key_columns(df)
    num_cols = types["numeric"]
    cat_cols = types["categorical"]

    metric_col = _match_mentioned_column(q, num_cols) or keys["revenue"] or (num_cols[0] if num_cols else None)
    if "profit" in q and keys["profit"]:
        metric_col = keys["profit"]
    elif ("rating" in q or "satisfaction" in q or "nps" in q) and keys["rating"]:
        metric_col = keys["rating"]
    elif ("quantity" in q or "units" in q or "volume" in q) and keys["quantity"]:
        metric_col = keys["quantity"]

    group_col = _match_mentioned_column(q, cat_cols)
    if not group_col:
        if "region" in q or "country" in q or "market" in q:
            group_col = keys["region"]
        elif "product" in q or "item" in q:
            group_col = keys["product"]
        elif "category" in q or "segment" in q:
            group_col = keys["category"]
        elif "channel" in q:
            group_col = next((c for c in cat_cols if "channel" in c.lower()), None)

    if any(k in q for k in ("missing", "null", "nan", "duplicate", "clean", "quality")):
        miss_series = df.isna().sum()
        miss_df = miss_series[miss_series > 0].sort_values(ascending=False).reset_index()
        miss_df.columns = ["Column", "Missing Count"]
        miss_df["Missing %"] = (miss_df["Missing Count"] / max(len(df), 1) * 100).round(2)
        total_miss = int(miss_series.sum())
        dups = int(df.duplicated().sum())
        lines = [
            "### Data Quality Audit",
            f"- **Total Rows:** `{len(df):,}` | **Total Columns:** `{df.shape[1]}`",
            f"- **Total Missing Cells:** `{total_miss:,}` across `{len(miss_df)}` column(s)",
            f"- **Exact Duplicate Rows:** `{dups:,}`",
        ]
        if not miss_df.empty:
            top_col = miss_df.iloc[0]
            lines.append(f"- **Most affected column:** `{top_col['Column']}` ({int(top_col['Missing Count'])} missing, {top_col['Missing %']:.2f}%).")
        else:
            lines.append("- No missing values detected in this dataset.")
        return {
            "answer": "\n".join(lines),
            "explanation": "Scanned every cell using `df.isna().sum()` and exact row duplicates using `df.duplicated().sum()`.",
            "code": "missing_by_col = df.isna().sum()\nduplicate_rows = df.duplicated().sum()",
            "chart_spec": None,
            "table": miss_df if not miss_df.empty else None,
            "mode": "local",
        }

    if any(k in q for k in ("predict", "forecast", "future", "next month", "projection")):
        date_col = keys["date"]
        if date_col and metric_col:
            try:
                fc = forecast_time_series(df, date_col, metric_col, periods=6, freq="ME")
                f_df = fc["forecast_df"].copy()
                f_df[date_col] = pd.to_datetime(f_df[date_col]).dt.strftime("%Y-%m")
                trend_word = "upward" if fc["slope_per_period"] > 0 else "downward"
                answer = (
                    f"### 6-Month Forecast for `{metric_col}`\n"
                    f"- **Projected 6-Month Total:** `{fc['total_forecast']:,.2f}`\n"
                    f"- **Trend Slope:** `{fc['slope_per_period']:+,.2f}` per month ({trend_word} trend)\n"
                    f"- **Historical Model Fit (R²):** `{fc['r2_fit']:.3f}`\n\n"
                    "Use the **ML Lab** page to customize forecast horizon, compare regression models, or train on additional features."
                )
                return {
                    "answer": answer,
                    "explanation": f"Aggregated `{metric_col}` monthly by `{date_col}` and fit a Linear Regression trend/seasonality model.",
                    "code": f"forecast = forecast_time_series(df, '{date_col}', '{metric_col}', periods=6, freq='ME')",
                    "chart_spec": None,
                    "forecast_bundle": {"bundle": fc, "date_col": date_col, "target_col": metric_col},
                    "table": f_df,
                    "mode": "local",
                }
            except Exception as exc:
                return {"answer": f"Could not generate a time-series forecast: {exc}", "explanation": "Tried resampling by the detected date column.", "code": f"forecast_time_series(df, '{date_col}', '{metric_col}')", "chart_spec": None, "table": None, "mode": "local"}

    if any(k in q for k in ("anomal", "unusual", "outlier", "fraud", "suspicious", "spike")):
        if num_cols:
            feats = num_cols[: min(6, len(num_cols))]
            iso = run_isolation_forest(df, feats, contamination=0.05)
            iqr_df, _ = detect_outliers_iqr(df)
            lines = [
                "### Anomaly & Outlier Detection",
                f"- **Isolation Forest Flagged:** `{iso['anomaly_count']:,}` unusual records (`{iso['anomaly_pct']:.2f}%` of dataset) across features `{', '.join(feats)}`.",
            ]
            if not iqr_df.empty and iqr_df["Outlier Count"].sum() > 0:
                top_o = iqr_df.iloc[0]
                lines.append(f"- **Top Univariate IQR Outlier Column:** `{top_o['Column']}` ({int(top_o['Outlier Count'])} rows outside [{top_o['Lower Fence']}, {top_o['Upper Fence']}]).")
            lines.append("- Review the lowest `anomaly_score` rows in the table below (most unusual first).")
            return {
                "answer": "\n".join(lines),
                "explanation": "Ran Isolation Forest (`contamination=0.05`) on standardized numeric columns plus univariate IQR fences.",
                "code": f"iso = run_isolation_forest(df, {feats}, contamination=0.05)",
                "chart_spec": {"type": "box", "x": group_col or keys["category"], "y": metric_col, "title": f"Outlier Distribution of {metric_col}"} if metric_col else None,
                "table": iso["anomalies_df"].head(15),
                "mode": "local",
            }

    if any(k in q for k in ("trend", "monthly", "over time", "timeline", "growth", "season")):
        date_col = keys["date"]
        if date_col and metric_col:
            ts = df[[date_col, metric_col]].copy()
            ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
            monthly = ts.dropna().set_index(date_col).resample("ME")[metric_col].sum()
            if not monthly.empty:
                tbl = monthly.reset_index()
                tbl[date_col] = tbl[date_col].dt.strftime("%Y-%m")
                tbl["MoM Change %"] = (tbl[metric_col].pct_change() * 100).round(2)
                answer = (
                    f"### Monthly `{metric_col}` Trend\n"
                    f"- **Periods Analyzed:** `{len(monthly)}` months\n"
                    f"- **Peak Month:** `{monthly.idxmax().strftime('%Y-%m')}` (`{monthly.max():,.2f}`)\n"
                    f"- **Lowest Month:** `{monthly.idxmin().strftime('%Y-%m')}` (`{monthly.min():,.2f}`)\n"
                    f"- **Monthly Average:** `{monthly.mean():,.2f}`"
                )
                return {
                    "answer": answer,
                    "explanation": f"Resampled `{metric_col}` by month-end (`freq='ME'`) on `{date_col}` and computed sum + MoM % change.",
                    "code": f"monthly = df.set_index('{date_col}').resample('ME')['{metric_col}'].sum()",
                    "chart_spec": {"type": "line", "x": date_col, "y": metric_col, "agg": "sum", "freq": "ME", "title": f"Monthly {metric_col} Trend"},
                    "table": tbl,
                    "mode": "local",
                }

    if any(k in q for k in ("correlat", "relationship", "impact", "depend", "heatmap")):
        corr = compute_correlation_matrix(df)
        if not corr.empty:
            cols_l = list(corr.columns)
            pairs = sorted(
                [(cols_l[i], cols_l[j], float(corr.iloc[i, j])) for i in range(len(cols_l)) for j in range(i + 1, len(cols_l))],
                key=lambda t: abs(t[2]),
                reverse=True,
            )
            lines = ["### Strongest Numeric Correlations"] + [f"- **`{a}` ↔ `{b}`:** `{v:+.3f}`" for a, b, v in pairs[:5]]
            return {
                "answer": "\n".join(lines),
                "explanation": "Computed pairwise Pearson correlation coefficients across all numeric columns.",
                "code": "corr = df.select_dtypes(include='number').corr()",
                "chart_spec": {"type": "heatmap", "title": "Correlation Heatmap"},
                "table": corr.reset_index().rename(columns={"index": "Feature"}),
                "mode": "local",
            }

    if any(k in q for k in ("report", "summary", "overview", "insight", "describe", "tell me about")):
        highlights = generate_factual_highlights(df)
        lines = ["### Executive Dataset Summary (Verified Facts)"] + [f"- {h}" for h in highlights]
        lines.append("\nFor AI-generated recommendations and downloadable Markdown/HTML reports, visit **AI Insights**.")
        return {
            "answer": "\n".join(lines),
            "explanation": "Computed descriptive statistics, top group contributors, correlations, and IQR outliers directly from the active dataframe.",
            "code": "highlights = generate_factual_highlights(df)",
            "chart_spec": {"type": "bar", "x": keys["product"] or keys["region"], "y": metric_col, "title": f"{metric_col} Breakdown"} if metric_col and (keys["product"] or keys["region"]) else None,
            "table": None,
            "mode": "local",
        }

    if group_col and metric_col and any(k in q for k in ("top", "best", "highest", "most", "lowest", "worst", "which", "by ", "compare", "perform", "rank")):
        agg_fn = "mean" if any(k in q for k in ("avg", "average", "mean", "rating")) else "sum"
        grouped = df.groupby(group_col, dropna=True)[metric_col].agg(agg_fn).sort_values(ascending=False)
        if not grouped.empty:
            total = float(grouped.sum()) if agg_fn == "sum" else 0.0
            want_low = any(k in q for k in ("lowest", "worst", "least", "bottom"))
            winner = grouped.index[-1] if want_low else grouped.index[0]
            win_val = float(grouped.iloc[-1] if want_low else grouped.iloc[0])
            share_str = f" (`{win_val / max(total, 1e-9) * 100:.1f}%` share)" if agg_fn == "sum" and total > 0 else ""
            label_word = "Lowest" if want_low else "Top"
            tbl = grouped.reset_index().rename(columns={metric_col: f"{agg_fn.title()} {metric_col}"})
            if agg_fn == "sum" and total > 0:
                tbl["Share %"] = (tbl[f"{agg_fn.title()} {metric_col}"] / total * 100).round(2)
            return {
                "answer": f"### {label_word} `{group_col}` by {agg_fn.title()} `{metric_col}`\n- **{label_word} Performer:** **`{winner}`** with **`{win_val:,.2f}`**{share_str}\n- **Categories Evaluated:** `{len(grouped)}`",
                "explanation": f"Grouped records by `{group_col}` and aggregated `{metric_col}` using `{agg_fn}()`.",
                "code": f"df.groupby('{group_col}')['{metric_col}'].{agg_fn}().sort_values(ascending=False)",
                "chart_spec": {"type": "bar", "x": group_col, "y": metric_col, "agg": agg_fn, "title": f"{agg_fn.title()} {metric_col} by {group_col}"},
                "table": tbl.head(15),
                "mode": "local",
            }

    if metric_col and any(k in q for k in ("total", "sum", "revenue", "sales", "average", "mean", "median", "max", "min", "how much")):
        s = df[metric_col].dropna()
        return {
            "answer": f"### `{metric_col}` Metrics\n- **Total (Sum):** `{s.sum():,.2f}`\n- **Average (Mean):** `{s.mean():,.2f}`\n- **Median:** `{s.median():,.2f}`\n- **Min / Max:** `{s.min():,.2f}` / `{s.max():,.2f}`\n- **Valid Records:** `{len(s):,}`",
            "explanation": f"Calculated exact summary statistics on column `{metric_col}` after excluding NaN values.",
            "code": f"s = df['{metric_col}'].dropna()\ns.sum(), s.mean(), s.median(), s.min(), s.max()",
            "chart_spec": {"type": "histogram", "x": metric_col, "title": f"Distribution of {metric_col}"},
            "table": None,
            "mode": "local",
        }

    if any(k in q for k in ("column", "row", "shape", "size", "schema", "field")):
        return {
            "answer": f"The active dataset has **`{df.shape[0]:,}` rows** and **`{df.shape[1]}` columns**:\n\n" + ", ".join(f"`{c}`" for c in df.columns),
            "explanation": "Read dataset dimensions and column headers directly from `df.shape` and `df.columns`.",
            "code": "df.shape, list(df.columns)",
            "chart_spec": None,
            "table": None,
            "mode": "local",
        }

    highlights = generate_factual_highlights(df)
    return {
        "answer": (
            "Here are verified metrics from your dataset related to your workspace:\n\n"
            + "\n".join(f"- {h}" for h in highlights[:5])
            + "\n\n**Tip:** Try asking specific questions like *'What is the total revenue?'*, *'Which product has the highest sales?'*, *'Show monthly sales trends'*, *'Find missing values'*, *'Identify unusual transactions'*, or *'Predict future sales'*. Add a **Gemini API key** in the sidebar for fully open-ended reasoning!"
        ),
        "explanation": "Matched general exploratory overview using deterministic dataset analytics.",
        "code": "generate_factual_highlights(df)",
        "chart_spec": {"type": "bar", "x": cat_cols[0], "y": metric_col, "title": f"{metric_col} by {cat_cols[0]}"} if cat_cols and metric_col else None,
        "table": None,
        "mode": "local",
    }
