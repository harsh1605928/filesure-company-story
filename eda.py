"""Automated Exploratory Data Analysis (EDA) engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.data_loader import get_column_types


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    types = get_column_types(df)
    if not types["numeric"]:
        return pd.DataFrame()
    num = df[types["numeric"]]
    desc = num.describe().T
    desc["median"] = num.median()
    desc["skewness"] = num.skew()
    desc["missing"] = num.isna().sum()
    desc["iqr"] = desc["75%"] - desc["25%"]
    cols = ["count", "missing", "mean", "median", "std", "min", "25%", "75%", "max", "iqr", "skewness"]
    return desc[cols].round(3)


def compute_missing_analysis(df: pd.DataFrame) -> pd.DataFrame:
    total = max(len(df), 1)
    missing = df.isna().sum()
    result = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing Count": missing.values,
            "Missing %": np.round(missing.values / total * 100, 2),
            "Data Type": [str(df[c].dtype) for c in missing.index],
        }
    )
    return result.sort_values("Missing Count", ascending=False).reset_index(drop=True)


def compute_correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    types = get_column_types(df)
    if len(types["numeric"]) < 2:
        return pd.DataFrame()
    return df[types["numeric"]].corr(method=method).round(3)


def detect_outliers_iqr(df: pd.DataFrame, multiplier: float = 1.5) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    types = get_column_types(df)
    summary_rows: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}

    for col in types["numeric"]:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        count = int(mask.sum())
        pct = round(count / max(len(s), 1) * 100, 2)
        summary_rows.append(
            {
                "Column": col,
                "Outlier Count": count,
                "Outlier %": pct,
                "Lower Fence": round(lower, 3),
                "Upper Fence": round(upper, 3),
                "Min": round(float(s.min()), 3),
                "Max": round(float(s.max()), 3),
            }
        )
        details[col] = {
            "count": count,
            "pct": pct,
            "lower": lower,
            "upper": upper,
            "indices": df.index[mask].tolist(),
        }

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("Outlier Count", ascending=False).reset_index(drop=True)
    return summary_df, details


def compute_categorical_summary(df: pd.DataFrame, max_cols: int = 8) -> dict[str, pd.DataFrame]:
    types = get_column_types(df)
    summaries: dict[str, pd.DataFrame] = {}
    for col in types["categorical"][:max_cols]:
        vc = df[col].fillna("(Missing)").astype(str).value_counts().head(12)
        pct = np.round(vc.values / max(len(df), 1) * 100, 2)
        summaries[col] = pd.DataFrame({"Category": vc.index, "Count": vc.values, "Share %": pct})
    return summaries


def find_key_columns(df: pd.DataFrame) -> dict[str, str | None]:
    cols = list(df.columns)
    lower_map = {c: str(c).lower() for c in cols}
    types = get_column_types(df)

    def _match(candidates: list[str], pool: list[str]) -> str | None:
        for cand in candidates:
            for c in pool:
                if cand in lower_map[c]:
                    return c
        return None

    return {
        "date": types["datetime"][0] if types["datetime"] else _match(["date", "month", "year", "time"], cols),
        "revenue": _match(["revenue", "sales", "amount", "total", "gmv", "income", "price", "spend"], types["numeric"]),
        "profit": _match(["profit", "margin", "net_income", "ebitda"], types["numeric"]),
        "quantity": _match(["quantity", "qty", "units", "volume", "count"], types["numeric"]),
        "rating": _match(["rating", "score", "nps", "satisfaction"], types["numeric"]),
        "product": _match(["product", "item", "sku", "service", "plan"], types["categorical"]),
        "category": _match(["category", "segment", "department", "type", "group"], types["categorical"]),
        "region": _match(["region", "country", "city", "state", "market", "area", "zone"], types["categorical"]),
    }


def generate_factual_highlights(df: pd.DataFrame) -> list[str]:
    highlights: list[str] = []
    rows, cols = df.shape
    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())
    highlights.append(
        f"Dataset contains {rows:,} rows and {cols} columns ({missing_total:,} missing cells, {dup_total:,} duplicate rows)."
    )

    keys = find_key_columns(df)
    rev_col = keys["revenue"]
    if rev_col and rev_col in df.columns:
        total_rev = float(df[rev_col].sum(skipna=True))
        avg_rev = float(df[rev_col].mean(skipna=True))
        highlights.append(
            f"Total '{rev_col}' is {total_rev:,.2f} with an average of {avg_rev:,.2f} per record."
        )

    prof_col = keys["profit"]
    if prof_col and prof_col in df.columns:
        total_prof = float(df[prof_col].sum(skipna=True))
        if rev_col and df[rev_col].sum(skipna=True):
            margin = total_prof / float(df[rev_col].sum(skipna=True)) * 100
            highlights.append(f"Total '{prof_col}' is {total_prof:,.2f} (overall margin: {margin:.1f}%).")
        else:
            highlights.append(f"Total '{prof_col}' is {total_prof:,.2f}.")

    prod_col = keys["product"]
    if prod_col and rev_col and prod_col in df.columns and rev_col in df.columns:
        grouped = df.groupby(prod_col, dropna=True)[rev_col].sum().sort_values(ascending=False)
        if not grouped.empty:
            top_name = grouped.index[0]
            top_val = float(grouped.iloc[0])
            share = top_val / max(float(grouped.sum()), 1e-9) * 100
            highlights.append(
                f"Top '{prod_col}' by '{rev_col}' is '{top_name}' at {top_val:,.2f} ({share:.1f}% of total)."
            )

    reg_col = keys["region"]
    if reg_col and rev_col and reg_col in df.columns and rev_col in df.columns:
        grouped = df.groupby(reg_col, dropna=True)[rev_col].sum().sort_values(ascending=False)
        if not grouped.empty:
            top_reg = grouped.index[0]
            top_val = float(grouped.iloc[0])
            highlights.append(f"Best-performing '{reg_col}' is '{top_reg}' generating {top_val:,.2f} in '{rev_col}'.")

    corr = compute_correlation_matrix(df)
    if not corr.empty:
        best_pair: tuple[str, str, float] | None = None
        cols_list = list(corr.columns)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                val = corr.iloc[i, j]
                if pd.notna(val) and (best_pair is None or abs(float(val)) > abs(best_pair[2])):
                    best_pair = (cols_list[i], cols_list[j], float(val))
        if best_pair and abs(best_pair[2]) >= 0.35:
            direction = "positive" if best_pair[2] > 0 else "negative"
            highlights.append(
                f"Strongest numeric correlation is {direction} ({best_pair[2]:.2f}) between '{best_pair[0]}' and '{best_pair[1]}'."
            )

    outlier_df, _ = detect_outliers_iqr(df)
    if not outlier_df.empty and outlier_df["Outlier Count"].sum() > 0:
        top_out = outlier_df.iloc[0]
        if int(top_out["Outlier Count"]) > 0:
            highlights.append(
                f"Column '{top_out['Column']}' has the most IQR outliers: {int(top_out['Outlier Count'])} rows ({top_out['Outlier %']:.1f}%)."
            )

    return highlights
