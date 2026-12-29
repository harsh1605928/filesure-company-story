"""Smart file loading, validation, schema profiling, and data cleaning utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_MB


class DataValidationError(ValueError):
    """Raised when an uploaded dataset fails validation."""


def validate_uploaded_file(file_name: str, file_bytes: bytes) -> None:
    ext = Path(file_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DataValidationError(
            f"Unsupported file format '{ext}'. Please upload a CSV (.csv) or Excel (.xlsx, .xls) file."
        )
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb == 0:
        raise DataValidationError("The uploaded file is empty.")
    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise DataValidationError(
            f"File size ({size_mb:.1f} MB) exceeds the {MAX_UPLOAD_SIZE_MB} MB limit."
        )


def _auto_parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        if pd.api.types.is_datetime64_any_dtype(result[col]):
            continue
        col_lower = str(col).lower()
        looks_like_date = any(
            token in col_lower for token in ("date", "time", "timestamp", "created_at", "updated_at", "order_dt")
        )
        if not looks_like_date:
            continue
        if result[col].dtype == object or pd.api.types.is_string_dtype(result[col]):
            sample = result[col].dropna().head(50)
            if sample.empty:
                continue
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.8:
                result[col] = pd.to_datetime(result[col], errors="coerce", format="mixed")
    return result


def load_dataframe(file_name: str, file_bytes: bytes, sheet_name: str | int | None = 0) -> pd.DataFrame:
    validate_uploaded_file(file_name, file_bytes)
    ext = Path(file_name).suffix.lower()
    buf = io.BytesIO(file_bytes)

    try:
        if ext == ".csv":
            last_err: Exception | None = None
            df: pd.DataFrame | None = None
            for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                try:
                    buf.seek(0)
                    df = pd.read_csv(buf, encoding=encoding, low_memory=False)
                    break
                except UnicodeDecodeError as exc:
                    last_err = exc
            if df is None:
                raise DataValidationError(f"Could not decode CSV file: {last_err}")
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(buf, sheet_name=sheet_name if sheet_name is not None else 0)
        else:
            raise DataValidationError(f"Unsupported file format: {ext}")
    except DataValidationError:
        raise
    except Exception as exc:
        raise DataValidationError(f"Failed to parse '{file_name}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DataValidationError("The uploaded dataset contains no rows or columns.")

    df.columns = [str(c).strip() for c in df.columns]
    df = _auto_parse_dates(df)
    return df


def list_excel_sheets(file_name: str, file_bytes: bytes) -> list[str]:
    ext = Path(file_name).suffix.lower()
    if ext not in {".xlsx", ".xls"}:
        return []
    try:
        xl = pd.ExcelFile(io.BytesIO(file_bytes))
        return [str(s) for s in xl.sheet_names]
    except Exception:
        return []


def get_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    categorical_cols = [
        c for c in df.columns
        if c not in numeric_cols and c not in datetime_cols and c not in bool_cols
    ]
    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "boolean": bool_cols,
    }


def get_dataset_profile(df: pd.DataFrame) -> dict[str, Any]:
    col_types = get_column_types(df)
    missing_cells = int(df.isna().sum().sum())
    total_cells = int(df.shape[0] * df.shape[1]) if df.shape[0] and df.shape[1] else 1
    duplicate_rows = int(df.duplicated().sum())
    mem_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": missing_cells,
        "missing_pct": round(missing_cells / total_cells * 100, 2),
        "duplicate_rows": duplicate_rows,
        "memory_mb": round(mem_mb, 3),
        "numeric_count": len(col_types["numeric"]),
        "categorical_count": len(col_types["categorical"]),
        "datetime_count": len(col_types["datetime"]),
        "col_types": col_types,
    }


def get_schema_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        sample_vals = series.dropna().unique()[:3]
        sample_str = ", ".join(str(v)[:28] for v in sample_vals)
        rows.append(
            {
                "Column": col,
                "Data Type": str(series.dtype),
                "Non-Null": int(series.notna().sum()),
                "Missing": missing,
                "Missing %": round(missing / max(len(df), 1) * 100, 1),
                "Unique Values": int(series.nunique(dropna=True)),
                "Sample Values": sample_str,
            }
        )
    return pd.DataFrame(rows)


def clean_dataset(
    df: pd.DataFrame,
    *,
    drop_duplicates: bool = False,
    numeric_strategy: str = "none",
    categorical_strategy: str = "none",
    drop_missing_rows: bool = False,
    selected_drop_cols: list[str] | None = None,
    strip_text_whitespace: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    cleaned = df.copy()
    actions: list[str] = []

    if selected_drop_cols:
        to_drop = [c for c in selected_drop_cols if c in cleaned.columns]
        if to_drop:
            cleaned = cleaned.drop(columns=to_drop)
            actions.append(f"Dropped {len(to_drop)} column(s): {', '.join(to_drop)}")

    if strip_text_whitespace:
        str_cols = [c for c in cleaned.columns if cleaned[c].dtype == object or pd.api.types.is_string_dtype(cleaned[c])]
        for col in str_cols:
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
        if str_cols:
            actions.append(f"Trimmed whitespace on {len(str_cols)} text column(s)")

    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        removed = before - len(cleaned)
        actions.append(f"Removed {removed} duplicate row(s)")

    if drop_missing_rows:
        before = len(cleaned)
        cleaned = cleaned.dropna().reset_index(drop=True)
        removed = before - len(cleaned)
        actions.append(f"Dropped {removed} row(s) containing missing values")
    else:
        types = get_column_types(cleaned)
        if numeric_strategy != "none":
            filled_cols = 0
            for col in types["numeric"]:
                if cleaned[col].isna().any():
                    if numeric_strategy == "mean":
                        val = cleaned[col].mean()
                    elif numeric_strategy == "median":
                        val = cleaned[col].median()
                    elif numeric_strategy == "zero":
                        val = 0
                    else:
                        continue
                    cleaned[col] = cleaned[col].fillna(val)
                    filled_cols += 1
            if filled_cols:
                actions.append(f"Imputed missing values in {filled_cols} numeric column(s) using {numeric_strategy}")

        if categorical_strategy != "none":
            filled_cols = 0
            for col in types["categorical"]:
                if cleaned[col].isna().any():
                    if categorical_strategy == "mode":
                        modes = cleaned[col].mode(dropna=True)
                        val = modes.iloc[0] if not modes.empty else "Unknown"
                    elif categorical_strategy == "unknown":
                        val = "Unknown"
                    else:
                        continue
                    cleaned[col] = cleaned[col].fillna(val)
                    filled_cols += 1
            if filled_cols:
                actions.append(
                    f"Imputed missing values in {filled_cols} categorical column(s) using '{categorical_strategy}'"
                )

    if not actions:
        actions.append("No cleaning transformations applied.")
    return cleaned, actions
