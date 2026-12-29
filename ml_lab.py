"""Leakage-free Machine Learning Lab (Regression, Classification, K-Means, Isolation Forest, Forecast)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from core.data_loader import get_column_types


def detect_task_type(series: pd.Series) -> str:
    clean = series.dropna()
    if pd.api.types.is_numeric_dtype(clean) and not pd.api.types.is_bool_dtype(clean):
        if clean.nunique() <= 10 and np.allclose(clean, np.round(clean)):
            return "classification"
        return "regression"
    return "classification"


def _build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    types = get_column_types(X)
    num_cols = types["numeric"]
    cat_cols = types["categorical"] + types["boolean"]

    transformers = []
    if num_cols:
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=25)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop"), num_cols, cat_cols


def _extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    try:
        pre: ColumnTransformer = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        feat_names = list(pre.get_feature_names_out())
        clean_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]

        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            vals = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            return pd.DataFrame()

        fi = pd.DataFrame({"Feature": clean_names, "Importance": vals})
        return fi.sort_values("Importance", ascending=False).head(15).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def train_supervised_models(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    *,
    task_type: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 150,
) -> dict[str, Any]:
    work = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()
    if len(work) < 25:
        raise ValueError("Need at least 25 valid rows (non-null target) to train reliable models.")

    X = work[feature_cols].copy()
    for col in list(X.columns):
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[f"{col}_year"] = X[col].dt.year
            X[f"{col}_month"] = X[col].dt.month
            X[f"{col}_day"] = X[col].dt.day
            X = X.drop(columns=[col])

    y_raw = work[target_col]
    inferred_task = task_type or detect_task_type(y_raw)

    if inferred_task == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in le.classes_]
        if len(class_names) < 2:
            raise ValueError("Classification target must contain at least 2 unique classes.")
        class_counts = np.bincount(y)
        can_stratify = class_counts.min() >= 2
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if can_stratify else None
        )
        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Random Forest Classifier": RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1),
        }
        cv_splits = min(5, max(2, int(class_counts.min())))
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state) if can_stratify else KFold(n_splits=3, shuffle=True, random_state=random_state)
        avg_mode = "binary" if len(class_names) == 2 else "weighted"
    else:
        le = None
        class_names = []
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy()
        valid_mask = ~np.isnan(y)
        X = X.loc[valid_mask]
        y = y[valid_mask]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        candidates = {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1),
        }
        cv_splits = min(5, max(2, len(X_train) // 10))
        cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        avg_mode = None

    metrics_rows: list[dict[str, Any]] = []
    trained_models: dict[str, dict[str, Any]] = {}

    for name, estimator in candidates.items():
        preprocessor, _, _ = _build_preprocessor(X_train)
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        fi = _extract_feature_importance(pipe)

        if inferred_task == "classification":
            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0))
            rec = float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0))
            try:
                cv_mean = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted")))
            except Exception:
                cv_mean = float("nan")
            cm = confusion_matrix(y_test, y_pred)
            metrics_rows.append(
                {
                    "Model": name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "CV F1 (Train)": round(cv_mean, 4) if not np.isnan(cv_mean) else None,
                }
            )
            preds_df = pd.DataFrame({"Actual": le.inverse_transform(y_test), "Predicted": le.inverse_transform(y_pred), "Correct": y_test == y_pred})
            trained_models[name] = {
                "pipeline": pipe,
                "score_key": f1,
                "feature_importance": fi,
                "confusion_matrix": cm,
                "class_names": class_names,
                "predictions_df": preds_df,
                "metrics": metrics_rows[-1],
            }
        else:
            r2 = float(r2_score(y_test, y_pred))
            mae = float(mean_absolute_error(y_test, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            try:
                cv_mean = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")))
            except Exception:
                cv_mean = float("nan")
            metrics_rows.append(
                {
                    "Model": name,
                    "R² Score": round(r2, 4),
                    "MAE": round(mae, 3),
                    "RMSE": round(rmse, 3),
                    "CV R² (Train)": round(cv_mean, 4) if not np.isnan(cv_mean) else None,
                }
            )
            preds_df = pd.DataFrame({"Actual": np.round(y_test, 3), "Predicted": np.round(y_pred, 3), "Residual": np.round(y_test - y_pred, 3)})
            trained_models[name] = {
                "pipeline": pipe,
                "score_key": r2,
                "feature_importance": fi,
                "predictions_df": preds_df,
                "metrics": metrics_rows[-1],
            }

    best_model_name = max(trained_models.keys(), key=lambda k: trained_models[k]["score_key"])
    return {
        "task_type": inferred_task,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "raw_model_features": list(X.columns),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "label_encoder": le,
        "class_names": class_names,
        "metrics_df": pd.DataFrame(metrics_rows),
        "models": trained_models,
        "best_model_name": best_model_name,
    }


def predict_single_row(bundle: dict[str, Any], model_name: str, input_values: dict[str, Any]) -> Any:
    pipe: Pipeline = bundle["models"][model_name]["pipeline"]
    pred = pipe.predict(pd.DataFrame([input_values]))[0]
    if bundle["task_type"] == "classification" and bundle["label_encoder"] is not None:
        return str(bundle["label_encoder"].inverse_transform([pred])[0])
    return float(pred)


def run_kmeans_segmentation(df: pd.DataFrame, feature_cols: list[str], n_clusters: int = 4, random_state: int = 42) -> dict[str, Any]:
    if len(feature_cols) < 2:
        raise ValueError("Select at least 2 numeric features for K-Means clustering.")
    work = df[feature_cols].copy()
    X_scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(work))
    if len(work) < n_clusters + 2:
        raise ValueError("Dataset has too few rows for the requested number of clusters.")

    k_range = list(range(2, min(9, len(work))))
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels_k = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, labels_k)) if len(np.unique(labels_k)) > 1 else 0.0)

    final_km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = final_km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels)) if len(np.unique(labels)) > 1 else 0.0

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)

    clustered_df = df.copy()
    clustered_df["cluster"] = [f"Cluster {c}" for c in labels]
    clustered_df["pca_1"] = np.round(coords[:, 0], 4)
    clustered_df["pca_2"] = np.round(coords[:, 1], 4)

    profile = clustered_df.groupby("cluster")[feature_cols].mean().round(2)
    profile["Count"] = clustered_df.groupby("cluster").size()
    profile["Share %"] = np.round(profile["Count"] / len(clustered_df) * 100, 1)

    return {
        "clustered_df": clustered_df,
        "profile_df": profile.reset_index(),
        "silhouette": round(sil, 4),
        "inertia": round(float(final_km.inertia_), 2),
        "k_range": k_range,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "pca_variance": [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_],
    }


def run_isolation_forest(df: pd.DataFrame, feature_cols: list[str], contamination: float = 0.05, random_state: int = 42) -> dict[str, Any]:
    if not feature_cols:
        raise ValueError("Select at least 1 numeric feature for anomaly detection.")
    X_scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[feature_cols].copy()))
    iso = IsolationForest(contamination=contamination, n_estimators=200, random_state=random_state, n_jobs=-1)
    preds = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)

    result_df = df.copy()
    result_df["anomaly_flag"] = np.where(preds == -1, "Anomaly", "Normal")
    result_df["anomaly_score"] = np.round(scores, 4)

    if len(feature_cols) >= 2:
        coords = PCA(n_components=2, random_state=random_state).fit_transform(X_scaled)
        result_df["pca_1"] = np.round(coords[:, 0], 4)
        result_df["pca_2"] = np.round(coords[:, 1], 4)

    anomalies_df = result_df[result_df["anomaly_flag"] == "Anomaly"].sort_values("anomaly_score", ascending=True)
    return {
        "result_df": result_df,
        "anomalies_df": anomalies_df,
        "anomaly_count": int(len(anomalies_df)),
        "anomaly_pct": round(len(anomalies_df) / max(len(df), 1) * 100, 2),
    }


def forecast_time_series(df: pd.DataFrame, date_col: str, target_col: str, periods: int = 6, freq: str = "ME") -> dict[str, Any]:
    ts = df[[date_col, target_col]].copy()
    ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
    ts[target_col] = pd.to_numeric(ts[target_col], errors="coerce")
    ts = ts.dropna().sort_values(date_col)
    if ts.empty:
        raise ValueError("No valid date/value pairs available for forecasting.")

    agg = ts.set_index(date_col).resample(freq)[target_col].sum().reset_index()
    agg = agg[agg[target_col].notna()].reset_index(drop=True)
    if len(agg) < 4:
        raise ValueError("Need at least 4 aggregated time periods to generate a forecast.")

    t = np.arange(len(agg), dtype=float)
    months = agg[date_col].dt.month.to_numpy(dtype=float)

    def _design(t_arr: np.ndarray, m_arr: np.ndarray) -> np.ndarray:
        if freq in ("ME", "M") and len(agg) >= 8:
            return np.column_stack([t_arr, np.sin(2 * np.pi * m_arr / 12.0), np.cos(2 * np.pi * m_arr / 12.0)])
        return t_arr.reshape(-1, 1)

    model = LinearRegression().fit(_design(t, months), agg[target_col].to_numpy(dtype=float))
    y_hist = agg[target_col].to_numpy(dtype=float)
    y_fit = model.predict(_design(t, months))
    resid_std = float(np.std(y_hist - y_fit, ddof=1)) if len(y_hist) > 2 else 0.0
    r2 = float(r2_score(y_hist, y_fit)) if len(y_hist) > 2 else 0.0

    future_dates = pd.date_range(start=agg[date_col].iloc[-1], periods=periods + 1, freq=freq)[1:]
    t_future = np.arange(len(agg), len(agg) + periods, dtype=float)
    y_future = np.maximum(0.0, model.predict(_design(t_future, future_dates.month.to_numpy(dtype=float))))
    margin = 1.96 * resid_std

    forecast_df = pd.DataFrame(
        {
            date_col: future_dates,
            "forecast": np.round(y_future, 2),
            "lower": np.round(np.maximum(0.0, y_future - margin), 2),
            "upper": np.round(y_future + margin, 2),
        }
    )
    return {
        "history_df": agg,
        "forecast_df": forecast_df,
        "r2_fit": round(r2, 4),
        "slope_per_period": round(float(model.coef_[0]), 2),
        "total_forecast": round(float(y_future.sum()), 2),
    }
