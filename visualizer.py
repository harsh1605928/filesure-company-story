"""Interactive dark-mode Plotly visualization engine & smart chart recommender."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.config import CHART_COLORS
from core.data_loader import get_column_types


def apply_dark_theme(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Inter, sans-serif", size=15, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        )
        if title
        else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11, 15, 26, 0.55)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        colorway=CHART_COLORS,
        height=height,
        margin=dict(l=18, r=18, t=50 if title else 24, b=28),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#6366F1",
            font=dict(family="Inter, sans-serif", color="#F8FAFC", size=12),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(148,163,184,0.12)",
            font=dict(color="#CBD5E1", size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        zerolinecolor="rgba(148, 163, 184, 0.14)",
        linecolor="rgba(148, 163, 184, 0.14)",
        tickfont=dict(color="#94A3B8"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        zerolinecolor="rgba(148, 163, 184, 0.14)",
        linecolor="rgba(148, 163, 184, 0.14)",
        tickfont=dict(color="#94A3B8"),
    )
    return fig


def build_chart_from_spec(df: pd.DataFrame, spec: dict[str, Any], height: int = 390) -> go.Figure | None:
    if not spec or df.empty:
        return None

    chart_type = str(spec.get("type", "bar")).lower()
    x = spec.get("x")
    y = spec.get("y")
    color = spec.get("color")
    agg = str(spec.get("agg", "sum")).lower()
    title = str(spec.get("title", ""))
    top_n = int(spec.get("top_n", 15))
    time_freq = spec.get("freq")

    try:
        if chart_type == "heatmap":
            corr_cols = [c for c in get_column_types(df)["numeric"]]
            if len(corr_cols) < 2:
                return None
            corr = df[corr_cols].corr().round(2)
            fig = go.Figure(
                data=go.Heatmap(
                    z=corr.values,
                    x=corr.columns,
                    y=corr.index,
                    zmin=-1,
                    zmax=1,
                    colorscale=[[0.0, "#F43F5E"], [0.5, "#0F172A"], [1.0, "#6366F1"]],
                    text=corr.values,
                    texttemplate="%{text:.2f}",
                    textfont={"size": 11, "color": "#F8FAFC"},
                    hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>",
                )
            )
            return apply_dark_theme(fig, title=title or "Correlation Heatmap", height=height)

        if chart_type == "histogram":
            if not x or x not in df.columns:
                return None
            fig = px.histogram(
                df,
                x=x,
                color=color if color and color in df.columns else None,
                nbins=int(spec.get("nbins", 30)),
                color_discrete_sequence=CHART_COLORS,
                opacity=0.88,
            )
            fig.update_traces(marker_line_color="rgba(15,23,42,0.5)", marker_line_width=1)
            return apply_dark_theme(fig, title=title or f"Distribution of {x}", height=height)

        if chart_type == "box":
            if not y or y not in df.columns:
                return None
            fig = px.box(
                df,
                x=x if x and x in df.columns else None,
                y=y,
                color=color if color and color in df.columns else (x if x and x in df.columns else None),
                color_discrete_sequence=CHART_COLORS,
                points="outliers",
            )
            return apply_dark_theme(fig, title=title or f"Box Plot of {y}", height=height)

        if chart_type == "scatter":
            if not x or not y or x not in df.columns or y not in df.columns:
                return None
            fig = px.scatter(
                df,
                x=x,
                y=y,
                color=color if color and color in df.columns else None,
                color_discrete_sequence=CHART_COLORS,
                opacity=0.82,
            )
            fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="rgba(255,255,255,0.25)")))
            return apply_dark_theme(fig, title=title or f"{y} vs {x}", height=height)

        if chart_type == "line":
            if not x or x not in df.columns:
                return None
            plot_df = df.copy()
            if pd.api.types.is_datetime64_any_dtype(plot_df[x]) or "date" in str(x).lower():
                plot_df[x] = pd.to_datetime(plot_df[x], errors="coerce")
                plot_df = plot_df.dropna(subset=[x])
                freq = time_freq or "ME"
                if y and y in plot_df.columns:
                    grouped = plot_df.set_index(x).resample(freq)[y]
                    series = grouped.mean() if agg == "mean" else grouped.count() if agg == "count" else grouped.sum()
                    ts_df = series.reset_index()
                    ts_df[x] = ts_df[x].dt.strftime("%Y-%m" if freq in ("ME", "M") else "%Y-%m-%d")
                    fig = px.line(ts_df, x=x, y=y, markers=True, color_discrete_sequence=CHART_COLORS)
                    fig.update_traces(
                        line=dict(width=3, color="#6366F1"),
                        marker=dict(size=7, color="#22D3EE"),
                        fill="tozeroy",
                        fillcolor="rgba(99, 102, 241, 0.14)",
                    )
                    return apply_dark_theme(fig, title=title or f"{y} Trend Over Time", height=height)
            if y and y in plot_df.columns:
                plot_df = plot_df.sort_values(x)
                fig = px.line(
                    plot_df,
                    x=x,
                    y=y,
                    color=color if color and color in plot_df.columns else None,
                    markers=True,
                    color_discrete_sequence=CHART_COLORS,
                )
                return apply_dark_theme(fig, title=title or f"{y} by {x}", height=height)
            return None

        if chart_type == "pie":
            if not x or x not in df.columns:
                return None
            if y and y in df.columns and pd.api.types.is_numeric_dtype(df[y]):
                agg_df = df.groupby(x, dropna=False)[y].agg("mean" if agg == "mean" else "sum").reset_index()
                agg_df[x] = agg_df[x].fillna("(Missing)").astype(str)
                agg_df = agg_df.sort_values(y, ascending=False).head(top_n)
                fig = px.pie(agg_df, names=x, values=y, hole=0.52, color_discrete_sequence=CHART_COLORS)
            else:
                vc = df[x].fillna("(Missing)").astype(str).value_counts().head(top_n).reset_index()
                vc.columns = [x, "count"]
                fig = px.pie(vc, names=x, values="count", hole=0.52, color_discrete_sequence=CHART_COLORS)
            fig.update_traces(textposition="inside", textinfo="percent+label", marker=dict(line=dict(color="#06080F", width=2)))
            return apply_dark_theme(fig, title=title or f"Share by {x}", height=height)

        if not x or x not in df.columns:
            return None
        if y and y in df.columns and pd.api.types.is_numeric_dtype(df[y]):
            group_cols = [x]
            if color and color in df.columns and color != x:
                group_cols.append(color)
            grouped = df.groupby(group_cols, dropna=False)[y]
            agg_df = (
                grouped.mean().reset_index()
                if agg == "mean"
                else grouped.count().reset_index()
                if agg == "count"
                else grouped.sum().reset_index()
            )
            agg_df[x] = agg_df[x].fillna("(Missing)").astype(str)
            if color and color in agg_df.columns:
                agg_df[color] = agg_df[color].fillna("(Missing)").astype(str)
            top_cats = agg_df.groupby(x)[y].sum().sort_values(ascending=False).head(top_n).index.tolist()
            agg_df = agg_df[agg_df[x].isin(top_cats)].sort_values(y, ascending=False)
            fig = px.bar(
                agg_df,
                x=x,
                y=y,
                color=color if color and color in agg_df.columns and color != x else None,
                color_discrete_sequence=CHART_COLORS,
                text_auto=".2s" if not color else False,
            )
        else:
            vc = df[x].fillna("(Missing)").astype(str).value_counts().head(top_n).reset_index()
            vc.columns = [x, "count"]
            fig = px.bar(vc, x=x, y="count", color_discrete_sequence=CHART_COLORS, text_auto=True)
        fig.update_traces(marker_line_width=0)
        return apply_dark_theme(fig, title=title or f"{y or 'Count'} by {x}", height=height)
    except Exception:
        return None


def recommend_charts(df: pd.DataFrame) -> list[dict[str, Any]]:
    types = get_column_types(df)
    recs: list[dict[str, Any]] = []

    date_col = types["datetime"][0] if types["datetime"] else None
    num_cols = types["numeric"]
    cat_cols = [c for c in types["categorical"] if 2 <= df[c].nunique(dropna=True) <= 25]

    if date_col and num_cols:
        recs.append({"type": "line", "x": date_col, "y": num_cols[0], "agg": "sum", "freq": "ME", "title": f"Monthly {num_cols[0]} Trend", "reason": "Time-series column paired with a key numeric metric reveals trends and seasonality."})
    if cat_cols and num_cols:
        recs.append({"type": "bar", "x": cat_cols[0], "y": num_cols[0], "agg": "sum", "title": f"{num_cols[0]} by {cat_cols[0]}", "reason": "Compares total performance across top categories."})
        if len(cat_cols) > 1:
            recs.append({"type": "pie", "x": cat_cols[1], "y": num_cols[0], "agg": "sum", "title": f"{num_cols[0]} Share by {cat_cols[1]}", "reason": "Shows proportional contribution of each segment."})
    if len(num_cols) >= 2:
        recs.append({"type": "scatter", "x": num_cols[0], "y": num_cols[1], "color": cat_cols[0] if cat_cols else None, "title": f"{num_cols[1]} vs {num_cols[0]}", "reason": "Reveals relationships, clusters, and potential anomalies."})
        recs.append({"type": "heatmap", "title": "Numeric Correlation Matrix", "reason": "Highlights linear relationships between all quantitative features."})
    if num_cols:
        recs.append({"type": "histogram", "x": num_cols[0], "title": f"Distribution of {num_cols[0]}", "reason": "Inspects skewness, spread, and concentration of values."})
        recs.append({"type": "box", "x": cat_cols[0] if cat_cols else None, "y": num_cols[0], "title": f"Outlier Profile of {num_cols[0]}", "reason": "Spots extreme values and spread across groups."})
    return recs


def build_missing_values_chart(missing_df: pd.DataFrame) -> go.Figure | None:
    sub = missing_df[missing_df["Missing Count"] > 0]
    if sub.empty:
        return None
    fig = px.bar(
        sub,
        x="Column",
        y="Missing %",
        text="Missing Count",
        color="Missing %",
        color_continuous_scale=["#22D3EE", "#6366F1", "#F43F5E"],
    )
    fig.update_coloraxes(showscale=False)
    fig.update_traces(texttemplate="%{text} rows", textposition="outside")
    return apply_dark_theme(fig, title="Missing Values by Column (%)", height=320)


def build_forecast_chart(
    history_df: pd.DataFrame,
    date_col: str,
    target_col: str,
    forecast_df: pd.DataFrame,
    title: str = "Sales / Metric Forecast",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history_df[date_col], y=history_df[target_col], mode="lines+markers", name="Historical", line=dict(color="#6366F1", width=3), marker=dict(size=6, color="#6366F1")))
    fig.add_trace(go.Scatter(x=forecast_df[date_col], y=forecast_df["forecast"], mode="lines+markers", name="Forecast", line=dict(color="#22D3EE", width=3, dash="dash"), marker=dict(size=7, color="#22D3EE")))
    if "upper" in forecast_df.columns and "lower" in forecast_df.columns:
        fig.add_trace(
            go.Scatter(
                x=list(forecast_df[date_col]) + list(forecast_df[date_col])[::-1],
                y=list(forecast_df["upper"]) + list(forecast_df["lower"])[::-1],
                fill="toself",
                fillcolor="rgba(34, 211, 238, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="95% Band",
            )
        )
    return apply_dark_theme(fig, title=title, height=390)


def figure_to_html_bytes(fig: go.Figure) -> bytes:
    return fig.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8")


def figure_to_png_bytes(fig: go.Figure) -> bytes | None:
    try:
        return fig.to_image(format="png", width=1100, height=580, scale=2)
    except Exception:
        return None
