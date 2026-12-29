"""Structured business insights generator clearly distinguishing observed facts from AI suggestions."""

from __future__ import annotations

import html as _html
import json
import os
import re
from datetime import datetime
from typing import Any

import pandas as pd

from core.config import DEFAULT_GEMINI_MODEL
from core.data_loader import get_dataset_profile
from core.eda import (
    compute_correlation_matrix,
    compute_descriptive_stats,
    detect_outliers_iqr,
    find_key_columns,
    generate_factual_highlights,
)
from core.ml_lab import run_isolation_forest


def _build_local_recommendations(df: pd.DataFrame, anomalies_count: int) -> list[str]:
    recs: list[str] = []
    profile = get_dataset_profile(df)
    keys = find_key_columns(df)

    if profile["missing_cells"] > 0:
        recs.append("Impute or resolve missing cells in the Upload & Clean page before training predictive models or reporting KPIs.")
    if profile["duplicate_rows"] > 0:
        recs.append(f"Remove the {profile['duplicate_rows']} exact duplicate row(s) to prevent double-counting in totals and averages.")
    if anomalies_count > 0:
        recs.append(f"Audit the {anomalies_count} Isolation Forest-flagged records to distinguish data-entry errors or fraud from genuine high-value outliers.")
    if keys["product"] and keys["revenue"]:
        recs.append(f"Focus inventory, marketing budget, and cross-sell campaigns on top-performing '{keys['product']}' lines while diagnosing underperforming items.")
    if keys["region"] and keys["revenue"]:
        recs.append(f"Benchmark operational practices from the leading '{keys['region']}' against lagging markets to identify scalable growth levers.")
    if keys["date"] and keys["revenue"]:
        recs.append("Use the ML Lab forecasting tab to project upcoming periods and align staffing, inventory, and cash-flow planning.")
    if not recs:
        recs.append("Explore variable relationships in Visualizations and segment records using K-Means in ML Lab.")
    return recs


def generate_business_insights(
    df: pd.DataFrame,
    dataset_name: str,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    profile = get_dataset_profile(df)
    facts = generate_factual_highlights(df)
    outlier_df, _ = detect_outliers_iqr(df)

    num_cols = profile["col_types"]["numeric"]
    unusual_patterns: list[str] = []
    anomaly_count = 0
    if num_cols:
        try:
            iso = run_isolation_forest(df, num_cols[: min(6, len(num_cols))], contamination=0.05)
            anomaly_count = iso["anomaly_count"]
            unusual_patterns.append(f"Isolation Forest flagged {anomaly_count} multivariate anomalous row(s) ({iso['anomaly_pct']:.2f}% of dataset).")
        except Exception:
            pass
    if not outlier_df.empty:
        for _, row in outlier_df[outlier_df["Outlier Count"] > 0].head(3).iterrows():
            unusual_patterns.append(
                f"'{row['Column']}' contains {int(row['Outlier Count'])} IQR outlier(s) ({row['Outlier %']:.1f}%) outside [{row['Lower Fence']}, {row['Upper Fence']}]."
            )

    keys = find_key_columns(df)
    trend_summary = "No datetime + numeric pair detected for trend analysis."
    if keys["date"] and keys["revenue"]:
        ts = df[[keys["date"], keys["revenue"]]].copy()
        ts[keys["date"]] = pd.to_datetime(ts[keys["date"]], errors="coerce")
        monthly = ts.dropna().set_index(keys["date"]).resample("ME")[keys["revenue"]].sum()
        if len(monthly) >= 2:
            pct = (monthly.iloc[-1] - monthly.iloc[0]) / max(abs(monthly.iloc[0]), 1e-9) * 100
            trend_summary = (
                f"Across {len(monthly)} month(s), '{keys['revenue']}' moved from {monthly.iloc[0]:,.2f} "
                f"({monthly.index[0].strftime('%Y-%m')}) to {monthly.iloc[-1]:,.2f} "
                f"({monthly.index[-1].strftime('%Y-%m')}), a net change of {pct:+.1f}%. "
                f"Peak month was {monthly.idxmax().strftime('%Y-%m')} ({monthly.max():,.2f})."
            )

    recommendations = _build_local_recommendations(df, anomaly_count)
    executive_summary = (
        f"Dataset '{dataset_name}' comprises {profile['rows']:,} records across {profile['columns']} columns "
        f"with {profile['missing_pct']:.2f}% missing cells and {profile['duplicate_rows']:,} duplicate rows. "
        + (facts[1] if len(facts) > 1 else "")
    )
    source = "Verified Local Analytics Engine"

    effective_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if effective_key and effective_key != "your_gemini_api_key_here":
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=effective_key)
            prompt = f"""You are a senior business strategist. Given these STRICTLY VERIFIED FACTS from dataset '{dataset_name}',
write a concise executive summary and 4-6 actionable business recommendations.
Do NOT invent any new statistics, percentages, or dollar figures.

Verified Facts:
{chr(10).join('- ' + f for f in facts)}

Trend Summary:
{trend_summary}

Unusual Patterns:
{chr(10).join('- ' + u for u in unusual_patterns) or '- None detected'}

Return STRICT JSON only:
{{"executive_summary": "2-3 sentence summary using only the verified facts above", "recommendations": ["rec 1", "rec 2"]}}"""
            resp = client.models.generate_content(model=model, contents=prompt)
            raw = (resp.text or "").strip()
            fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
            raw = fence.group(1) if fence else re.search(r"(\{.*\})", raw, flags=re.DOTALL).group(1)
            parsed = json.loads(raw)
            if parsed.get("executive_summary"):
                executive_summary = str(parsed["executive_summary"])
            if isinstance(parsed.get("recommendations"), list) and parsed["recommendations"]:
                recommendations = [str(r) for r in parsed["recommendations"][:8]]
            source = f"Gemini AI ({model}) + Verified Python Facts"
        except Exception:
            pass

    return {
        "dataset_name": dataset_name,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source": source,
        "executive_summary": executive_summary,
        "facts": facts,
        "trend_summary": trend_summary,
        "unusual_patterns": unusual_patterns,
        "recommendations": recommendations,
        "profile": profile,
    }


def render_report_markdown(insights: dict[str, Any], df: pd.DataFrame) -> str:
    desc = compute_descriptive_stats(df)
    corr = compute_correlation_matrix(df)
    lines = [
        "# DataGenius AI — Business Analytics Report",
        f"**Dataset:** {insights['dataset_name']}  ",
        f"**Generated:** {insights['generated_at']}  ",
        f"**Engine:** {insights['source']}",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        insights["executive_summary"],
        "",
        "## 2. Observed Facts (Verified Calculations)",
        "_Every metric below was computed directly from the active dataset._",
        "",
    ]
    lines.extend(f"- {f}" for f in insights["facts"])
    lines.extend(["", "## 3. Trend Analysis", insights["trend_summary"], "", "## 4. Unusual Patterns & Outliers"])
    lines.extend([f"- {u}" for u in insights["unusual_patterns"]] or ["- No major anomalies detected."])
    lines.extend(
        [
            "",
            "## 5. AI-Generated Recommendations & Next Steps",
            "_The items below are strategic suggestions informed by the observed facts above — not measured facts._",
            "",
        ]
    )
    lines.extend(f"{idx}. {rec}" for idx, rec in enumerate(insights["recommendations"], start=1))
    if not desc.empty:
        lines.extend(["", "## 6. Descriptive Statistics", "", "```text", desc.to_string(), "```"])
    if not corr.empty:
        lines.extend(["", "## 7. Correlation Matrix", "", "```text", corr.to_string(), "```"])
    return "\n".join(lines)


def render_report_html(insights: dict[str, Any], md_content: str) -> str:
    facts_li = "".join(f"<li>{_html.escape(f)}</li>" for f in insights["facts"])
    unusual_li = "".join(f"<li>{_html.escape(u)}</li>" for u in insights["unusual_patterns"]) or "<li>None detected.</li>"
    recs_li = "".join(f"<li>{_html.escape(r)}</li>" for r in insights["recommendations"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>DataGenius AI Report - {_html.escape(insights['dataset_name'])}</title>
<style>
  body {{ font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif; background: #06080F; color: #E2E8F0; margin: 0; padding: 36px; line-height: 1.6; }}
  .container {{ max-width: 900px; margin: 0 auto; background: #0F1626; border: 1px solid rgba(148,163,184,0.18); border-radius: 16px; padding: 36px; }}
  h1 {{ margin-top: 0; font-size: 28px; color: #F8FAFC; }}
  h2 {{ color: #A5B4FC; font-size: 18px; margin-top: 28px; border-bottom: 1px solid rgba(148,163,184,0.14); padding-bottom: 6px; }}
  .meta {{ color: #94A3B8; font-size: 13px; margin-bottom: 24px; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 600; background: rgba(34,211,238,0.14); color: #67E8F9; border: 1px solid rgba(34,211,238,0.35); margin-bottom: 10px; }}
  .badge-ai {{ background: rgba(139,92,246,0.16); color: #C4B5FD; border-color: rgba(139,92,246,0.35); }}
  li {{ margin-bottom: 8px; }}
  .note {{ font-size: 12px; color: #94A3B8; font-style: italic; }}
</style>
</head>
<body>
  <div class="container">
    <div class="badge">DataGenius AI Report</div>
    <h1>Business Analytics Report</h1>
    <div class="meta">Dataset: <strong>{_html.escape(insights['dataset_name'])}</strong> &bull; Generated: {_html.escape(insights['generated_at'])} &bull; Engine: {_html.escape(insights['source'])}</div>
    <h2>Executive Summary</h2>
    <p>{_html.escape(insights['executive_summary'])}</p>
    <h2>Observed Facts (Verified Data)</h2>
    <ul>{facts_li}</ul>
    <h2>Trend Analysis</h2>
    <p>{_html.escape(insights['trend_summary'])}</p>
    <h2>Unusual Patterns &amp; Outliers</h2>
    <ul>{unusual_li}</ul>
    <h2><span class="badge badge-ai">AI Suggestions</span> Actionable Recommendations</h2>
    <p class="note">Clearly separated from verified facts above: these are strategic suggestions derived from the observed data.</p>
    <ol>{recs_li}</ol>
  </div>
</body>
</html>"""
