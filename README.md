# DataGenius AI — Your Personal AI Data Scientist

A production-quality dark SaaS analytics platform built with **Streamlit**, **Plotly**, **Scikit-learn**, **SQLite**, and **Gemini API**.

## Features

- **Dashboard**: Executive KPIs (records, columns, missing values, duplicates, revenue, profit, margins, ratings), interactive trend & breakdown charts, verified highlights, and live SQLite activity log.
- **Upload & Clean**: Supports CSV, XLSX, and XLS (with multi-sheet selection), file validation, encoding fallback, auto date parsing, schema inspection, missing-value imputation, duplicate removal, and cleaned CSV export. Built-in sample datasets included.
- **AI Data Analyst Chatbot**: Natural-language Q&A backed by actual Python execution—never invents numbers. Uses Gemini API (plan → safe sandboxed execution → grounded synthesis) when configured, with a full deterministic local Python fallback engine.
- **Automated EDA**: Descriptive statistics, missing-value analysis, correlation heatmaps (Pearson/Spearman/Kendall), distributions, IQR outlier detection, and categorical breakdowns.
- **Visualizations**: Smart chart recommendations plus custom interactive Plotly builder (bar, line, pie, scatter, histogram, heatmap, box) with HTML/PNG exports.
- **Machine Learning Lab**: Leakage-free Scikit-learn pipelines comparing Linear/Logistic Regression and Random Forest (with cross-validation, metrics, feature importance, confusion matrix, live prediction simulator), time-series forecasting, K-Means customer segmentation, and Isolation Forest anomaly detection.
- **AI Business Insights**: Clearly separates **Observed Facts (Verified Data)** from **AI Recommendations**, with downloadable Markdown and styled HTML reports.
- **History & Export**: SQLite-backed conversation sessions, saved reports, audit activity log, and one-click CSV exports.

## Quick Start

```bash
cd "c:\Users\harsh\Downloads\DataGenius_AI"
pip install -r requirements.txt
streamlit run app.py
```

### Optional: Gemini API Key

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, or paste your key directly in the sidebar under **Gemini AI Settings**.
Without a key, DataGenius AI automatically runs its verified local Python analytics engine.
