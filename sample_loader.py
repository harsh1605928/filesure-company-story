"""Generate realistic sample datasets for immediate testing of DataGenius AI."""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_sample_sales_data(seed: int = 42) -> pd.DataFrame:
    """Create a rich e-commerce sales dataset with trends, missing values, duplicates, and anomalies."""
    rng = np.random.default_rng(seed)
    n_rows = 600

    dates = pd.date_range("2025-01-01", "2026-06-30", freq="D")
    order_dates = rng.choice(dates, size=n_rows, replace=True)

    products = [
        ("NeuralBook Pro 16", "Electronics", 1699.0),
        ("AeroPods Max", "Electronics", 349.0),
        ("ErgoDesk Carbon", "Furniture", 680.0),
        ("LumenChair Ultra", "Furniture", 520.0),
        ("PulseWatch X", "Wearables", 299.0),
        ("NovaTab Mini", "Electronics", 599.0),
        ("CloudDock Hub", "Accessories", 129.0),
        ("SmartLamp Arc", "Home Office", 149.0),
    ]
    prod_idx = rng.choice(len(products), size=n_rows, p=[0.11, 0.17, 0.09, 0.10, 0.16, 0.12, 0.15, 0.10])

    regions = ["North America", "Europe", "Asia-Pacific", "Latin America"]
    region_probs = [0.38, 0.28, 0.24, 0.10]
    chosen_regions = rng.choice(regions, size=n_rows, p=region_probs)

    channels = ["Online Direct", "Partner Retail", "Enterprise B2B", "Mobile App"]
    chosen_channels = rng.choice(channels, size=n_rows, p=[0.42, 0.22, 0.18, 0.18])

    segments = ["Consumer", "SMB", "Enterprise"]
    chosen_segments = rng.choice(segments, size=n_rows, p=[0.52, 0.30, 0.18])

    quantities = rng.integers(1, 7, size=n_rows)
    discounts = np.round(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], size=n_rows, p=[0.35, 0.18, 0.22, 0.12, 0.08, 0.05]), 2)

    prod_names = [products[i][0] for i in prod_idx]
    categories = [products[i][1] for i in prod_idx]
    unit_prices = np.array([products[i][2] for i in prod_idx], dtype=float)

    months = pd.to_datetime(order_dates).month.to_numpy()
    year_offset = (pd.to_datetime(order_dates).year.to_numpy() - 2025) * 0.12
    seasonal = 1.0 + 0.12 * np.sin((months - 1) * np.pi / 6.0) + year_offset

    region_mult = np.array([
        1.12 if r == "North America" else 1.04 if r == "Europe" else 0.96 if r == "Asia-Pacific" else 0.88
        for r in chosen_regions
    ])

    revenue = np.round(unit_prices * quantities * (1 - discounts) * seasonal * region_mult, 2)
    cost_ratio = rng.uniform(0.52, 0.72, size=n_rows)
    profit = np.round(revenue * (1 - cost_ratio), 2)
    satisfaction = np.round(np.clip(rng.normal(4.25, 0.55, size=n_rows) - discounts * 0.4, 1.0, 5.0), 1)
    delivery_days = np.clip(rng.poisson(3.8, size=n_rows) + (chosen_regions == "Latin America").astype(int) * 2, 1, 14)

    anomaly_indices = rng.choice(n_rows, size=10, replace=False)
    for idx in anomaly_indices[:5]:
        revenue[idx] = round(float(revenue[idx] * rng.uniform(4.2, 6.8)), 2)
        quantities[idx] = int(quantities[idx] * rng.integers(5, 9))
        profit[idx] = round(float(revenue[idx] * 0.34), 2)
    for idx in anomaly_indices[5:]:
        profit[idx] = round(-abs(float(revenue[idx] * rng.uniform(0.15, 0.35))), 2)
        satisfaction[idx] = round(float(rng.uniform(1.1, 1.9)), 1)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{10000 + i}" for i in range(n_rows)],
            "order_date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
            "product": prod_names,
            "category": categories,
            "region": chosen_regions,
            "sales_channel": chosen_channels,
            "customer_segment": chosen_segments,
            "quantity": quantities,
            "unit_price": unit_prices,
            "discount": discounts,
            "revenue": revenue,
            "profit": profit,
            "customer_rating": satisfaction,
            "delivery_days": delivery_days,
        }
    )

    df = df.sort_values("order_date").reset_index(drop=True)
    miss_rating = rng.choice(len(df), size=18, replace=False)
    miss_discount = rng.choice(len(df), size=12, replace=False)
    miss_channel = rng.choice(len(df), size=8, replace=False)
    df.loc[miss_rating, "customer_rating"] = np.nan
    df.loc[miss_discount, "discount"] = np.nan
    df.loc[miss_channel, "sales_channel"] = np.nan

    dups = df.sample(n=8, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)
    return df


def load_sample_churn_data(seed: int = 7) -> pd.DataFrame:
    """Create a SaaS customer churn classification dataset for the ML Lab."""
    rng = np.random.default_rng(seed)
    n = 500
    plans = rng.choice(["Starter", "Pro", "Enterprise"], size=n, p=[0.48, 0.35, 0.17])
    tenure = rng.integers(1, 48, size=n)
    monthly_spend = np.where(
        plans == "Enterprise",
        rng.normal(890, 140, n),
        np.where(plans == "Pro", rng.normal(190, 35, n), rng.normal(49, 12, n)),
    )
    monthly_spend = np.round(np.clip(monthly_spend, 19, 1600), 2)
    support_tickets = rng.poisson(2.1, size=n)
    weekly_logins = np.clip(rng.normal(9.5, 4.2, size=n), 0, 35).round(1)
    nps_score = np.clip(rng.normal(7.2, 1.9, size=n), 0, 10).round(1)

    logit = (
        -1.2
        - 0.045 * tenure
        + 0.38 * support_tickets
        - 0.16 * weekly_logins
        - 0.25 * nps_score
        + np.where(plans == "Starter", 0.55, np.where(plans == "Enterprise", -0.65, 0.0))
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = np.where(rng.uniform(0, 1, size=n) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": [f"CUS-{2000 + i}" for i in range(n)],
            "plan_tier": plans,
            "tenure_months": tenure,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "weekly_logins": weekly_logins,
            "nps_score": nps_score,
            "churned": churned,
        }
    )
    df.loc[rng.choice(n, 10, replace=False), "nps_score"] = np.nan
    return df


SAMPLE_DATASETS = {
    "E-Commerce Sales (Demo)": load_sample_sales_data,
    "SaaS Customer Churn (ML Demo)": load_sample_churn_data,
}
