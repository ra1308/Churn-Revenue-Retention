from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def generate_customers(n_rows: int = 200000) -> pd.DataFrame:
    rng = np.random.default_rng(7)

    customer_id = np.arange(1, n_rows + 1)
    tenure_months = rng.integers(1, 49, n_rows)
    monthly_fee = rng.choice([19, 29, 39, 49, 79, 99, 149], n_rows, p=[0.1, 0.2, 0.22, 0.18, 0.15, 0.1, 0.05])
    login_days_30d = rng.integers(0, 31, n_rows)
    avg_session_minutes = rng.normal(18, 7, n_rows).clip(1, 90)
    support_tickets_90d = rng.poisson(1.5, n_rows)
    payment_failures_90d = rng.poisson(0.35, n_rows)
    plan_downgrades_12m = rng.poisson(0.25, n_rows)
    plan_upgrades_12m = rng.poisson(0.18, n_rows)
    feature_adoption_pct = rng.uniform(0.05, 1.0, n_rows)
    nps_score = rng.integers(0, 11, n_rows)
    contract_type = rng.choice(["monthly", "annual"], n_rows, p=[0.72, 0.28])
    region = rng.choice(["NA", "EMEA", "APAC", "LATAM"], n_rows, p=[0.45, 0.22, 0.2, 0.13])
    segment = rng.choice(["SMB", "Mid-Market", "Enterprise"], n_rows, p=[0.56, 0.29, 0.15])
    recent_discount_pct = rng.choice([0, 0, 0, 10, 15, 20], n_rows)
    days_since_last_login = rng.integers(0, 61, n_rows)

    churn_score = (
        1.2
        + 0.9 * (contract_type == "monthly")
        + 0.08 * payment_failures_90d
        + 0.15 * plan_downgrades_12m
        + 0.03 * days_since_last_login
        + 0.18 * support_tickets_90d
        - 0.05 * login_days_30d
        - 0.9 * feature_adoption_pct
        - 0.06 * nps_score
        - 0.02 * tenure_months
    )

    probability = 1 / (1 + np.exp(-(churn_score - 2.2)))
    churned = (rng.random(n_rows) < probability).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_fee": monthly_fee,
            "login_days_30d": login_days_30d,
            "avg_session_minutes": avg_session_minutes.round(2),
            "support_tickets_90d": support_tickets_90d,
            "payment_failures_90d": payment_failures_90d,
            "plan_downgrades_12m": plan_downgrades_12m,
            "plan_upgrades_12m": plan_upgrades_12m,
            "feature_adoption_pct": feature_adoption_pct.round(4),
            "nps_score": nps_score,
            "contract_type": contract_type,
            "region": region,
            "segment": segment,
            "recent_discount_pct": recent_discount_pct,
            "days_since_last_login": days_since_last_login,
            "churned": churned,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_customers()
    out_path = RAW_DIR / "subscriptions.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} subscription rows to {out_path}")
