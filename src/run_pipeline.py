from __future__ import annotations

from pathlib import Path
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
BRONZE_DIR = ROOT / "data" / "bronze"
SILVER_DIR = ROOT / "data" / "silver"
GOLD_DIR = ROOT / "data" / "gold"
for folder in [BRONZE_DIR, SILVER_DIR, GOLD_DIR]:
    folder.mkdir(parents=True, exist_ok=True)
DB_PATH = ROOT / "warehouse.duckdb"


def dq_checks(df: pd.DataFrame) -> pd.DataFrame:
    checks = [
        {"check_name": "row_count_positive", "status": "PASS" if len(df) > 0 else "FAIL", "metric_value": len(df)},
        {"check_name": "customer_id_unique", "status": "PASS" if df["customer_id"].is_unique else "FAIL", "metric_value": int(df["customer_id"].nunique())},
        {"check_name": "monthly_fee_non_negative", "status": "PASS" if (df["monthly_fee"] >= 0).all() else "FAIL", "metric_value": int((df["monthly_fee"] < 0).sum())},
        {"check_name": "feature_adoption_range", "status": "PASS" if df["feature_adoption_pct"].between(0, 1).all() else "FAIL", "metric_value": int((~df["feature_adoption_pct"].between(0, 1)).sum())},
        {"check_name": "churn_binary", "status": "PASS" if df["churned"].isin([0, 1]).all() else "FAIL", "metric_value": int((~df["churned"].isin([0, 1])).sum())},
        {"check_name": "contract_type_present", "status": "PASS" if df["contract_type"].isna().sum() == 0 else "FAIL", "metric_value": int(df["contract_type"].isna().sum())},
        {"check_name": "region_present", "status": "PASS" if df["region"].isna().sum() == 0 else "FAIL", "metric_value": int(df["region"].isna().sum())},
        {"check_name": "segment_present", "status": "PASS" if df["segment"].isna().sum() == 0 else "FAIL", "metric_value": int(df["segment"].isna().sum())},
    ]
    dq = pd.DataFrame(checks)
    dq["checked_at"] = pd.Timestamp.utcnow()
    return dq


def main() -> None:
    input_path = RAW_DIR / "subscriptions.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}. Run generate_churn_data.py first.")

    raw_df = pd.read_csv(input_path)
    dq = dq_checks(raw_df)

    raw_df.to_parquet(BRONZE_DIR / "subscriptions_bronze.parquet", index=False)

    silver_df = raw_df.copy()
    silver_df["mrr"] = silver_df["monthly_fee"]
    silver_df["engagement_score"] = (
        0.35 * (silver_df["login_days_30d"] / 30)
        + 0.25 * (silver_df["feature_adoption_pct"])
        + 0.15 * (silver_df["avg_session_minutes"] / 60)
        + 0.15 * (1 - silver_df["days_since_last_login"] / 60)
        + 0.10 * (silver_df["nps_score"] / 10)
    ).clip(lower=0, upper=1)
    silver_df["risk_band"] = pd.cut(
        silver_df["engagement_score"],
        bins=[-0.01, 0.35, 0.6, 1.0],
        labels=["High Risk", "Medium Risk", "Low Risk"],
    )
    silver_df.to_parquet(SILVER_DIR / "subscriptions_silver.parquet", index=False)

    con = duckdb.connect(str(DB_PATH))
    con.register("silver_df", silver_df)
    con.register("dq_df", dq)

    con.execute("CREATE OR REPLACE TABLE silver_subscriptions AS SELECT * FROM silver_df")

    con.execute(
        """
        CREATE OR REPLACE TABLE gold_customer_features AS
        SELECT
            customer_id,
            region,
            segment,
            contract_type,
            tenure_months,
            monthly_fee,
            mrr,
            login_days_30d,
            avg_session_minutes,
            support_tickets_90d,
            payment_failures_90d,
            plan_downgrades_12m,
            plan_upgrades_12m,
            feature_adoption_pct,
            nps_score,
            recent_discount_pct,
            days_since_last_login,
            engagement_score,
            risk_band,
            churned
        FROM silver_subscriptions
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE gold_segment_summary AS
        SELECT
            region,
            segment,
            contract_type,
            COUNT(*) AS customers,
            ROUND(AVG(mrr), 2) AS avg_mrr,
            ROUND(SUM(mrr), 2) AS total_mrr,
            ROUND(AVG(engagement_score), 4) AS avg_engagement_score,
            ROUND(AVG(churned), 4) AS churn_rate
        FROM gold_customer_features
        GROUP BY region, segment, contract_type
        ORDER BY total_mrr DESC
        """
    )

    con.execute("CREATE OR REPLACE TABLE dq_audit AS SELECT * FROM dq_df")

    for table_name in ["gold_customer_features", "gold_segment_summary", "dq_audit"]:
        out = GOLD_DIR / f"{table_name}.parquet"
        con.execute(f"COPY {table_name} TO '{out}' (FORMAT PARQUET)")
        print(f"Wrote {out}")

    con.close()


if __name__ == "__main__":
    main()
