from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
GOLD_DIR = ROOT / "data" / "gold"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_parquet(GOLD_DIR / "gold_customer_features.parquet")

    target = "churned"
    numeric_features = [
        "tenure_months",
        "monthly_fee",
        "mrr",
        "login_days_30d",
        "avg_session_minutes",
        "support_tickets_90d",
        "payment_failures_90d",
        "plan_downgrades_12m",
        "plan_upgrades_12m",
        "feature_adoption_pct",
        "nps_score",
        "recent_discount_pct",
        "days_since_last_login",
        "engagement_score",
    ]
    categorical_features = ["region", "segment", "contract_type", "risk_band"]

    X = df[numeric_features + categorical_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, pred)
    auc = roc_auc_score(y_test, proba)
    print(classification_report(y_test, pred))
    print(f"precision={precision:.4f}")
    print(f"roc_auc={auc:.4f}")

    df_out = df.copy()
    df_out["churn_probability"] = model.predict_proba(X)[:, 1]
    df_out["predicted_churn"] = (df_out["churn_probability"] >= 0.5).astype(int)
    df_out["at_risk_mrr"] = df_out["mrr"] * df_out["churn_probability"]
    df_out.to_parquet(GOLD_DIR / "predictions.parquet", index=False)

    joblib.dump(model, MODELS_DIR / "logistic_regression.joblib")
    print(f"Saved model to {MODELS_DIR / 'logistic_regression.joblib'}")


if __name__ == "__main__":
    main()
