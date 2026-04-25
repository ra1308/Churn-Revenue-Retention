# Customer Churn & Revenue Retention Pipeline

## Goal
Build a subscription analytics project that answers:
- Which customers are most likely to churn?
- Which behavior signals matter most?
- What revenue is at risk?
- Which segments should customer success prioritize?

## Free implementation
- Synthetic generator creates a large subscription-style dataset.
- Local folders simulate raw / bronze / silver / gold storage zones.
- DuckDB builds warehouse tables.
- scikit-learn trains a logistic regression churn model.
- Streamlit shows risk distribution, at-risk MRR, feature importance proxy, and segment views.

## Run locally
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/generate_churn_data.py
python src/run_pipeline.py
python src/train_model.py
streamlit run app.py
```

## Output assets
- bronze, silver, and gold parquet layers
- `gold_customer_features`
- `gold_segment_summary`
- `models/logistic_regression.joblib`
- `data/gold/predictions.parquet`
