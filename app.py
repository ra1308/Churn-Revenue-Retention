from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
GOLD = ROOT / "data" / "gold"

st.set_page_config(page_title="Churn & Revenue Retention", layout="wide")
st.title("Customer Churn & Revenue Retention Dashboard")

pred = pd.read_parquet(GOLD / "predictions.parquet")
seg = pd.read_parquet(GOLD / "gold_segment_summary.parquet")

regions = ["All"] + sorted(pred["region"].dropna().unique().tolist())
segments = ["All"] + sorted(pred["segment"].dropna().unique().tolist())

c1, c2 = st.columns(2)
selected_region = c1.selectbox("Region", regions)
selected_segment = c2.selectbox("Segment", segments)

filtered = pred.copy()
if selected_region != "All":
    filtered = filtered[filtered["region"] == selected_region]
if selected_segment != "All":
    filtered = filtered[filtered["segment"] == selected_segment]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(filtered):,}")
k2.metric("Avg Churn Probability", f"{filtered['churn_probability'].mean():.2%}")
k3.metric("Predicted At-Risk Customers", f"{int(filtered['predicted_churn'].sum()):,}")
k4.metric("Expected At-Risk MRR", f"${filtered['at_risk_mrr'].sum():,.0f}")

fig_hist = px.histogram(filtered, x="churn_probability", nbins=40, title="Churn Probability Distribution")
st.plotly_chart(fig_hist, use_container_width=True)

risk_summary = (
    filtered.groupby(["risk_band", "segment"], as_index=False)
    .agg(customers=("customer_id", "count"), at_risk_mrr=("at_risk_mrr", "sum"))
)
fig_risk = px.bar(risk_summary, x="risk_band", y="at_risk_mrr", color="segment", title="At-Risk MRR by Risk Band")
st.plotly_chart(fig_risk, use_container_width=True)

segment_view = (
    filtered.groupby(["region", "segment", "contract_type"], as_index=False)
    .agg(
        customers=("customer_id", "count"),
        avg_churn_probability=("churn_probability", "mean"),
        at_risk_mrr=("at_risk_mrr", "sum"),
    )
)
fig_seg = px.treemap(segment_view, path=["region", "segment", "contract_type"], values="at_risk_mrr", color="avg_churn_probability", title="Revenue Risk Tree")
st.plotly_chart(fig_seg, use_container_width=True)

st.subheader("Segment Summary")
st.dataframe(seg, use_container_width=True)
