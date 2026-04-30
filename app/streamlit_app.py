"""
app/streamlit_app.py
--------------------
Streamlit frontend for the Fraud Detection system.
Uses the real Kaggle dataset schema (V1-V28 + Amount).

Two modes:
  1. Manual input — enter V1-V28 values
  2. Batch upload — upload a CSV of transactions
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import yaml
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

API_URL = config["streamlit"]["api_url"]

st.set_page_config(
    page_title=config["streamlit"]["page_title"],
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.fraud-alert { background-color:#3d0000; border:2px solid #e74c3c; border-radius:10px; padding:20px; text-align:center; }
.safe-alert  { background-color:#003d00; border:2px solid #27ae60; border-radius:10px; padding:20px; text-align:center; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ─────────────────────────────────────────────────
def check_api_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def call_predict(payload: dict) -> dict:
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        st.error(f"API connection failed: {e}")
        return None


def call_batch_predict(transactions: list) -> dict:
    try:
        r = requests.post(f"{API_URL}/predict/batch", json={"transactions": transactions}, timeout=60)
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        st.error(f"API connection failed: {e}")
        return None


def risk_gauge(probability: float):
    color = "#e74c3c" if probability >= 0.7 else "#f39c12" if probability >= 0.4 else "#27ae60"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        title={"text": "Fraud Probability (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": color},
            "steps": [
                {"range": [0, 40],  "color": "#1a3a1a"},
                {"range": [40, 70], "color": "#3a2a00"},
                {"range": [70, 100],"color": "#3a0000"},
            ],
            "threshold": {"line": {"color": "white", "width": 4}, "thickness": 0.75, "value": 50},
        },
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20),
                      paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    return fig


# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 Fraud Detector")
    st.markdown("---")

    health = check_api_health()
    if health:
        st.success(f"✅ API Online\nModel: `{health.get('model', '?')}`")
    else:
        st.error("❌ API Offline\n\nStart with:\n```\nuvicorn api.main:app --reload\n```")

    st.markdown("---")
    mode = st.radio("Mode", ["Manual Input (V1-V28)", "Batch Upload (CSV)"])
    st.markdown("---")

    threshold = st.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Lower = catch more fraud (more false alarms).")

    st.markdown("---")
    st.caption("Dataset: Kaggle Credit Card Fraud")
    st.caption("Features V1-V28 are PCA-transformed (not interpretable)")


# ─── Main Content ──────────────────────────────────────────────
st.title("💳 Credit Card Fraud Detection")
st.markdown("Real model trained on the [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 real transactions.")
st.markdown("---")


# ─── MODE 1: Manual Input ─────────────────────────────────────
if mode == "Manual Input (V1-V28)":
    st.subheader("Enter Transaction Features")
    st.info("V1-V28 are PCA-transformed features from the real dataset. For testing, you can use values from a row in `creditcard.csv`.")

    col1, col2 = st.columns(2)

    v_values = {}
    with col1:
        for i in range(1, 15):
            v_values[f"V{i}"] = st.number_input(f"V{i}", value=0.0, step=0.01, format="%.4f")
    with col2:
        for i in range(15, 29):
            v_values[f"V{i}"] = st.number_input(f"V{i}", value=0.0, step=0.01, format="%.4f")

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        amount = st.number_input("Amount ($)", min_value=0.01, value=100.0, step=1.0)
    with col_b:
        time_val = st.number_input("Time (seconds, optional)", min_value=0.0, value=50000.0, step=1000.0)

    predict_btn = st.button("🔎 Analyze Transaction", type="primary", use_container_width=True)

    if predict_btn:
        payload = {**v_values, "Amount": amount, "Time": time_val, "threshold": threshold}
        with st.spinner("Analyzing..."):
            result = call_predict(payload)

        if result:
            st.markdown("---")
            st.subheader("Results")
            res_col1, res_col2 = st.columns(2)

            with res_col1:
                if result["is_fraud"] == 1:
                    st.markdown('<div class="fraud-alert"><h2 style="color:#e74c3c">🚨 FRAUD DETECTED</h2></div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<div class="safe-alert"><h2 style="color:#27ae60">✅ LEGITIMATE</h2></div>',
                                unsafe_allow_html=True)
                st.markdown("")
                c1, c2, c3 = st.columns(3)
                c1.metric("Risk Level",  result["risk_level"])
                c2.metric("Fraud Prob",  f"{result['fraud_probability']*100:.1f}%")
                c3.metric("Threshold",   f"{result['threshold_used']*100:.0f}%")

            with res_col2:
                st.plotly_chart(risk_gauge(result["fraud_probability"]), use_container_width=True)


# ─── MODE 2: Batch Upload ─────────────────────────────────────
else:
    st.subheader("Batch Transaction Upload")
    st.markdown("Upload a CSV with columns `V1–V28`, `Amount` (and optionally `Time`).")

    # Template download: one row of zeros
    template = pd.DataFrame([{f"V{i}": 0.0 for i in range(1, 29)} | {"Amount": 100.0, "Time": 50000.0}])
    st.download_button("⬇️ Download CSV Template", data=template.to_csv(index=False),
                       file_name="fraud_template.csv", mime="text/csv")

    uploaded = st.file_uploader("Upload Transactions CSV", type=["csv"])

    if uploaded:
        df_upload = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(df_upload):,}** transactions")
        st.dataframe(df_upload.head(5))

        if st.button("🔎 Run Batch Analysis", type="primary"):
            records = df_upload.to_dict(orient="records")
            with st.spinner(f"Analyzing {len(records):,} transactions..."):
                batch_result = call_batch_predict(records)

            if batch_result:
                fraud_pct = batch_result["flagged_fraud"] / batch_result["total"] * 100
                st.success(f"Done! Flagged **{batch_result['flagged_fraud']}** / "
                           f"{batch_result['total']} ({fraud_pct:.2f}%) as fraud")

                results_df = pd.DataFrame([{
                    "fraud_probability": r["fraud_probability"],
                    "is_fraud":          r["is_fraud"],
                    "risk_level":        r["risk_level"],
                } for r in batch_result["results"]])

                df_combined = pd.concat([df_upload.reset_index(drop=True), results_df], axis=1)

                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    risk_counts = results_df["risk_level"].value_counts().reset_index()
                    risk_counts.columns = ["Risk Level", "Count"]
                    fig = px.pie(risk_counts, values="Count", names="Risk Level",
                                 color_discrete_map={"LOW": "#27ae60", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"},
                                 title="Risk Level Distribution")
                    st.plotly_chart(fig, use_container_width=True)

                with chart_col2:
                    fig = px.histogram(results_df, x="fraud_probability", nbins=30,
                                       color_discrete_sequence=["#e74c3c"],
                                       title="Fraud Probability Distribution")
                    st.plotly_chart(fig, use_container_width=True)

                st.download_button("⬇️ Download Results CSV",
                                   data=df_combined.to_csv(index=False),
                                   file_name="fraud_predictions.csv", mime="text/csv")

                st.subheader("🚨 Flagged Transactions")
                flagged = df_combined[df_combined["is_fraud"] == 1]
                if len(flagged) > 0:
                    st.dataframe(flagged.sort_values("fraud_probability", ascending=False))
                else:
                    st.success("No fraud detected in this batch.")
