from pathlib import Path
import json, os
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="SentinelGuard", page_icon="🛡️", layout="wide")
API_URL = st.sidebar.text_input("FastAPI URL", os.getenv("SENTINEL_API_URL", "http://127.0.0.1:8000")).rstrip("/")
st.title("🛡️ SentinelGuard")
st.subheader("Banking Fraud Intelligence & Explainable Risk Scoring")
st.caption("XGBoost • Autoencoder anomaly detection • Cost-sensitive learning • SHAP")
try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
    if not health.get("model_loaded"):
        st.error(f"Backend/model not ready: {health.get('detail', 'Train the model first.')}")
        st.stop()
    features = requests.get(f"{API_URL}/features", timeout=5).json()["features"]
    st.success(f"API connected · {len(features)} features loaded")
except Exception as e:
    st.error(f"Cannot connect to API at {API_URL}. Start FastAPI first. Details: {e}")
    st.stop()

csv = ROOT / "data" / "creditcard.csv"
mode = st.radio("Transaction input", ["Choose from dataset", "Enter manually"], horizontal=True)
payload = {}; actual = None
if mode == "Choose from dataset":
    if not csv.exists(): st.error("Put creditcard.csv inside the data folder."); st.stop()
    df = pd.read_csv(csv)
    idx = st.number_input("Dataset row", min_value=0, max_value=len(df)-1, value=0, step=1)
    row = df.iloc[int(idx)]
    payload = {f: float(row[f]) for f in features}
    if "Class" in row.index: actual = int(row["Class"])
    with st.expander("Transaction values"): st.dataframe(pd.DataFrame([payload]), use_container_width=True)
else:
    st.caption("Enter numerical values. Defaults are zero; use realistic dataset values for a meaningful demo.")
    cols = st.columns(3)
    for i, f in enumerate(features):
        with cols[i % 3]: payload[f] = st.number_input(f, value=0.0, format="%.6f", key=f"input_{f}")

if st.button("ANALYZE TRANSACTION", type="primary", use_container_width=True):
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=30); r.raise_for_status(); result = r.json()
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", result["result"])
        c2.metric("Fraud probability", f"{result['fraud_probability']:.2%}")
        c3.metric("Combined risk score", f"{result['combined_risk_score']:.2%}")
        st.metric("Risk level", result["risk_level"])
        st.progress(float(result["combined_risk_score"]))
        st.caption(result["notice"])
        if actual is not None: st.write("Actual dataset label (demo comparison only):", "FRAUD" if actual else "LEGITIMATE")
        with st.expander("Individual SHAP explanation"):
            ex = requests.post(f"{API_URL}/explain", json=payload, timeout=30)
            if ex.ok:
                data = ex.json(); st.write("Base value:", data["base_value"])
                sdf = pd.DataFrame(data["top_features"]); st.dataframe(sdf, use_container_width=True)
                fig, ax = plt.subplots(figsize=(8, 4)); ordered = sdf.sort_values("shap_value")
                ax.barh(ordered["feature"], ordered["shap_value"]); ax.set_xlabel("SHAP value")
                st.pyplot(fig); plt.close(fig)
            else: st.warning(ex.text)
    except Exception as e: st.error(f"Analysis failed: {e}")

st.divider(); st.subheader("Global SHAP feature importance")
if st.button("Load global SHAP"):
    try:
        r = requests.get(f"{API_URL}/global-explain", timeout=60); r.raise_for_status()
        gd = pd.DataFrame(r.json()["feature_importance"]); st.dataframe(gd, use_container_width=True)
        fig, ax = plt.subplots(figsize=(9, 6)); p = gd.sort_values("mean_abs_shap")
        ax.barh(p["feature"], p["mean_abs_shap"]); ax.set_xlabel("Mean |SHAP value|")
        st.pyplot(fig); plt.close(fig)
    except Exception as e: st.error(f"Global explanation failed: {e}")

metrics_file = ROOT / "reports" / "metrics.json"
if metrics_file.exists():
    st.divider(); st.subheader("Held-out test evaluation")
    m = json.loads(metrics_file.read_text())
    cols = st.columns(4)
    for col, key in zip(cols, ["accuracy", "precision", "recall", "f1"]): col.metric(key.title(), f"{m[key]:.4f}")
    st.write("ROC-AUC:", m["roc_auc"], "· PR-AUC:", m["pr_auc"])
    st.json(m["confusion_matrix"])
st.caption("Educational project prototype. Not for production banking decisions.")
