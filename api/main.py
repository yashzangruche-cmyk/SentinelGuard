from pathlib import Path
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentinelguard_model.joblib"
app = FastAPI(title="SentinelGuard Fraud Intelligence API", version="1.0")

@lru_cache(maxsize=1)
def load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python training/train.py")
    return joblib.load(MODEL_PATH)

def preprocess(payload: dict):
    bundle = load_bundle()
    names = bundle["feature_names"]
    missing = [n for n in names if n not in payload]
    extra = [n for n in payload if n not in names]
    if missing or extra:
        raise HTTPException(status_code=422, detail={"missing": missing, "unexpected": extra})
    try:
        raw = np.array([[float(payload[n]) for n in names]], dtype=float)
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail="All feature values must be numeric.")
    if not np.isfinite(raw).all():
        raise HTTPException(status_code=422, detail="Feature values must be finite.")
    scaled = bundle["scaler"].transform(pd.DataFrame(raw, columns=names))
    return bundle, raw, scaled

@app.get("/health")
def health():
    try:
        b = load_bundle()
        return {"status": "ok", "model_loaded": True, "features": len(b["feature_names"])}
    except Exception as e:
        return {"status": "not_ready", "model_loaded": False, "detail": str(e)}

@app.get("/features")
def features():
    try: return {"features": load_bundle()["feature_names"]}
    except Exception as e: raise HTTPException(status_code=503, detail=str(e))

@app.post("/predict")
def predict(payload: dict):
    b, raw, x = preprocess(payload)
    fraud_prob = float(b["model"].predict_proba(x)[0, 1])
    reconstructed = b["autoencoder"].predict(x)
    recon_error = float(np.mean((x - reconstructed) ** 2))
    anomaly = float(np.clip(recon_error / max(float(b["anomaly_cutoff"]), 1e-12), 0, 1))
    w = b.get("risk_weights", {"xgboost": 0.8, "autoencoder": 0.2})
    combined = float(np.clip(w["xgboost"] * fraud_prob + w["autoencoder"] * anomaly, 0, 1))
    threshold = float(b["threshold"])
    pred = int(fraud_prob >= threshold)
    level = "HIGH" if combined >= 0.70 else "MEDIUM" if combined >= 0.35 else "LOW"
    return {"prediction": pred, "result": "FRAUDULENT" if pred else "LEGITIMATE",
        "fraud_probability": fraud_prob, "anomaly_score": anomaly,
        "reconstruction_error": recon_error, "combined_risk_score": combined,
        "risk_level": level, "decision_threshold": threshold,
        "notice": "Educational demo score, not a calibrated banking decision."}

@app.post("/explain")
def explain(payload: dict):
    b, raw, x = preprocess(payload)
    try:
        import shap
        explainer = shap.TreeExplainer(b["model"])
        vals = explainer.shap_values(x)
        if isinstance(vals, list): vals = vals[1] if len(vals) > 1 else vals[0]
        vals = np.asarray(vals)
        if vals.ndim == 3: vals = vals[:, :, 1]
        row = vals[0]
        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)): base = np.asarray(base).reshape(-1)[-1]
        items = [{"feature": n, "original_value": float(raw[0, i]), "shap_value": float(row[i])}
            for i, n in enumerate(b["feature_names"])]
        items.sort(key=lambda z: abs(z["shap_value"]), reverse=True)
        return {"explanation_type": "XGBoost SHAP", "base_value": float(base), "top_features": items[:10]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SHAP failed: {e}")

@app.get("/global-explain")
def global_explain():
    try:
        import shap
        b = load_bundle(); path = ROOT / "data" / "creditcard.csv"
        if not path.exists(): raise FileNotFoundError("data/creditcard.csv missing")
        df = pd.read_csv(path)
        xdf = df[b["feature_names"]].sample(n=min(250, len(df)), random_state=42)
        x = b["scaler"].transform(xdf)
        explainer = shap.TreeExplainer(b["model"])
        vals = explainer.shap_values(x)
        if isinstance(vals, list): vals = vals[1] if len(vals) > 1 else vals[0]
        vals = np.asarray(vals)
        if vals.ndim == 3: vals = vals[:, :, 1]
        imp = np.abs(vals).mean(axis=0); order = np.argsort(imp)[::-1][:20]
        return {"feature_importance": [{"feature": b["feature_names"][i], "mean_abs_shap": float(imp[i])} for i in order]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
