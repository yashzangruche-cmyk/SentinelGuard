from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "creditcard.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

def select_threshold(y, probs, fn_cost, fp_cost):
    best_t, best_cost = 0.5, float("inf")
    for t in np.linspace(0.01, 0.99, 99):
        pred = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t, best_cost

def main():
    p = argparse.ArgumentParser(description="Train SentinelGuard models")
    p.add_argument("--no-smote", action="store_true", help="Disable SMOTE for comparison")
    p.add_argument("--fraud-weight", type=float, default=5.0, help="Cost-sensitive fraud-class sample weight")
    p.add_argument("--fn-cost", type=float, default=10.0, help="Relative cost of a missed fraud")
    p.add_argument("--fp-cost", type=float, default=1.0, help="Relative cost of a false alarm")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset missing: {DATA}\nCopy your creditcard.csv into the data folder.")
    if min(a.fraud_weight, a.fn_cost, a.fp_cost) <= 0:
        raise ValueError("All cost/weight values must be positive.")
    df = pd.read_csv(DATA)
    if "Class" not in df.columns:
        raise ValueError("Dataset needs a 'Class' column (0=legitimate, 1=fraud).")
    if df["Class"].isna().any() or not set(df["Class"].astype(int).unique()).issubset({0,1}):
        raise ValueError("Class must contain only non-missing values 0 and 1.")
    X = df.drop(columns=["Class"]).select_dtypes(include=[np.number]).copy()
    y = df["Class"].astype(int)
    if X.empty or X.isna().any().any():
        raise ValueError("Numeric feature columns are required; clean missing values first.")
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Need both classes and at least 5 rows in the minority class.")
    names = X.columns.tolist()

    # Split first. Preprocessing and oversampling are fit only on training data.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=a.seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.20, stratify=y_trainval, random_state=a.seed)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(X_train)
    x_val = scaler.transform(X_val)
    x_test = scaler.transform(X_test)

    x_fit, y_fit = x_train, y_train.to_numpy()
    if not a.no_smote:
        from imblearn.over_sampling import SMOTE
        minority = int(y_train.value_counts().min())
        sampler = SMOTE(random_state=a.seed, k_neighbors=min(5, minority - 1))
        x_fit, y_fit = sampler.fit_resample(x_train, y_train)
        print(f"SMOTE applied to TRAIN split only: {len(x_train)} -> {len(x_fit)} rows")
    else:
        print("SMOTE disabled.")

    # Cost-sensitive learning: a larger weight is assigned to fraud examples.
    weights = np.where(np.asarray(y_fit) == 1, a.fraud_weight, 1.0)
    model = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, objective="binary:logistic",
        eval_metric="aucpr", random_state=a.seed, n_jobs=-1)
    model.fit(x_fit, y_fit, sample_weight=weights)
    val_probs = model.predict_proba(x_val)[:, 1]
    threshold, val_cost = select_threshold(y_val.to_numpy(), val_probs, a.fn_cost, a.fp_cost)

    # Autoencoder-style reconstruction network: bottleneck MLPRegressor,
    # trained on legitimate TRAIN rows only (no fraud examples in its fit set).
    normal_train = x_train[np.asarray(y_train) == 0]
    autoencoder = MLPRegressor(hidden_layer_sizes=(24, 8, 24), activation="relu",
        solver="adam", alpha=1e-4, learning_rate_init=0.001,
        max_iter=120, early_stopping=True, random_state=a.seed)
    autoencoder.fit(normal_train, normal_train)
    val_recon = autoencoder.predict(x_val)
    val_errors = np.mean((x_val - val_recon) ** 2, axis=1)
    normal_errors = val_errors[np.asarray(y_val) == 0]
    anomaly_cutoff = float(max(np.quantile(normal_errors, 0.995), 1e-12))

    test_probs = model.predict_proba(x_test)[:, 1]
    test_pred = (test_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0,1]).ravel()
    metrics = {
        "test_rows": int(len(y_test)), "threshold_selected_on_validation": threshold,
        "validation_cost": float(val_cost), "fraud_training_weight": float(a.fraud_weight),
        "false_negative_cost_assumption": float(a.fn_cost), "false_positive_cost_assumption": float(a.fp_cost),
        "smote_enabled": not a.no_smote,
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_probs)),
        "pr_auc": float(average_precision_score(y_test, test_probs)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    }
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    bundle = {"model": model, "scaler": scaler, "autoencoder": autoencoder,
        "feature_names": names, "threshold": threshold, "anomaly_cutoff": anomaly_cutoff,
        "risk_weights": {"xgboost": 0.8, "autoencoder": 0.2},
        "training_config": {"smote": not a.no_smote, "fraud_weight": a.fraud_weight,
            "fn_cost": a.fn_cost, "fp_cost": a.fp_cost}}
    joblib.dump(bundle, MODELS / "sentinelguard_model.joblib")
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nHeld-out TEST metrics (not training metrics):")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model bundle: {MODELS / 'sentinelguard_model.joblib'}")
    print(f"Saved evaluation: {REPORTS / 'metrics.json'}")

if __name__ == "__main__":
    main()
