import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = ARTIFACTS_DIR / "best_model.pkl"
SCALER_PATH = MODELS_DIR / "robust_scaler.pkl"
CONFIG_PATH = MODELS_DIR / "model_config.json"
SAMPLES_PATH = ARTIFACTS_DIR / "sample_transactions.csv"
COMPARISON_PATH = PROJECT_ROOT / "outputs" / "model_comparison_results.csv"
PCA_CLUSTERS_PATH = PROJECT_ROOT / "outputs" / "pca_anomaly_clusters.png"
PERFORMANCE_CHART_PATH = PROJECT_ROOT / "outputs" / "model_performance_comparison.png"

# Load trained model, scaler, and config (all produced by Phase 4 training).
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
feature_columns = config["feature_columns"]
best_model_name = config["best_model"]
threshold = float(config["thresholds"][best_model_name])


def scale_input(df: pd.DataFrame) -> pd.DataFrame:
    scaled = df.copy()
    scaled[["Time", "Amount"]] = scaler.transform(scaled[["Time", "Amount"]])
    return scaled


def anomaly_score(df_scaled: pd.DataFrame) -> float:
    """Higher = more anomalous. Mirrors training scoring (train_phase4.py).

    Isolation Forest / LOF(novelty=True) / One-Class SVM expose
    ``decision_function`` where higher = more normal-like, so we negate it.
    Mini-Batch K-Means has no decision_function, so we use distance to the
    nearest cluster (higher = more anomalous).
    """
    X = df_scaled[feature_columns].values
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)[0]
        return float(-raw)
    return float(np.min(model.transform(X), axis=1)[0])


def is_anomaly(df_scaled: pd.DataFrame) -> bool:
    return bool(anomaly_score(df_scaled) >= threshold)


# Load preset samples (one normal, one fraud) saved during training.
samples_df = pd.read_csv(SAMPLES_PATH)
normal_sample = samples_df[samples_df["label_name"] == "Normal Transaction"].iloc[0]
fraud_sample = samples_df[samples_df["label_name"] == "Fraud Transaction"].iloc[0]

# Sanity check: the fraud preset must score above threshold so it reliably flags.
_fraud_preset_valid = bool(
    is_anomaly(scale_input(fraud_sample[[c for c in feature_columns]].to_frame().T))
)

# Load the 4-model comparison results produced during training (if available).
try:
    comparison_df = pd.read_csv(COMPARISON_PATH)
except Exception:
    comparison_df = pd.DataFrame()

st.set_page_config(page_title="AI Fraud Detector", page_icon="🛡️", layout="centered")

if not _fraud_preset_valid:
    st.warning(
        "⚠️ The 'Suspicious/Fraud' preset sample does not exceed the anomaly threshold. "
        "Update artifacts/sample_transactions.csv with a verified anomalous transaction."
    )

st.title("🛡️ Unsupervised Credit Card Fraud Detector")
st.write(
    f"Test the trained **{best_model_name}** anomaly-detection model. "
    "The result flags a *potential anomaly*; it is not a confirmed fraud verdict."
)

# Model Benchmark Comparison Dashboard
st.divider()
with st.expander("📊 Model Benchmark Comparison (Training Results)", expanded=True):
    if not comparison_df.empty:
        st.dataframe(comparison_df, width="stretch", hide_index=True)
        st.caption("Metrics computed on the held-out test set during training.")

        # Chart 1: PCA anomaly clusters
        st.subheader("🔍 PCA Projection — Normal vs Detected Anomalies")
        if PCA_CLUSTERS_PATH.exists():
            st.image(Image.open(PCA_CLUSTERS_PATH), width="stretch")
        else:
            st.info("PCA clusters image not found at outputs/pca_anomaly_clusters.png.")

        # Chart 2: model performance comparison
        st.subheader("📈 Model Performance Comparison")
        if PERFORMANCE_CHART_PATH.exists():
            st.image(Image.open(PERFORMANCE_CHART_PATH), width="stretch")
        else:
            st.info("Performance chart not found at outputs/model_performance_comparison.png.")
    else:
        st.info("No model comparison results found at outputs/model_comparison_results.csv.")

# Sidebar Presets
st.sidebar.header("⚡ Quick Test Presets")
preset = st.sidebar.radio(
    "Choose an input preset:",
    ["Normal Transaction Preset", "Suspicious/Fraud Preset", "Custom User Input (Zero Baseline)"],
)

if preset == "Normal Transaction Preset":
    base_row = normal_sample.copy()
elif preset == "Suspicious/Fraud Preset":
    base_row = fraud_sample.copy()
else:
    base_row = pd.Series(np.zeros(len(feature_columns)), index=feature_columns)

# Drop the label_name column if present so we only keep the 30 features.
base_row = base_row[[c for c in feature_columns]]

# User Input Form
col1, col2 = st.columns(2)
with col1:
    time_val = st.number_input("Time (seconds)", value=float(base_row["Time"]), step=100.0)
    v1 = st.slider("Feature V1 (PCA)", -35.0, 10.0, float(np.clip(base_row["V1"], -35.0, 10.0)))
    v2 = st.slider("Feature V2 (PCA)", -20.0, 25.0, float(np.clip(base_row["V2"], -20.0, 25.0)))
    v3 = st.slider("Feature V3 (PCA)", -35.0, 10.0, float(np.clip(base_row["V3"], -35.0, 10.0)))

with col2:
    amount_val = st.number_input("Transaction Amount ($)", min_value=0.0, value=float(base_row["Amount"]), step=10.0)
    v4 = st.slider("Feature V4 (PCA)", -10.0, 20.0, float(np.clip(base_row["V4"], -10.0, 20.0)))
    v14 = st.slider("Feature V14 (Key Fraud Indicator)", -25.0, 10.0, float(np.clip(base_row["V14"], -25.0, 10.0)))
    v17 = st.slider("Feature V17 (Key Fraud Indicator)", -25.0, 10.0, float(np.clip(base_row["V17"], -25.0, 10.0)))

# Build the 30-feature input row with user edits
input_data = pd.DataFrame([base_row])
input_data["Time"] = time_val
input_data["Amount"] = amount_val
input_data["V1"] = v1
input_data["V2"] = v2
input_data["V3"] = v3
input_data["V4"] = v4
input_data["V14"] = v14
input_data["V17"] = v17

# Ensure correct feature order
input_data = input_data[feature_columns]

# Scale Time and Amount
input_scaled = scale_input(input_data)

# Predict Button
if st.button("🔍 Analyze Transaction", type="primary", use_container_width=True):
    score = anomaly_score(input_scaled)
    flagged = is_anomaly(input_scaled)

    st.divider()
    if flagged:
        st.error(
            f"🚨 **POTENTIAL ANOMALY DETECTED**\n\n"
            f"**Anomaly Score:** `{score:.4f}`\n"
            f"**Threshold:** `{threshold:.4f}`\n"
            f"This transaction looks unusual and warrants review."
        )
    else:
        st.success(
            f"✅ **NORMAL-LOOKING TRANSACTION**\n\n"
            f"**Anomaly Score:** `{score:.4f}`\n"
            f"**Threshold:** `{threshold:.4f}`\n"
            f"This transaction does not appear anomalous."
        )
