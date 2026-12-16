import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Explainable IDS — UNSW-NB15", layout="wide")
st.title("Explainable Intrusion Detection System (UNSW-NB15)")

summary_path = Path("artifacts/results/baseline_and_xai_summary.json")
detail_path = Path("artifacts/results/detailed_baseline_eval.joblib")
shap_path = Path("artifacts/results/shap_logistic_regression.joblib")
x_test_path = Path("data/processed/X_test.npy")
y_test_path = Path("data/processed/y_test.npy")
fnames_path = Path("data/processed/feature_names.joblib")
lr_model_path = Path("artifacts/models/logistic_regression.joblib")

if not summary_path.exists() or not detail_path.exists():
    st.error("Required result files are missing in artifacts/results/.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
detail = joblib.load(detail_path)

st.subheader("1. Baseline Model Comparison")
metrics_df = pd.DataFrame(summary["baseline_metrics"]).T
metrics_df["fpr"] = [
    detail["logistic_regression"]["false_positive_rate"],
    detail["extra_trees"]["false_positive_rate"],
]
st.dataframe(metrics_df.style.format("{:.4f}"), width="stretch")

col1, col2 = st.columns(2)
with col1:
    st.subheader("2. Top SHAP Features (Logistic Regression)")
    st.dataframe(pd.DataFrame(summary["top_shap_features"]), width="stretch")

with col2:
    st.subheader("3. Top Feature Importances (Extra Trees)")
    st.dataframe(pd.DataFrame(summary["top_et_features"]), width="stretch")

st.subheader("4. Extra Trees Per-Category Detection")
st.dataframe(detail["extra_trees"]["per_category"], width="stretch")

if shap_path.exists() and x_test_path.exists() and y_test_path.exists() and fnames_path.exists() and lr_model_path.exists():
    st.subheader("5. Local SHAP Sample Inspector (Logistic Regression)")
    shap_data = joblib.load(shap_path)
    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)
    fnames = joblib.load(fnames_path)
    lr_model = joblib.load(lr_model_path)

    sample_indices = shap_data["sample_indices"].tolist()
    default_idx = 11450 if 11450 in sample_indices else sample_indices[0]
    selected_idx = st.selectbox("Select SHAP-evaluated test index:", options=sample_indices, index=sample_indices.index(default_idx))
    pos = sample_indices.index(selected_idx)

    prob_attack = float(lr_model.predict_proba(X_test[[selected_idx]])[0, 1])
    pred_label = int(prob_attack >= 0.5)
    true_label = int(y_test[selected_idx])

    m1, m2, m3 = st.columns(3)
    m1.metric("True Label", f"{true_label} ({'Attack' if true_label == 1 else 'Normal'})")
    m2.metric("Predicted Label", f"{pred_label} ({'Attack' if pred_label == 1 else 'Normal'})")
    m3.metric("Attack Probability", f"{prob_attack:.4f}")

    local_df = pd.DataFrame(
        {
            "feature": fnames,
            "scaled_x": X_test[selected_idx],
            "shap_val": shap_data["shap_values"][pos],
        }
    )
    local_df["abs_shap"] = local_df["shap_val"].abs()
    local_df = local_df.sort_values("abs_shap", ascending=False).head(10)[["feature", "scaled_x", "shap_val"]]
    st.dataframe(local_df, width="stretch")

mlp_eval_path = Path("artifacts/results/pytorch_mlp_eval.json")
if mlp_eval_path.exists():
    st.subheader("6. PyTorch TabularMLP Evaluation (Threshold 0.50 vs 0.70)")
    mlp_data = json.loads(mlp_eval_path.read_text(encoding="utf-8"))
    mlp_df = pd.DataFrame(
        {
            "Threshold 0.50": mlp_data["threshold_0_5"],
            "Threshold 0.70": mlp_data["threshold_0_7"],
        }
    ).T[["accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "fp", "fn", "tp", "tn"]]
    st.dataframe(
        mlp_df.style.format(
            {
                "accuracy": "{:.4f}",
                "precision": "{:.4f}",
                "recall": "{:.4f}",
                "f1": "{:.4f}",
                "roc_auc": "{:.4f}",
                "fpr": "{:.4f}",
            }
        ),
        width="stretch",
    )

st.subheader("7. Top Features Visual Comparison (SHAP vs. Extra Trees)")
c1, c2 = st.columns(2)
with c1:
    shap_df = pd.DataFrame(summary["top_shap_features"])
    if not shap_df.empty:
        st.caption("Logistic Regression — Top SHAP Features")
        st.bar_chart(shap_df.set_index(shap_df.columns[0])[shap_df.columns[1]], width="stretch")
with c2:
    et_df = pd.DataFrame(summary["top_et_features"])
    if not et_df.empty:
        st.caption("Extra Trees — Top Feature Importances")
        st.bar_chart(et_df.set_index(et_df.columns[0])[et_df.columns[1]], width="stretch")

baseline_detail_path = Path("artifacts/results/detailed_baseline_eval.joblib")
if baseline_detail_path.exists():
    st.subheader("8. Extra Trees Per-Category Detection & FPR Analysis")
    raw_detail = joblib.load(baseline_detail_path)
    et_detail = raw_detail.get("extra_trees", raw_detail) if isinstance(raw_detail, dict) else {}
    if isinstance(et_detail, dict) and "false_positive_rate" in et_detail:
        st.caption(f"Extra Trees False Positive Rate (FPR): {et_detail['false_positive_rate']:.4f}")
    cat_df = et_detail.get("per_category") if isinstance(et_detail, dict) else None
    if cat_df is not None and len(cat_df) > 0:
        st.dataframe(
            cat_df.copy().style.format({"true_label_mean": "{:.1f}", "rate": "{:.4f}"}),
            width="stretch",
        )
    else:
        st.info("Per-category breakdown not found inside detailed_baseline_eval.joblib.")


st.subheader("9. Fuzzers & Threshold Trade-Off Summary")
st.caption("Extra Trees missed Fuzzers show lower num__rate and num__ct_state_ttl with higher num__dttl (median prob 0.4250).")
st.dataframe(
    [
        {"Model": "Extra Trees", "Threshold": 0.50, "Fuzzers Recall": 0.8868, "Overall FPR": 0.2874},
        {"Model": "Extra Trees", "Threshold": 0.42, "Fuzzers Recall": 0.9472, "Overall FPR": 0.3410},
        {"Model": "TabularMLP", "Threshold": 0.50, "Fuzzers Recall": 0.8182, "Overall FPR": None},
        {"Model": "TabularMLP", "Threshold": 0.70, "Fuzzers Recall": 0.5660, "Overall FPR": None},
    ],
    width="stretch",
)


# /* SOC_CYBER_CONSOLE_THEME */
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0d2230 0%, #070b12 55%, #05070c 100%);
        color: #e6f1ff;
    }
    [data-testid="stHeader"] {
        background: rgba(7, 11, 18, 0.75);
        backdrop-filter: blur(8px);
    }
    h1, h2, h3, .stSubheader {
        color: #38f2ff !important;
        letter-spacing: 0.03em;
        font-family: "Segoe UI", Consolas, monospace;
    }
    [data-testid="stMetricValue"] {
        color: #2ee59d !important;
        font-family: Consolas, monospace;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(56, 242, 255, 0.25);
        border-radius: 10px;
        overflow: hidden;
    }
    .soc-banner {
        padding: 14px 18px;
        border-radius: 10px;
        border: 1px solid rgba(56, 242, 255, 0.35);
        background: linear-gradient(90deg, rgba(14, 34, 48, 0.92), rgba(10, 20, 32, 0.85));
        margin-bottom: 16px;
        font-family: Consolas, monospace;
    }
    .soc-banner-title {
        color: #38f2ff;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .soc-banner-sub {
        color: #9fb3c8;
        font-size: 0.85rem;
    }
    </style>
    <div class="soc-banner">
        <div class="soc-banner-title">[ EXPLAINABLE_IDS // THREAT TELEMETRY &amp; XAI CONSOLE ]</div>
        <div class="soc-banner-sub">STATUS: ONLINE &nbsp;|&nbsp; MODELS: EXTRA TREES &amp; TABULARMLP &nbsp;|&nbsp; EXPLAINABILITY: SHAP</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# /* SOC_KPI_ROW */
st.markdown("### [ TELEMETRY SNAPSHOT // FUZZERS & THRESHOLD ]")
c1, c2, c3, c4 = st.columns(4)
c1.metric("ET Fuzzers @ 0.50", "88.68%", "FPR 0.2874")
c2.metric("ET Fuzzers @ 0.42", "94.72%", "+6.04% recall | FPR 0.3410")
c3.metric("MLP Fuzzers @ 0.50", "81.82%", "1,102/6,062 FN")
c4.metric("Missed Median Prob", "0.4250", "rate, ct_state_ttl, dttl")
