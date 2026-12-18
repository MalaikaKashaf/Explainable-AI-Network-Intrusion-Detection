import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# /* ENTERPRISE_SOC_UI_SYSTEM */
import html as _html
import pandas as _pd

try:
    import plotly.graph_objects as _go
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False

st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] {
            font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .stApp {
            background-color: #080F1C;
            color: #E5EAF2;
        }
        [data-testid="stHeader"] {
            background-color: rgba(8, 15, 28, 0.85);
            border-bottom: 1px solid rgba(34, 211, 238, 0.14);
        }
        [data-testid="stSidebar"] {
            background-color: #101B2D;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .soc-hero {
            background: linear-gradient(135deg, #101B2D 0%, #142238 100%);
            border: 1px solid rgba(34, 211, 238, 0.25);
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 20px;
        }
        .soc-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #22D3EE;
            background: rgba(34, 211, 238, 0.10);
            border: 1px solid rgba(34, 211, 238, 0.28);
            border-radius: 999px;
            padding: 4px 10px;
            margin-bottom: 10px;
        }
        .soc-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #E5EAF2;
            margin: 0 0 6px 0;
            line-height: 1.25;
        }
        .soc-subtitle {
            font-size: 0.92rem;
            color: #94A3B8;
            margin: 0;
        }
        .soc-sec-header {
            margin-top: 28px;
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        }
        .soc-sec-title {
            font-size: 1.15rem;
            font-weight: 600;
            color: #E5EAF2;
            margin: 0;
        }
        .soc-sec-sub {
            font-size: 0.84rem;
            color: #94A3B8;
            margin: 2px 0 0 0;
        }
        [data-testid="metric-container"] {
            background-color: #142238;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 14px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8 !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }
        [data-testid="stMetricValue"] {
            color: #E5EAF2 !important;
            font-size: 1.35rem !important;
            font-weight: 700 !important;
        }
        .soc-table-wrap {
            background-color: #101B2D;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 6px;
            margin-top: 8px;
            margin-bottom: 18px;
            overflow-x: auto;
        }
        table.soc-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.86rem;
            color: #E5EAF2;
        }
        table.soc-table thead th {
            background-color: #142238;
            color: #22D3EE;
            font-weight: 600;
            text-align: left;
            padding: 11px 14px;
            border-bottom: 1px solid rgba(34, 211, 238, 0.25);
            white-space: nowrap;
        }
        table.soc-table tbody td {
            padding: 10px 14px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
            vertical-align: middle;
        }
        table.soc-table tbody tr:nth-child(even) {
            background-color: rgba(20, 34, 56, 0.45);
        }
        table.soc-table tbody tr:hover {
            background-color: rgba(59, 130, 246, 0.14);
        }
        table.soc-table td.num-col, table.soc-table th.num-col {
            text-align: right;
            font-variant-numeric: tabular-nums;
        }
    </style>
    <div class="soc-hero">
        <div class="soc-badge">SOC Threat Intelligence &bull; Explainable AI</div>
        <h1 class="soc-title">Explainable Network Intrusion Detection Console</h1>
        <p class="soc-subtitle">UNSW-NB15 Intrusion Analytics &bull; Baseline &amp; Neural Classifiers &bull; SHAP Attribution &amp; Threshold Sensitivity</p>
    </div>
    """,
    unsafe_allow_html=True,
)

def render_soc_table(df_or_rows, max_rows=25, **kwargs):
    if hasattr(df_or_rows, "data"):
        df_or_rows = df_or_rows.data
    if isinstance(df_or_rows, _pd.DataFrame):
        df = df_or_rows.head(max_rows).copy()
    else:
        df = _pd.DataFrame(df_or_rows).head(max_rows).copy()
    if df.empty:
        st.info("No tabular records available.")
        return
    headers = []
    numeric_cols = set()
    for col in df.columns:
        is_num = _pd.api.types.is_numeric_dtype(df[col])
        if is_num:
            numeric_cols.add(col)
        cls = ' class="num-col"' if is_num else ""
        headers.append(f"<th{cls}>{_html.escape(str(col))}</th>")
    body_rows = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if _pd.isna(val):
                disp = "&mdash;"
            elif isinstance(val, float):
                disp = f"{val:.4f}"
            else:
                _html.escape(str(val))
                disp = _html.escape(str(val))
            cls = ' class="num-col"' if col in numeric_cols else ""
            cells.append(f"<td{cls}>{disp}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    table_html = (
        '<div class="soc-table-wrap"><table class="soc-table">'
        "<thead><tr>" + "".join(headers) + "</tr></thead>"
        "<tbody>" + "".join(body_rows) + "</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

def render_soc_hbar(labels, values, title, x_label, color="#22D3EE"):
    if not _HAS_PLOTLY or len(labels) == 0:
        return False
    fig = _go.Figure(
        _go.Bar(
            x=list(values)[::-1],
            y=[str(x) for x in labels][::-1],
            orientation="h",
            marker=dict(color=color, line=dict(width=0)),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#E5EAF2", size=14, family="Inter, sans-serif")),
        paper_bgcolor="#101B2D",
        plot_bgcolor="#101B2D",
        font=dict(color="#94A3B8", family="Inter, sans-serif", size=12),
        xaxis=dict(title=x_label, gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.06)"),
        margin=dict(l=16, r=16, t=42, b=36),
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True)
    return True



st.set_page_config(page_title="Explainable IDS — UNSW-NB15", layout="wide")

# /* SIMPLE_PROJECT_GUIDE_BANNER */
st.info(
    "**What This Project Does (In Simple Words):** "
    "This dashboard analyzes network traffic records from the **UNSW-NB15** dataset to tell **Normal** traffic apart from **Attack** traffic "
    "(such as *Fuzzers*). **Attack Score** shows how suspicious a record looks (0 to 1), **Alert Threshold** sets how strict the alarm is "
    "(lower threshold catches more attacks but may raise more false alarms), and **SHAP** shows which network features influenced the decision."
)


# /* THRESHOLD_SAMPLE_HELPER */
with st.expander("How to Read Attack Score & Alert Threshold (Simple Guide)", expanded=False):
    st.markdown(
        """
        - **Attack Score (0.00 to 1.00):** Model's confidence that a network traffic record is suspicious.
          - Near **0.00** → looks like **Normal** traffic.
          - Near **1.00** → looks like an **Attack**.
        - **Alert Threshold:** The cutoff line for raising an alarm.
          - **If Score ≥ Threshold** → flagged as **Attack Alert**.
          - **If Score < Threshold** → treated as **Normal**.
        - **Trade-off Example:**
          - **Lower Threshold (e.g., 0.30):** Catches more attacks (**higher Recall**), but may flag some normal traffic (**more False Alarms**).
          - **Higher Threshold (e.g., 0.70):** Fewer false alarms (**higher Precision**), but may miss subtle attacks like *Fuzzers*.
        """
    )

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
render_soc_table(metrics_df.style.format("{:.4f}"), width="stretch")

col1, col2 = st.columns(2)
with col1:
    st.subheader("2. Top SHAP Features (Logistic Regression)")
    render_soc_table(pd.DataFrame(summary["top_shap_features"]), width="stretch")

with col2:
    st.subheader("3. Top Feature Importances (Extra Trees)")
    render_soc_table(pd.DataFrame(summary["top_et_features"]), width="stretch")

st.subheader("4. Extra Trees Per-Category Detection")
render_soc_table(detail["extra_trees"]["per_category"], width="stretch")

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
    render_soc_table(local_df, width="stretch")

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
    render_soc_table(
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
        render_soc_table(
            cat_df.copy().style.format({"true_label_mean": "{:.1f}", "rate": "{:.4f}"}),
            width="stretch",
        )
    else:
        st.info("Per-category breakdown not found inside detailed_baseline_eval.joblib.")


st.subheader("9. Fuzzers & Threshold Trade-Off Summary")
st.caption("Extra Trees missed Fuzzers show lower num__rate and num__ct_state_ttl with higher num__dttl (median prob 0.4250).")
render_soc_table(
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

# /* ATTACK_CATEGORY_BREAKDOWN_SECTION */
with st.expander("Attack Category Breakdown (UNSW-NB15 Test Set)", expanded=True):
    import json as _json
    import pandas as _pd
    from pathlib import Path as _Path

    _cat_file = _Path("artifacts/results/attack_category_breakdown.json")
    if _cat_file.exists():
        _cat_data = _json.loads(_cat_file.read_text(encoding="utf-8"))
        _rows = _cat_data.get("categories", [])
        if _rows:
            _df_cat = _pd.DataFrame(_rows)
            st.caption(f"Total test samples: {_cat_data.get('total_test_samples', len(_df_cat))}")
            st.dataframe(_df_cat, use_container_width=True, hide_index=True)
    else:
        st.info("Run category breakdown script to generate artifacts/results/attack_category_breakdown.json.")

# /* DETECTION_TRADEOFF_SHAP_SECTION */
with st.expander("Attack Catch Rate, False Alarms & Top SHAP Summary", expanded=False):
    import json as _json
    from pathlib import Path as _Path

    _sup_file = _Path("artifacts/results/supervised_category_metrics.json")
    _shap_file = _Path("artifacts/results/shap_comparison_summary.json")

    if _sup_file.exists():
        _sup = _json.loads(_sup_file.read_text(encoding="utf-8"))
        _et_rows = _sup.get("extra_trees", [])
        if _et_rows:
            st.markdown("**Key Category Insights (Attack Catch vs. False Alarms):**")
            for _r in _et_rows:
                _cat = _r.get("category")
                if _cat == "Normal":
                    st.write(f"- **Normal:** {_r.get('false_positives')} false alarms out of {_r.get('samples')} ({_r.get('false_alarm_rate_pct')}%).")
                elif _cat in {"Fuzzers", "Exploits", "Generic", "Worms"}:
                    st.write(
                        f"- **{_cat}:** {_r.get('caught_tp')} caught, {_r.get('missed_fn')} missed "
                        f"({_r.get('detection_rate_pct')}% recall out of {_r.get('samples')})."
                    )

    if _shap_file.exists():
        _sh = _json.loads(_shap_file.read_text(encoding="utf-8"))
        _top = _sh.get("top_features", [])[:5]
        if _top:
            st.markdown("**Top Mean |SHAP| Features (Association, Not Causation):**")
            st.write(", ".join([f"{t['feature']} ({t['mean_abs_shap']})" for t in _top]))

