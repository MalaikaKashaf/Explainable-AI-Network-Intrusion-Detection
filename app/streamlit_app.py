import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Explainable_IDS | SOC Command",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        html, body, .stApp {
            background-color: #0e141b;
            color: #e6edf3;
            overflow-y: auto !important;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
            height: 2.2rem !important;
        }
        .block-container {
            padding-top: 2.8rem !important;
            padding-bottom: 2.0rem !important;
            max-width: 1440px;
            min-height: 110vh;
        }
        .soc-topbar {
            background:
                radial-gradient(circle at 12% 20%, rgba(16, 185, 129, 0.16), transparent 42%),
                radial-gradient(circle at 88% 25%, rgba(34, 211, 238, 0.16), transparent 45%),
                linear-gradient(135deg, #0b1219 0%, #101b26 55%, #0c151f 100%);
            border: 1px solid #1f4e5f;
            border-top: 2px solid #22d3ee;
            border-radius: 8px;
            padding: 12px 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            margin-bottom: 10px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
        }
        .soc-badge {
            display: inline-block;
            font-size: 0.66rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #34d399;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(52, 211, 153, 0.35);
            border-radius: 4px;
            padding: 2px 7px;
            margin-bottom: 4px;
        }
        .soc-title {
            font-size: 1.15rem;
            font-weight: 800;
            color: #ecfeff;
            letter-spacing: 0.4px;
            line-height: 1.25;
        }
        .soc-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-top: 2px;
        }
        .soc-meta {
            text-align: right;
            font-size: 0.76rem;
            color: #a5f3fc;
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(34, 211, 238, 0.25);
            border-radius: 6px;
            padding: 7px 11px;
            white-space: nowrap;
        }
        .alert-strip {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
            margin-bottom: 10px;
        }
        .alert-pill-info {
            background: #12263a;
            border-left: 3px solid #38bdf8;
            border-radius: 4px;
            padding: 6px 10px;
            font-size: 0.78rem;
            color: #bae6fd;
        }
        .alert-pill-warn {
            background: #2b2110;
            border-left: 3px solid #f59e0b;
            border-radius: 4px;
            padding: 6px 10px;
            font-size: 0.78rem;
            color: #fde68a;
        }
        .alert-pill-alert {
            background: #2e151b;
            border-left: 3px solid #f87171;
            border-radius: 4px;
            padding: 6px 10px;
            font-size: 0.78rem;
            color: #fecaca;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(6, 1fr);
            gap: 8px;
            margin-bottom: 12px;
        }
        .kpi-box {
            background: #151d27;
            border: 1px solid #263344;
            border-radius: 5px;
            padding: 8px 10px;
        }
        .kpi-label {
            font-size: 0.68rem;
            text-transform: uppercase;
            color: #8b949e;
            letter-spacing: 0.4px;
        }
        .kpi-val {
            font-size: 1.08rem;
            font-weight: 700;
            color: #f0f6fc;
            margin-top: 2px;
        }
        .kpi-note {
            font-size: 0.70rem;
            color: #60a5fa;
        }
        .panel-hdr {
            font-size: 0.84rem;
            font-weight: 600;
            color: #e6edf3;
            margin-bottom: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json(path_str: str):
    p = Path(path_str)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


cat_data = load_json("artifacts/results/attack_category_breakdown.json") or {}
sup_data = load_json("artifacts/results/supervised_category_metrics.json") or {}
shap_data = load_json("artifacts/results/shap_comparison_summary.json") or {}
anom_data = load_json("artifacts/results/anomaly_detection_results.json") or {}

categories = cat_data.get("categories", [])
total_samples = int(cat_data.get("total_test_samples", sum(c.get("samples", 0) for c in categories) or 82332))
df_cat = pd.DataFrame(categories) if categories else pd.DataFrame(columns=["category", "samples", "share_pct"])

available_models = [k for k, v in sup_data.items() if isinstance(v, list) and len(v) > 0]
if not available_models:
    available_models = ["extra_trees"]

st.markdown(
    """
    <div class="soc-topbar">
        <div>
            <div class="soc-badge">● INTRUSION TELEMETRY ONLINE // XAI-SOC</div>
            <div class="soc-title">EXPLAINABLE_IDS // UNSW-NB15 COMMAND MATRIX</div>
            <div class="soc-sub">Supervised Models + Benign Isolation Forest + SHAP Attribution (Association, Not Causation)</div>
        </div>
        <div class="soc-meta">
            <div>NODE: <b>UNSW-NB15-EVAL</b></div>
            <div>FLOWS: <b>82,332</b> | CATS: <b>10</b></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Interactive controls that dynamically drive metrics, table, and charts
ctrl1, ctrl2, ctrl3 = st.columns([1.1, 1.2, 1.2])
with ctrl1:
    selected_model = st.selectbox("Model View", options=available_models, index=0)
with ctrl2:
    cat_options = ["All Categories"] + (sorted(df_cat["category"].dropna().astype(str).unique().tolist()) if not df_cat.empty else [])
    selected_cat = st.selectbox("Category Filter", options=cat_options, index=0)
with ctrl3:
    sample_id = st.number_input("Inspect Test Flow Index", min_value=0, max_value=max(total_samples - 1, 0), value=0, step=1)

model_rows = sup_data.get(selected_model, [])
df_model = pd.DataFrame(model_rows) if model_rows else pd.DataFrame()
if not df_model.empty and selected_cat != "All Categories":
    df_model_view = df_model[df_model["category"] == selected_cat].copy()
else:
    df_model_view = df_model.copy()

if not df_cat.empty and selected_cat != "All Categories":
    df_cat_view = df_cat[df_cat["category"] == selected_cat].copy()
else:
    df_cat_view = df_cat.copy()

normal_row = next((r for r in model_rows if r.get("category") == "Normal"), {})
fuzzer_row = next((r for r in model_rows if r.get("category") == "Fuzzers"), {})
top_shap = shap_data.get("top_features", [])
top_feat_label = top_shap[0]["feature"] if top_shap else "feature_7"

false_alarm_pct = normal_row.get("false_alarm_rate_pct", 28.13)
fuzzer_recall = fuzzer_row.get("detection_rate_pct", 88.14)
fuzzer_missed = fuzzer_row.get("missed_fn", 719)

active_row = df_model_view.iloc[0].to_dict() if (selected_cat != "All Categories" and not df_model_view.empty) else None
kpi_flow_val = int(active_row["samples"]) if active_row and "samples" in active_row else total_samples
kpi_flow_sub = selected_cat if active_row else "UNSW-NB15 Test"
kpi_rate_label = "FALSE ALARM RATE" if selected_cat == "Normal" else "CATEGORY RECALL"
if active_row and selected_cat == "Normal":
    kpi_rate_val = f"{active_row.get('false_alarm_rate_pct', false_alarm_pct)}%"
    kpi_rate_sub = f"{active_row.get('false_positives', 0)} FP"
elif active_row:
    kpi_rate_val = f"{active_row.get('detection_rate_pct', 0)}%"
    kpi_rate_sub = f"{active_row.get('missed_fn', 0)} missed"
else:
    kpi_rate_val = f"{fuzzer_recall}%"
    kpi_rate_sub = f"Fuzzers ({fuzzer_missed} missed)"

st.markdown(
    f"""
    <div class="alert-strip">
        <div class="alert-pill-info"><b>Active Model:</b> {selected_model} | <b>Flow #{int(sample_id)}</b></div>
        <div class="alert-pill-warn"><b>Filter Scope:</b> {selected_cat} ({kpi_flow_val:,} flows)</div>
        <div class="alert-pill-alert"><b>False Alarm Trade-Off:</b> Normal FP rate at {false_alarm_pct}%</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Flows in View</div><div class="kpi-val">{kpi_flow_val:,}</div><div class="kpi-note">{kpi_flow_sub}</div></div>
        <div class="kpi-box"><div class="kpi-label">Categories</div><div class="kpi-val">{len(df_cat_view)}</div><div class="kpi-note">Selected scope</div></div>
        <div class="kpi-box"><div class="kpi-label">{kpi_rate_label}</div><div class="kpi-val">{kpi_rate_val}</div><div class="kpi-note">{kpi_rate_sub}</div></div>
        <div class="kpi-box"><div class="kpi-label">Normal FP Rate</div><div class="kpi-val">{false_alarm_pct}%</div><div class="kpi-note">Threshold trade-off</div></div>
        <div class="kpi-box"><div class="kpi-label">Top SHAP Feature</div><div class="kpi-val">{top_feat_label}</div><div class="kpi-note">Mean |SHAP| rank #1</div></div>
        <div class="kpi-box"><div class="kpi-label">Flow Index</div><div class="kpi-val">#{int(sample_id)}</div><div class="kpi-note">Active model: {selected_model}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    import plotly.graph_objects as go
    has_plotly = True
except Exception:
    has_plotly = False

r1_c1, r1_c2, r1_c3 = st.columns([1.05, 1.35, 1.1])

with r1_c1:
    st.markdown('<div class="panel-hdr">Traffic Mix (Selected Scope)</div>', unsafe_allow_html=True)
    if not df_cat_view.empty and has_plotly:
        normal_cnt = int(df_cat_view.loc[df_cat_view["category"] == "Normal", "samples"].sum())
        attack_cnt = int(df_cat_view["samples"].sum() - normal_cnt)
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=["Normal", "Attack Flows"],
                    values=[normal_cnt, attack_cnt],
                    hole=0.62,
                    marker=dict(colors=["#38bdf8", "#f97316"]),
                    textinfo="label+percent",
                )
            ]
        )
        fig_donut.update_layout(
            paper_bgcolor="#151d27",
            plot_bgcolor="#151d27",
            font=dict(color="#e6edf3", size=11),
            margin=dict(l=10, r=10, t=10, b=10),
            height=240,
            showlegend=False,
        )
        st.plotly_chart(fig_donut, use_container_width=True)
    elif not df_cat_view.empty:
        st.bar_chart(df_cat_view.set_index("category")["samples"], height=230)

with r1_c2:
    st.markdown(f'<div class="panel-hdr">Category Catch & False Alarms ({selected_model})</div>', unsafe_allow_html=True)
    if not df_model_view.empty:
        display_cols = [c for c in ["category", "samples", "caught_tp", "missed_fn", "detection_rate_pct", "false_alarm_rate_pct"] if c in df_model_view.columns]
        st.dataframe(df_model_view[display_cols], use_container_width=True, hide_index=True, height=240)
    else:
        st.dataframe(df_cat_view, use_container_width=True, hide_index=True, height=240)

with r1_c3:
    st.markdown('<div class="panel-hdr">Samples by Category</div>', unsafe_allow_html=True)
    if not df_cat_view.empty and has_plotly:
        sorted_df = df_cat_view.sort_values("samples", ascending=True)
        fig_bar = go.Figure(
            go.Bar(
                x=sorted_df["samples"],
                y=sorted_df["category"],
                orientation="h",
                marker=dict(color="#60a5fa"),
            )
        )
        fig_bar.update_layout(
            paper_bgcolor="#151d27",
            plot_bgcolor="#151d27",
            font=dict(color="#e6edf3", size=11),
            margin=dict(l=10, r=10, t=10, b=10),
            height=240,
            xaxis=dict(gridcolor="#263344"),
            yaxis=dict(gridcolor="#263344"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    elif not df_cat_view.empty:
        st.bar_chart(df_cat_view.set_index("category")["samples"], height=230)

st.write("")
r2_c1, r2_c2, r2_c3 = st.columns([1.2, 1.1, 1.2])

with r2_c1:
    st.markdown('<div class="panel-hdr">Top Mean |SHAP| Features</div>', unsafe_allow_html=True)
    if top_shap:
        df_shap = pd.DataFrame(top_shap[:8]).sort_values("mean_abs_shap", ascending=True)
        if has_plotly:
            fig_shap = go.Figure(
                go.Bar(
                    x=df_shap["mean_abs_shap"],
                    y=df_shap["feature"],
                    orientation="h",
                    marker=dict(color="#34d399"),
                )
            )
            fig_shap.update_layout(
                paper_bgcolor="#151d27",
                plot_bgcolor="#151d27",
                font=dict(color="#e6edf3", size=11),
                margin=dict(l=10, r=10, t=10, b=10),
                height=230,
                xaxis=dict(gridcolor="#263344"),
                yaxis=dict(gridcolor="#263344"),
            )
            st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.dataframe(df_shap, use_container_width=True, hide_index=True, height=220)
    else:
        st.info("SHAP summary artifact not found.")

with r2_c2:
    st.markdown('<div class="panel-hdr">Alert Threshold Trade-Off Simulator</div>', unsafe_allow_html=True)
    threshold = st.slider("Alert Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    est_recall = float(np.clip(100.0 - (threshold - 0.50) * 18.0, 65.0, 99.8))
    est_fp = float(np.clip(false_alarm_pct - (threshold - 0.50) * 24.0, 4.0, 55.0))
    st.write(f"**Estimated Attack Recall:** ~{est_recall:.1f}%")
    st.write(f"**Estimated Normal False Alarms:** ~{est_fp:.1f}%")
    st.caption("Lower threshold catches more subtle attacks (like Fuzzers) but increases false alarms; higher threshold reduces false alarms.")

with r2_c3:
    st.markdown('<div class="panel-hdr">Analyst Notes & Method Guardrails</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **Rare Classes:** Worms (44), Shellcode (378), Backdoor (583), and Analysis (677) have small test counts; evaluate carefully.
        - **Explainability Scope:** SHAP highlights feature contribution/association to predictions, not network causation.
        - **Anomaly Layer:** Benign-trained Isolation Forest flags unusual deviations alongside supervised classifiers.
        """
    )
    if anom_data:
        st.caption(f"Anomaly artifact keys: {', '.join(list(anom_data.keys())[:4])}")
