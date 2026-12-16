# An Explainable Machine Learning Framework for Network Intrusion Detection and Unseen Attack Analysis

## Overview
This project is a research-oriented prototype for network intrusion detection and unseen attack analysis built on the **UNSW-NB15** dataset using Python 3.11. It combines supervised classifiers, unsupervised anomaly detection on normal traffic, explainable AI (SHAP), and an interactive Streamlit dashboard.

## Planned Scope (14-Day Prototype)
- **Dataset:** UNSW-NB15 official training and testing CSV partitions (`id`, `label`, and `attack_cat` excluded from model inputs; `attack_cat` kept for evaluation).
- **Models:** Logistic Regression, Random Forest, a feed-forward PyTorch neural network, and Isolation Forest (trained on benign traffic to study withheld attack categories).
- **Explainability & Evaluation:** Precision, recall, F1-score, ROC-AUC, confusion matrix, false-positive rate, inference time, and SHAP explanations.
- **Interface & Documentation:** Streamlit dashboard, research report, and GitHub repository.

## Out of Scope for This Prototype
Live Snort integration, packet capture, CNN + LSTM hybrid architectures, multiple large datasets, or production deployment.
## Prototype Results & Explainability (UNSW-NB15)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8100 | 0.7536 | 0.9729 | 0.8494 | 0.9558 | — |
| Extra Trees | 0.8618 | 0.8075 | 0.9836 | 0.8869 | 0.9731 | 0.2874 |

### Top SHAP Features (Logistic Regression)
- num__dttl (mean |SHAP|: 11.8824)
- num__swin (mean |SHAP|: 6.5475)
- num__dload (mean |SHAP|: 4.7371)
- num__dwin (mean |SHAP|: 4.5755)
- cat__proto_tcp (mean |SHAP|: 2.6330)

### Top Features (Extra Trees)
- num__sttl (importance: 0.1550)
- num__dttl (importance: 0.1033)
- num__ct_state_ttl (importance: 0.0778)
- cat__state_INT (importance: 0.0531)
- cat__state_CON (importance: 0.0467)
- **Per-Category & FPR Breakdown:** Extra Trees FPR = 0.2874 (10,633 / 37,000 Normal false positives) and per-category recall (Fuzzers lowest at 0.8868 vs 0.992-1.000 across other attack classes) in Section 8 of app/streamlit_app.py.
- **Fuzzers Error & Threshold Analysis:** Missed Fuzzers show lower num__rate and num__ct_state_ttl with higher num__dttl and median prob 0.4250; threshold 0.42 lifts Fuzzers recall from 0.8868 to 0.9472 (FPR 0.2874 to 0.3410).
- **TabularMLP Fuzzers Sensitivity:** TabularMLP achieves Fuzzers recall 0.8182 at threshold 0.50 (1,102/6,062 FN) and 0.5660 at threshold 0.70 (2,631/6,062 FN), trailing Extra Trees (0.8868 at 0.50).
