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