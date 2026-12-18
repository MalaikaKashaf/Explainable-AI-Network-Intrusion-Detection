# An Explainable Machine Learning Framework for Network Intrusion Detection and Unseen Attack Analysis

## 1. Abstract
This report documents a research prototype for network intrusion detection and explainability on the UNSW-NB15 dataset. It compares supervised models, evaluates unsupervised anomaly detection on held-out attack traffic using Isolation Forest, integrates SHAP feature explanations, and presents findings in an interactive Streamlit SOC dashboard.

## 2. Introduction & Problem Statement
Modern network traffic contains evolving attack behaviors alongside class imbalance and threshold trade-offs between catching attacks (recall) and limiting false alarms. Relying solely on accuracy or opaque black-box predictions limits practical security analysis.

## 3. Research Questions
- **RQ1:** How do traditional machine learning and neural network models compare on network intrusion detection?
- **RQ2:** How effectively does a benign-trained anomaly detector (Isolation Forest) flag unseen/withheld attack categories and benign traffic?
- **RQ3:** How can SHAP explain model predictions and highlight key network flow features without claiming causation?

## 4. Dataset & Preprocessing Protocol
- **Dataset:** UNSW-NB15 official training/testing partitions (data/raw/), preprocessed into data/processed/ without leaking target labels into features.
- **Evaluation Scope:** Offline dataset evaluation with threshold analysis and Fuzzers / attack-category inspection; live packet capture and Snort integration are left for future work.

## 5. Models & Explainability Stack
- **Baseline & Supervised Models:** Logistic Regression, Extra Trees / Random Forest, and PyTorch neural network (TabularMLP).
- **Anomaly Detection:** Isolation Forest trained exclusively on benign training records (y_train == 0) and evaluated against test traffic including withheld categories (Worms, Shellcode).
- **Explainability & Interface:** SHAP explanations and a dark-mode Streamlit SOC dashboard (pp/streamlit_app.py) with threshold and sample inspection.

## 6. Actual Saved Experiment Artifacts (rtifacts/results/*.json)
`json
{
  "anomaly_detection_results.json": {
    "model": "IsolationForest (Benign-Only)",
    "train_benign_samples": 56000,
    "test_samples": 82332,
    "contamination": 0.05,
    "random_state": 42,
    "train_time_sec": 1.8716,
    "infer_time_sec": 3.016,
    "benign_false_positive_rate": 0.06064864864864865,
    "known_or_all_attack_anomaly_recall": 0.27744198358775257,
    "precision_vs_binary_label": 0.8485932123338507,
    "recall_vs_binary_label": 0.27744198358775257,
    "f1_vs_binary_label": 0.41816700746429936,
    "withheld_categories_evaluated": {
      "Worms": {
        "count": 44,
        "anomaly_detection_recall": 0.11363636363636363,
        "mean_anomaly_score": -0.059078593215658
      },
      "Shellcode": {
        "count": 378,
        "anomaly_detection_recall": 0.0,
        "mean_anomaly_score": -0.09455670716920982
      }
    }
  },
  "baseline_and_xai_summary.json": {
    "baseline_metrics": {
      "logistic_regression": {
        "accuracy": 0.809976679784288,
        "precision": 0.7536353228645148,
        "recall": 0.9729330274419836,
        "f1": 0.8493572769727024,
        "roc_auc": 0.9557837605319076
      },
      "extra_trees": {
        "accuracy": 0.861839867852111,
        "precision": 0.8074534161490683,
        "recall": 0.9836318715256331,
        "f1": 0.8868778280542986,
        "roc_auc": 0.9730674533948933
      }
    },
    "extra_trees_fpr": 0.2873783783783784,
    "top_shap_features": [
      {
        "feature": "num__dttl",
        "mean_abs_shap": 11.882432593204209
      },
      {
        "feature": "num__swin",
        "mean_abs_shap": 6.54753973646016
      },
      {
        "feature": "num__dload",
        "mean_abs_shap": 4.737125869534645
      },
      {
        "feature": "num__dwin",
        "mean_abs_shap": 4.575454644824861
      },
      {
        "feature": "cat__proto_tcp",
        "mean_abs_shap": 2.632983780875221
      },
      {
        "feature": "cat__proto_udp",
        "mean_abs_shap": 2.1810262275375942
      },
      {
        "feature": "num__dmean",
        "mean_abs_shap": 1.845812783559793
      },
      {
        "feature": "cat__service_-",
        "mean_abs_shap": 1.713405752278188
      },
      {
        "feature": "num__sttl",
        "mean_abs_shap": 1.4741564199847794
      },
      {
        "feature": "cat__state_INT",
        "mean_abs_shap": 1.4257444722986614
      }
    ],
    "top_et_features": [
      {
        "feature": "num__sttl",
        "et_importance": 0.15502520659061772
      },
      {
        "feature": "num__dttl",
        "et_importance": 0.1032532112560334
      },
      {
        "feature": "num__ct_state_ttl",
        "et_importance": 0.077808258428065
      },
      {
        "feature": "cat__state_INT",
        "et_importance": 0.05306442441896618
      },
      {
        "feature": "cat__state_CON",
        "et_importance": 0.04673330612221243
      },
      {
        "feature": "num__dload",
        "et_importance": 0.03793053480956043
      },
      {
        "feature": "num__ct_srv_dst",
        "et_importance": 0.02817685183698139
      },
      {
        "feature": "num__rate",
        "et_importance": 0.025666767950692615
      },
      {
        "feature": "cat__proto_tcp",
        "et_importance": 0.023398046920846325
      },
      {
        "feature": "num__ct_dst_src_ltm",
        "et_importance": 0.02308327670964681
      }
    ],
    "pytorch_mlp": {
      "threshold_0_5": {
        "threshold": 0.5,
        "accuracy": 0.8567871544478453,
        "precision": 0.8066073093588314,
        "recall": 0.9732418600547075,
        "f1": 0.8821241839866438,
        "roc_auc": 0.9744963315693704,
        "fpr": 0.2858918918918919,
        "tn": 26422,
        "fp": 10578,
        "fn": 1213,
        "tp": 44119
      },
      "threshold_0_7": {
        "threshold": 0.7,
        "accuracy": 0.8942331049895544,
        "precision": 0.8824401654066246,
        "recall": 0.9320788846730786,
        "f1": 0.9065805565687558,
        "roc_auc": 0.9744963315693704,
        "fpr": 0.15213513513513513,
        "tn": 31371,
        "fp": 5629,
        "fn": 3079,
        "tp": 42253
      }
    }
  },
  "pytorch_mlp_eval.json": {
    "threshold_0_5": {
      "threshold": 0.5,
      "accuracy": 0.8567871544478453,
      "precision": 0.8066073093588314,
      "recall": 0.9732418600547075,
      "f1": 0.8821241839866438,
      "roc_auc": 0.9744963315693704,
      "fpr": 0.2858918918918919,
      "tn": 26422,
      "fp": 10578,
      "fn": 1213,
      "tp": 44119
    },
    "threshold_0_7": {
      "threshold": 0.7,
      "accuracy": 0.8942331049895544,
      "precision": 0.8824401654066246,
      "recall": 0.9320788846730786,
      "f1": 0.9065805565687558,
      "roc_auc": 0.9744963315693704,
      "fpr": 0.15213513513513513,
      "tn": 31371,
      "fp": 5629,
      "fn": 3079,
      "tp": 42253
    }
  }
}
`

## 6b. Test Set Attack Category Breakdown Summary

- **Source Artifact:** rtifacts/results/attack_category_breakdown.json (82332 total test records).
- **Dominant Classes:** Normal (37,000), Generic (18,871), Exploits (11,132), Fuzzers (6,062), DoS (4,089), and Reconnaissance (3,496) form the bulk of test records.
- **Rare / Withheld Candidates:** Analysis (677), Backdoor (583), Shellcode (378), and Worms (44) represent low-volume classes useful for evaluating rare/unseen attack sensitivity.
## 6c. Attack-Wise Detection vs. Missed Attacks & SHAP Summary

- **High Recall Across Most Attack Categories:** Supervised evaluation across UNSW-NB15 test categories shows strong recall on Generic (99.99%), Reconnaissance (99.94%), DoS (99.93%), Exploits (99.56%), Shellcode (98.94%), and Backdoor / Worms (100.0%).
- **Detection vs. False Alarm Trade-Off:** Fuzzers has 719 missed records (88.14% recall), while Normal traffic has 10,409 false alarms (28.13%), illustrating how alert thresholds balance missed attacks against false positives.
- **Top SHAP Attribution Features:** Mean absolute SHAP values highlight eature_7 (11.88243), eature_16 (6.54754), eature_9 (4.73713), and eature_19 (4.57545) as top model-influencing features (reflecting feature association/attribution rather than direct network causation).
## 7. Limitations & Future Work
- Evaluated on pre-recorded UNSW-NB15 features rather than live network packets.
- Large artifacts (extra_trees.joblib, X_train.npy, X_test.npy) exceed standard 100 MB Git limits locally and require careful handling for cloud deployment.
- Feature importance via SHAP shows association/attribution rather than causal proof; future extensions include live Snort integration and sequence models (LSTM / 1D-CNN).

## 8. Conclusion
The prototype establishes an end-to-end, reproducible workflow combining supervised classification, benign-only anomaly detection, SHAP explanations, automated pytest checks, and a SOC dashboard.
