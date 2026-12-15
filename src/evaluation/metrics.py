from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def compute_fpr_from_cm(cm: np.ndarray) -> float:
    # Binary confusion matrix layout: [[TN, FP], [FN, TP]]
    tn, fp, _, _ = cm.ravel()
    denom = fp + tn
    return float(fp / denom) if denom > 0 else 0.0


def evaluate_saved_baselines(
    processed_dir: str = "data/processed",
    models_dir: str = "artifacts/models",
    results_dir: str = "artifacts/results",
) -> dict:
    p_dir = Path(processed_dir)
    m_dir = Path(models_dir)
    r_dir = Path(results_dir)
    r_dir.mkdir(parents=True, exist_ok=True)

    X_test = np.load(p_dir / "X_test.npy")
    y_test = np.load(p_dir / "y_test.npy")
    cat_test = np.load(p_dir / "cat_test.npy", allow_pickle=True)

    models = {
        "logistic_regression": joblib.load(m_dir / "logistic_regression.joblib"),
        "extra_trees": joblib.load(m_dir / "extra_trees.joblib"),
    }

    detailed_report = {}

    for name, model in models.items():
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        fpr = compute_fpr_from_cm(cm)

        cat_rows = []
        for cat in sorted(np.unique(cat_test)):
            mask = cat_test == cat
            cat_y = y_test[mask]
            cat_pred = preds[mask]
            if cat == "Normal":
                # For Normal traffic (label 0), specificity is proportion predicted as 0
                rate = float(np.mean(cat_pred == 0))
                metric_label = "specificity_0"
            else:
                # For attack categories (label 1), recall is proportion predicted as 1
                rate = float(np.mean(cat_pred == 1))
                metric_label = "detection_recall_1"
            cat_rows.append(
                {
                    "attack_cat": cat,
                    "count": int(mask.sum()),
                    "true_label_mean": float(np.mean(cat_y)),
                    "metric_type": metric_label,
                    "rate": rate,
                }
            )

        cat_df = pd.DataFrame(cat_rows).sort_values("count", ascending=False)
        detailed_report[name] = {
            "confusion_matrix": cm.tolist(),
            "false_positive_rate": fpr,
            "per_category": cat_df,
        }

    joblib.dump(detailed_report, r_dir / "detailed_baseline_eval.joblib")
    return detailed_report