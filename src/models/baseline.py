from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def train_and_save_baselines(
    processed_dir: str = "data/processed",
    models_dir: str = "artifacts/models",
    results_dir: str = "artifacts/results",
    seed: int = 42,
) -> dict:
    p_dir = Path(processed_dir)
    m_dir = Path(models_dir)
    r_dir = Path(results_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    X_train = np.load(p_dir / "X_train.npy")
    X_test = np.load(p_dir / "X_test.npy")
    y_train = np.load(p_dir / "y_train.npy")
    y_test = np.load(p_dir / "y_test.npy")

    log_reg = LogisticRegression(max_iter=1000, random_state=seed)
    log_reg.fit(X_train, y_train)
    lr_prob = log_reg.predict_proba(X_test)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)
    lr_metrics = evaluate_binary_predictions(y_test, lr_pred, lr_prob)

    extra_trees = ExtraTreesClassifier(
        n_estimators=150,
        random_state=seed,
        n_jobs=-1,
    )
    extra_trees.fit(X_train, y_train)
    et_prob = extra_trees.predict_proba(X_test)[:, 1]
    et_pred = (et_prob >= 0.5).astype(int)
    et_metrics = evaluate_binary_predictions(y_test, et_pred, et_prob)

    joblib.dump(log_reg, m_dir / "logistic_regression.joblib")
    joblib.dump(extra_trees, m_dir / "extra_trees.joblib")

    metrics_summary = {
        "logistic_regression": lr_metrics,
        "extra_trees": et_metrics,
    }
    joblib.dump(metrics_summary, r_dir / "baseline_metrics.joblib")
    return metrics_summary