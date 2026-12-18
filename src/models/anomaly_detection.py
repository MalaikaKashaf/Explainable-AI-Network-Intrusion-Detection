from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib


def evaluate_anomaly_detector(
    data_dir: str = "data/processed",
    raw_test_csv: str = "data/raw/UNSW_NB15_testing-set.csv",
    holdout_categories: tuple[str, ...] = ("Worms", "Shellcode"),
    contamination: float = 0.05,
    random_state: int = 42,
    save_dir: str = "artifacts",
) -> dict:
    proc = Path(data_dir)
    X_train = np.load(proc / "X_train.npy")
    y_train = np.load(proc / "y_train.npy")
    X_test = np.load(proc / "X_test.npy")
    y_test = np.load(proc / "y_test.npy")

    benign_mask_train = (y_train == 0)
    if benign_mask_train.sum() == 0:
        raise ValueError("No benign training samples (y_train == 0) found.")

    X_benign_train = X_train[benign_mask_train]

    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_benign_train)
    train_time_sec = round(time.perf_counter() - t0, 4)

    t1 = time.perf_counter()
    raw_pred = iso.predict(X_test)  # 1 = inlier/normal, -1 = outlier/anomaly
    scores = -iso.decision_function(X_test)  # higher = more anomalous
    infer_time_sec = round(time.perf_counter() - t1, 4)

    pred_anomaly = (raw_pred == -1).astype(int)

    benign_mask_test = (y_test == 0)
    attack_mask_test = (y_test == 1)

    fpr_benign = float(pred_anomaly[benign_mask_test].mean()) if benign_mask_test.any() else None
    overall_attack_recall = float(pred_anomaly[attack_mask_test].mean()) if attack_mask_test.any() else None

    unseen_summary = {}
    raw_path = Path(raw_test_csv)
    if raw_path.exists():
        df_raw_test = pd.read_csv(raw_path)
        if "attack_cat" in df_raw_test.columns and len(df_raw_test) == len(y_test):
            cats = df_raw_test["attack_cat"].fillna("Normal").astype(str)
            for cat in holdout_categories:
                m = (cats == cat).to_numpy()
                if m.any():
                    unseen_summary[cat] = {
                        "count": int(m.sum()),
                        "anomaly_detection_recall": float(pred_anomaly[m].mean()),
                        "mean_anomaly_score": float(scores[m].mean()),
                    }

    summary = {
        "model": "IsolationForest (Benign-Only)",
        "train_benign_samples": int(len(X_benign_train)),
        "test_samples": int(len(X_test)),
        "contamination": contamination,
        "random_state": random_state,
        "train_time_sec": train_time_sec,
        "infer_time_sec": infer_time_sec,
        "benign_false_positive_rate": fpr_benign,
        "known_or_all_attack_anomaly_recall": overall_attack_recall,
        "precision_vs_binary_label": float(precision_score(y_test, pred_anomaly, zero_division=0)),
        "recall_vs_binary_label": float(recall_score(y_test, pred_anomaly, zero_division=0)),
        "f1_vs_binary_label": float(f1_score(y_test, pred_anomaly, zero_division=0)),
        "withheld_categories_evaluated": unseen_summary,
    }

    out_dir = Path(save_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    joblib.dump(iso, out_dir / "models" / "isolation_forest.joblib")
    (out_dir / "results" / "anomaly_detection_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = evaluate_anomaly_detector()
    print(json.dumps(res, indent=2))
