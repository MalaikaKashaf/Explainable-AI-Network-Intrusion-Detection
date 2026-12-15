from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap


def _extract_positive_class_shap(shap_values, n_features: int) -> np.ndarray:
    # Handle list (per-class), 3D array (samples, features, classes), or 2D array
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        arr = np.asarray(shap_values)

    if arr.ndim == 3:
        class_idx = 1 if arr.shape[2] > 1 else 0
        arr = arr[:, :, class_idx]

    if arr.shape[1] != n_features and arr.shape[0] == n_features:
        arr = arr.T

    return arr


def compute_linear_shap_importance(
    processed_dir: str = "data/processed",
    models_dir: str = "artifacts/models",
    results_dir: str = "artifacts/results",
    sample_size: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    p_dir = Path(processed_dir)
    m_dir = Path(models_dir)
    r_dir = Path(results_dir)
    r_dir.mkdir(parents=True, exist_ok=True)

    X_test = np.load(p_dir / "X_test.npy")
    feature_names = joblib.load(p_dir / "feature_names.joblib")
    model = joblib.load(m_dir / "logistic_regression.joblib")

    rng = np.random.default_rng(seed)
    n_rows = min(sample_size, X_test.shape[0])
    idx = rng.choice(X_test.shape[0], size=n_rows, replace=False)
    X_sample = X_test[idx]

    explainer = shap.LinearExplainer(model, X_sample)
    raw_shap = explainer.shap_values(X_sample)
    shap_2d = _extract_positive_class_shap(raw_shap, X_sample.shape[1])

    mean_abs_shap = np.mean(np.abs(shap_2d), axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": mean_abs_shap,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    joblib.dump(
        {
            "importance_df": importance_df,
            "shap_values": shap_2d,
            "sample_indices": idx,
        },
        r_dir / "shap_logistic_regression.joblib",
    )
    return importance_df