from pathlib import Path
import json
import numpy as np
import pytest


def test_core_modules_importable():
    import src.data.load_data
    import src.data.preprocess
    import src.models.baseline
    import src.models.neural_network
    import src.models.anomaly_detection
    import src.evaluation.metrics
    import src.evaluation.explainability


def test_processed_arrays_shapes_and_labels():
    proc = Path("data/processed")
    assert (proc / "X_train.npy").exists()
    assert (proc / "X_test.npy").exists()
    assert (proc / "y_train.npy").exists()
    assert (proc / "y_test.npy").exists()

    X_train = np.load(proc / "X_train.npy", mmap_mode="r")
    X_test = np.load(proc / "X_test.npy", mmap_mode="r")
    y_train = np.load(proc / "y_train.npy", mmap_mode="r")
    y_test = np.load(proc / "y_test.npy", mmap_mode="r")

    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert X_train.shape[1] == X_test.shape[1]
    assert set(np.unique(y_train)).issubset({0, 1})
    assert set(np.unique(y_test)).issubset({0, 1})


def test_saved_result_artifacts_valid_json():
    res_dir = Path("artifacts/results")
    json_files = list(res_dir.glob("*.json"))
    assert len(json_files) >= 1, "No JSON result artifacts found in artifacts/results/"
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert len(data) > 0


def test_streamlit_app_compiles():
    import py_compile
    app_path = Path("app/streamlit_app.py")
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)

def test_attack_category_breakdown_artifact():
    cat_path = Path("artifacts/results/attack_category_breakdown.json")
    assert cat_path.exists(), "Missing artifacts/results/attack_category_breakdown.json"
    payload = json.loads(cat_path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    assert payload.get("total_test_samples", 0) > 0
    cats = payload.get("categories", [])
    assert isinstance(cats, list) and len(cats) == 10
    required_keys = {"category", "samples", "share_pct"}
    for item in cats:
        assert required_keys.issubset(item.keys())
        assert item["samples"] >= 0

def test_supervised_and_shap_summary_artifacts():
    sup_path = Path("artifacts/results/supervised_category_metrics.json")
    shap_path = Path("artifacts/results/shap_comparison_summary.json")
    assert sup_path.exists(), "Missing supervised_category_metrics.json"
    assert shap_path.exists(), "Missing shap_comparison_summary.json"
    sup_data = json.loads(sup_path.read_text(encoding="utf-8"))
    shap_data = json.loads(shap_path.read_text(encoding="utf-8"))
    assert isinstance(sup_data, dict) and len(sup_data) > 0
    assert isinstance(shap_data, dict) and shap_data.get("available") is True
