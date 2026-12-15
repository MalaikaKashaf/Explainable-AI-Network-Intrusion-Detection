from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


EXCLUDE_COLS = ["id", "label", "attack_cat"]


def prepare_features_and_targets(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict:
    feature_cols = [c for c in train_df.columns if c not in EXCLUDE_COLS]

    X_train_raw = train_df[feature_cols].copy()
    X_test_raw = test_df[feature_cols].copy()

    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    cat_train = train_df["attack_cat"].astype(str).str.strip().to_numpy()
    cat_test = test_df["attack_cat"].astype(str).str.strip().to_numpy()

    categorical_cols = X_train_raw.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    for df_part in (X_train_raw, X_test_raw):
        for col in numeric_cols:
            df_part[col] = pd.to_numeric(df_part[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "cat_train": cat_train,
        "cat_test": cat_test,
        "preprocessor": preprocessor,
        "feature_names": preprocessor.get_feature_names_out().tolist(),
    }


def save_processed_bundle(bundle: dict, output_dir: str = "data/processed") -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(out_path / "X_train.npy", bundle["X_train"])
    np.save(out_path / "X_test.npy", bundle["X_test"])
    np.save(out_path / "y_train.npy", bundle["y_train"])
    np.save(out_path / "y_test.npy", bundle["y_test"])
    np.save(out_path / "cat_train.npy", bundle["cat_train"])
    np.save(out_path / "cat_test.npy", bundle["cat_test"])
    joblib.dump(bundle["preprocessor"], out_path / "preprocessor.joblib")
    joblib.dump(bundle["feature_names"], out_path / "feature_names.joblib")