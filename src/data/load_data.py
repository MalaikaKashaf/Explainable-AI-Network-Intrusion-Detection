from pathlib import Path
import pandas as pd


def load_unsw_datasets(
    train_path: str = "data/raw/UNSW_NB15_training-set.csv",
    test_path: str = "data/raw/UNSW_NB15_testing-set.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(Path(train_path))
    test_df = pd.read_csv(Path(test_path))
    return train_df, test_df


def summarize_dataset(df: pd.DataFrame, name: str) -> None:
    print(f"=== {name} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values total: {int(df.isna().sum().sum())}")
    if "label" in df.columns:
        print("Label counts:\n", df["label"].value_counts(dropna=False))
    if "attack_cat" in df.columns:
        print("Attack categories:\n", df["attack_cat"].value_counts(dropna=False))
    print()