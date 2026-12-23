from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score
)
from sklearn.pipeline import Pipeline

DATA_DIR = Path("data")
RANDOM_STATE = 42

TARGETS = ["claim_type", "priority"]
TEXT_COL = "claim_text"


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    for df in (train_df, val_df, test_df):
        if TEXT_COL in df.columns:
            df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)

    return train_df, val_df, test_df


def build_main_model(
    alpha: float = 0.5,
    class_weight: str | None = "balanced",
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    alpha=alpha,
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def tune_alpha_on_val(
    train_text: pd.Series,
    y_train: pd.Series,
    val_text: pd.Series,
    y_val: pd.Series,
) -> tuple[float, float]:
    # Соответствует прежней сетке C in (0.5, 1.0, 2.0, 4.0, 8.0)
    best_alpha = 0.5
    best_score = -1.0
    for alpha_val in (0.125, 0.25, 0.5, 1.0, 2.0):
        model = build_main_model(alpha=alpha_val, class_weight="balanced")
        model.fit(train_text, y_train)
        pred = model.predict(val_text)
        score = float(f1_score(y_val, pred, average="macro", zero_division=0))
        if score > best_score:
            best_score = score
            best_alpha = alpha_val
    return best_alpha, round(best_score, 4)


def main() -> None:
    train_df, val_df, test_df = load_splits()
    print(
        f"Загружены выборки: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    for target in TARGETS:
        print(f"\n================ ЗАДАЧА: {target} ================")
        y_train = train_df[target]
        y_val = val_df[target]

        # 1. Подбор alpha на val, затем финальная оценка на test
        best_alpha, best_val_macro_f1 = tune_alpha_on_val(
            train_df[TEXT_COL], y_train, val_df[TEXT_COL], y_val
        )

        print(
            f"Подобранный alpha (по val Macro-F1): {best_alpha} (val Macro-F1={best_val_macro_f1})"
        )


if __name__ == "__main__":
    main()
