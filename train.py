from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
RANDOM_STATE = 42

TARGETS = ["claim_type", "priority"]
TEXT_COL = "claim_text"
SUMMARY_COL = "incident_summary"
CAT_COLS = ["policy_type", "incident_category"]
AMOUNT_COLS = "amount"
FEATURE_COLS = [TEXT_COL, SUMMARY_COL, *CAT_COLS, AMOUNT_COLS]
ALPHA_GRID = (0.05, 0.125, 0.25, 0.4, 0.5, 0.7, 1.0, 2.0)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    for df in (train_df, test_df):
        for col in (TEXT_COL, SUMMARY_COL, *CAT_COLS):
            df[col] = df[col].fillna("").astype(str)
        df[AMOUNT_COLS] = pd.to_numeric(df[AMOUNT_COLS], errors="coerce")

    return train_df, test_df

def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "precision_macro": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
    }

def build_most_frequent_baseline() -> DummyClassifier:
    return DummyClassifier(strategy="most_frequent")

def print_confusion_matrix(
    y_true: pd.Series, y_pred: np.ndarray, title: str
) -> pd.DataFrame:
    labels = sorted(y_true.unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"fact: {lbl}" for lbl in labels],
        columns=[f"pred: {lbl}" for lbl in labels],
    )
    print(f"\n--- Матрица ошибок: {title} ---")
    print(cm_df.to_string())
    return cm_df

def build_main_model(
    alpha: float = 0.5,
    class_weight: str | None = "balanced",
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "claim_text_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=25000,
                    sublinear_tf=True,
                ),
                TEXT_COL,
            ),
            (
                "summary_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=5000,
                    sublinear_tf=True,
                ),
                SUMMARY_COL,
            ),
            (
                "cat_ohe",
                Pipeline(
                    steps=[
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLS,
            ),
            (
                "num_amount",
                Pipeline(
                    steps=[
                        ("scaler", StandardScaler(with_mean=False)),
                    ]
                ),
                [AMOUNT_COLS],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("prep", preprocessor),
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


def tune_alpha_grid(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    class_weight: str = "balanced",
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, float, float]:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    base_pipeline = build_main_model(alpha=0.5, class_weight=class_weight)
    param_grid = {"clf__alpha": list(ALPHA_GRID)}

    grid_search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    grid_search.fit(train_df[FEATURE_COLS], y_train)

    best_alpha = grid_search.best_params_["clf__alpha"]
    best_score = round(grid_search.best_score_, 4)
    return grid_search.best_estimator_, best_alpha, best_score


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)

    train_df, test_df = load_splits()
    print(f"Загружены выборки: train={len(train_df)}, test={len(test_df)}")

    bundle: dict[str, object] = {}

    for target in TARGETS:
        print(f"\n================ ЗАДАЧА: {target} ================")
        y_train = train_df[target]
        y_test = test_df[target]

        baseline = build_most_frequent_baseline()
        baseline.fit(train_df[FEATURE_COLS], y_train)
        base_test_pred = baseline.predict(test_df[FEATURE_COLS])
        base_test_m = evaluate_predictions(y_test, base_test_pred)

        # Подбор alpha через GridSearchCV + StratifiedKFold по macro F1
        final_model, best_alpha, best_cv_macro_f1 = tune_alpha_grid(
            train_df,
            y_train,
            class_weight="balanced",
        )
        print(
            f"Подобранный alpha на train {target}: {best_alpha} (CV Macro-F1={best_cv_macro_f1})"
        )

        test_pred = final_model.predict(test_df[FEATURE_COLS])
        main_test_m = evaluate_predictions(y_test, test_pred)

        print("\nСводная таблица сравнение моделей:")
        summary_df = pd.DataFrame(
            [
                {"model": "MostFrequent (baseline)", **base_test_m},
                {"model": f"AllFeatures TF-IDF + LogReg (main, alpha={best_alpha})", **main_test_m},
            ]
        )
        print(summary_df.to_string(index=False))

        print_confusion_matrix(y_test, test_pred, f"{target} (train, test)")
        
        bundle[f"{target}_main"] = final_model
        
    joblib.dump(
        {"models": bundle, "feature_cols": FEATURE_COLS, "targets": TARGETS},
        MODELS_DIR / "model_bundle.joblib",
    )
    print("\nСохранено:")
    print(f"- модели: {MODELS_DIR / 'model_bundle.joblib'}")
   
if __name__ == "__main__":
    main()
