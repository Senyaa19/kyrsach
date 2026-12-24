from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

DATA_DIR = Path("data")
RANDOM_STATE = 42

TARGETS = ["claim_type", "priority"]
TEXT_COL = "claim_text"
ALPHA_GRID = (0.05, 0.125, 0.25, 0.5, 1.0, 2.0)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    for df in (train_df, test_df):
        if TEXT_COL in df.columns:
            df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)

    return train_df, test_df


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


def tune_alpha_grid(
    train_text: pd.Series,
    y_train: pd.Series,
    class_weight: str | None = "balanced",
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, float, float]:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    base_pipeline = build_main_model(alpha=0.5, class_weight=class_weight)
    param_grid = {
        "clf__alpha": list(ALPHA_GRID),
    }

    grid_search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    grid_search.fit(train_text, y_train)

    best_alpha = float(grid_search.best_params_["clf__alpha"])
    best_score = round(float(grid_search.best_score_), 4)
    return grid_search.best_estimator_, best_alpha, best_score


def main() -> None:
    train_df, test_df = load_splits()
    print(f"Загружены выборки: train={len(train_df)}, test={len(test_df)}")

    for target in TARGETS:
        print(f"\n================ ЗАДАЧА: {target} ================")
        y_train = train_df[target]
        y_test = test_df[target]

        # 1. Подбор alpha через GridSearchCV + StratifiedKFold по macro F1
        final_model, best_alpha, best_cv_macro_f1 = tune_alpha_grid(
            train_df[TEXT_COL],
            y_train,
            class_weight="balanced",
        )

        print(
            f"Подобранный alpha на train (по CV Macro-F1): {best_alpha} (CV Macro-F1={best_cv_macro_f1})"
        )

        # 2. Финальная оценка на test (модель уже переобучена на train с refit=True)
        test_pred = final_model.predict(test_df[TEXT_COL])
        test_macro_f1 = float(
            f1_score(y_test, test_pred, average="macro", zero_division=0)
        )
        print(f"Test Macro-F1: {test_macro_f1:.4f}")


if __name__ == "__main__":
    main()
