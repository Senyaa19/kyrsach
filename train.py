from itertools import product
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
RANDOM_STATE = 42

TARGETS = ["claim_type", "priority"]
TEXT_COL = "claim_text"
SUMMARY_COL = "incident_summary"
CAT_COLS = ["policy_type", "incident_category"]
AMOUNT_COL = "amount"
FEATURE_COLS = [TEXT_COL, SUMMARY_COL, *CAT_COLS, AMOUNT_COL]

NGRAM_GRID = ((1, 1), (1, 2), (1, 3))

SVC_C_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
LOGREG_ALPHA_GRID = tuple(1.0 / c for c in SVC_C_GRID)

LOGREG_MAX_ITER_GRID = (500, 1000, 2000)
SVC_MAX_ITER_GRID = (5000, 10000, 20000)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    for df in (train_df, val_df, test_df):
        for col in (TEXT_COL, SUMMARY_COL, *CAT_COLS):
            df[col] = df[col].fillna("").astype(str)
        df[AMOUNT_COL] = pd.to_numeric(df[AMOUNT_COL], errors="coerce")

    return train_df, val_df, test_df


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "precision_macro": round(
            precision_score(y_true, y_pred, average="macro", zero_division=0), 4
        ),
        "recall_macro": round(
            recall_score(y_true, y_pred, average="macro", zero_division=0), 4
        ),
    }


def build_preprocessor(ngram_range: tuple[int, int]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "claim_text_tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    min_df=2,
                    max_features=25000,
                    sublinear_tf=True,
                ),
                TEXT_COL,
            ),
            (
                "summary_tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    min_df=2,
                    max_features=5000,
                    sublinear_tf=True,
                ),
                SUMMARY_COL,
            ),
            (
                "cat_ohe",
                OneHotEncoder(handle_unknown="ignore"),
                CAT_COLS,
            ),
            (
                "num_amount",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler(with_mean=False)),
                    ]
                ),
                [AMOUNT_COL],
            ),
        ]
    )


def build_model(
    model_name: str,
    ngram_range: tuple[int, int] = (1, 2),
    reg_param: float = 1.0,
    max_iter: int = 1000,
    class_weight: str | None = "balanced",
    strategy: str = "most_frequent",
):
    if model_name == "baseline":
        return DummyClassifier(strategy=strategy)

    if reg_param <= 0:
        raise ValueError("reg_param должен быть больше 0")

    if model_name == "logreg":
        clf = LogisticRegression(
            alpha=reg_param,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )
    elif model_name == "linear_svc":
        clf = LinearSVC(
            C=reg_param,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    return Pipeline(
        steps=[
            ("prep", build_preprocessor(ngram_range=ngram_range)),
            ("clf", clf),
        ]
    )


def print_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, title: str) -> None:
    labels = sorted(y_true.unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"fact: {lbl}" for lbl in labels],
        columns=[f"pred: {lbl}" for lbl in labels],
    )
    print(f"\n--- Матрица ошибок: {title} ---")
    print(cm_df.to_string())


def tune_model_on_val(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target: str,
    model_name: str,
    reg_grid: tuple[float, ...],
    max_iter_grid: tuple[int, ...],
    reg_col_name: str,
) -> tuple[dict, Pipeline]:
    y_train = train_df[target]
    y_val = val_df[target]

    best_score = -1.0
    best_cfg: dict = {}
    best_model: Pipeline | None = None

    for ngram_range, reg_param, max_iter in product(NGRAM_GRID, reg_grid, max_iter_grid):
        model = build_model(
            model_name=model_name,
            ngram_range=ngram_range,
            reg_param=reg_param,
            max_iter=max_iter,
            class_weight="balanced",
        )
        model.fit(train_df[FEATURE_COLS], y_train)
        val_pred = model.predict(val_df[FEATURE_COLS])
        metrics = evaluate_predictions(y_val, val_pred)

        clf = model.named_steps["clf"]
        n_iter_max = int(np.max(clf.n_iter_)) if hasattr(clf, "n_iter_") else -1

        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_cfg = {
                "model": model_name,
                "ngram_range": ngram_range,
                reg_col_name: reg_param,
                "max_iter": max_iter,
                "n_iter_max": n_iter_max,
                **metrics,
            }
            best_model = model

    assert best_model is not None
    return best_cfg, best_model


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    train_df, val_df, test_df = load_splits()
    print(f"Выборки: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    comparison_rows: list[dict] = []
    saved_models: list[Path] = []

    specs = [
        ("logreg", "alpha", LOGREG_ALPHA_GRID, LOGREG_MAX_ITER_GRID),
        ("linear_svc", "C", SVC_C_GRID, SVC_MAX_ITER_GRID),
    ]

    for target in TARGETS:
        print(f"\n==================== ЗАДАЧА: {target} ====================")
        y_train = train_df[target]
        y_val = val_df[target]
        y_test = test_df[target]

        baseline = build_model("baseline", strategy="most_frequent")
        baseline.fit(train_df[FEATURE_COLS], y_train)
        base_val_m = evaluate_predictions(y_val, baseline.predict(val_df[FEATURE_COLS]))
        base_test_m = evaluate_predictions(y_test, baseline.predict(test_df[FEATURE_COLS]))

        baseline_path = MODELS_DIR / f"{target}_baseline.joblib"
        joblib.dump(baseline, baseline_path)
        saved_models.append(baseline_path)

        target_rows = [
            {
                "target": target,
                "model": "baseline (most_frequent)",
                "params": "-",
                "val_macro_f1": base_val_m["macro_f1"],
                "val_precision_macro": base_val_m["precision_macro"],
                "val_recall_macro": base_val_m["recall_macro"],
                "test_macro_f1": base_test_m["macro_f1"],
                "test_precision_macro": base_test_m["precision_macro"],
                "test_recall_macro": base_test_m["recall_macro"],
            }
        ]
        val_f1_by_model: dict[str, float] = {}

        for model_name, reg_col_name, reg_grid, max_iter_grid in specs:
            best_cfg, best_model = tune_model_on_val(
                train_df=train_df,
                val_df=val_df,
                target=target,
                model_name=model_name,
                reg_grid=reg_grid,
                max_iter_grid=max_iter_grid,
                reg_col_name=reg_col_name,
            )

            val_pred = best_model.predict(val_df[FEATURE_COLS])
            test_pred = best_model.predict(test_df[FEATURE_COLS])
            val_m = evaluate_predictions(y_val, val_pred)
            test_m = evaluate_predictions(y_test, test_pred)

            model_path = MODELS_DIR / f"{target}_{model_name}.joblib"
            joblib.dump(best_model, model_path)
            saved_models.append(model_path)

            val_f1_by_model[model_name] = val_m["macro_f1"]

            target_rows.append(
                {
                    "target": target,
                    "model": model_name,
                    "params": (
                        f"ngram={best_cfg['ngram_range']}, "
                        f"{reg_col_name}={best_cfg[reg_col_name]}, "
                        f"max_iter={best_cfg['max_iter']}"
                    ),
                    "val_macro_f1": val_m["macro_f1"],
                    "val_precision_macro": val_m["precision_macro"],
                    "val_recall_macro": val_m["recall_macro"],
                    "test_macro_f1": test_m["macro_f1"],
                    "test_precision_macro": test_m["precision_macro"],
                    "test_recall_macro": test_m["recall_macro"],
                }
            )

            if best_cfg["n_iter_max"] >= best_cfg["max_iter"]:
                print(
                    f"[{target} | {model_name}] Внимание: достигнут лимит "
                    f"max_iter={best_cfg['max_iter']}."
                )

            print_confusion_matrix(y_val, val_pred, f"{target} | {model_name} (val)")

        comp_df = pd.DataFrame(target_rows)
        comparison_rows.extend(target_rows)

        print(f"\nСравнение моделей ({target}):")
        print(comp_df.drop(columns=["target"]).to_string(index=False))

        diff_f1 = val_f1_by_model["linear_svc"] - val_f1_by_model["logreg"]
        print(f"Разница macro_f1 на val (LinearSVC - LogReg): {diff_f1:+.4f}")

    summary_path = REPORTS_DIR / "comparison_summary.csv"
    pd.DataFrame(comparison_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"\nСохранено: {summary_path}")
    print("Модели:")
    for path in saved_models:
        print(f"- {path}")


if __name__ == "__main__":
    main()
