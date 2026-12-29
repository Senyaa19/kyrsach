from pathlib import Path
import re
import pandas as pd
from sklearn.model_selection import train_test_split

OUTPUT_DIR = Path("data")
INPUT_FILE = OUTPUT_DIR / "insurance_claims_rb_5000.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SHARE_OF_TEMP = 0.15 / (1.0 - TEST_SIZE)  # ~17.65% от train_val -> 15% от всего датасета

COLUMNS_TO_DROP = [
    "claim_id",
    "full_name",
    "phone",
    "email",
    "address",
    "policy_number",
    "channel",
    "created",
]


def normalize_text(value: str) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def run_eda(df: pd.DataFrame, title: str = "ПАСПОРТ И РАЗВЕДОЧНЫЙ АНАЛИЗ ДАТАСЕТА (EDA)") -> None:
    print(f"=== {title} ===")
    print(f"Размер выборки: {df.shape[0]} строк, {df.shape[1]} столбцов")
    print(f"Колонки: {list(df.columns)}\n")

    print("--- Типы данных ---")
    print(df.dtypes.to_string(), "\n")

    print("--- Пропуски (NaN) ---")
    missing = pd.DataFrame({
        "count": df.isna().sum(),
        "pct_%": (df.isna().mean() * 100).round(2),
    })
    print(missing.to_string(), "\n")

    if "channel" in df.columns and "email" in df.columns:
        email_channel_mask = df["channel"] == "email"
        if email_channel_mask.any():
            email_filled = df.loc[email_channel_mask, "email"].notna().sum()
            email_total = int(email_channel_mask.sum())
            print(f"--- Поле email при channel == 'email': {email_filled}/{email_total} заполнено ---\n")

    print("--- Дубликаты ---")
    print(f"Полные дубли строк: {df.duplicated().sum()}")
    norm_text = df["claim_text"].fillna("").str.lower().str.strip()

    print(f"Дубли claim_text (точные): {df['claim_text'].dropna().duplicated().sum()}")
    print(f"Дубли claim_text (после нормализации): {norm_text.dropna().duplicated().sum()}\n")

    for target in ("claim_type", "priority"):
        print(f"--- Распределение целевой переменной: {target} ---")
        dist = pd.DataFrame({
            "count": df[target].value_counts(dropna=False),
            "pct_%": (df[target].value_counts(normalize=True, dropna=False) * 100).round(2),
        })
        print(dist.to_string(), "\n")

    if "policy_type" in df.columns:
        print("--- Распределение по policy_type ---")
        print(df["policy_type"].value_counts(dropna=False).to_string(), "\n")

    if "channel" in df.columns:
        print("--- Распределение по channel ---")
        print(df["channel"].value_counts(dropna=False).to_string(), "\n")

    if "created" in df.columns:
        print(f"Диапазон created: {df['created'].min()} — {df['created'].max()}\n")


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    print("=== ПРЕДОБРАБОТКА ДАННЫХ ===")
    df = df.copy()
    initial_rows = len(df)

    df = df.drop_duplicates()
    print(f"Удалено дубликатов строк: {initial_rows - len(df)}")

    before_drop_na = len(df)
    df = df.dropna(subset=["claim_type", "priority"])
    print(f"Удалено строк с пустыми целевыми метками: {before_drop_na - len(df)}")

    df["incident_category"] = df["incident_category"].fillna("не указано")
    df["claim_text"] = df["claim_text"].fillna("не указано")
    df["incident_summary"] = df["incident_summary"].fillna("")
    df["amount"] = df["amount"].fillna(df["amount"].median())

    text_cols = df.select_dtypes(include=["string"]).columns
    for col in text_cols:
        df[col] = (
            df[col]
            .fillna("")
            .str.lower()
            .str.replace(r"[^\w\s]", "", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    cols_existing = [col for col in COLUMNS_TO_DROP if col in df.columns]
    df = df.drop(columns=cols_existing)
    print(f"Удалены неинформативные столбцы: {cols_existing}")

    return df.reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strat_key = df["claim_type"].astype(str) + "||" + df["priority"].astype(str)
    counts = strat_key.value_counts()
    strat_for_split = strat_key if counts.min() >= 3 else None

    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=strat_for_split,
    )

    temp_key = (
        train_val_df["claim_type"].astype(str)
        + "||"
        + train_val_df["priority"].astype(str)
    )
    temp_counts = temp_key.value_counts()
    strat_for_val = temp_key if temp_counts.min() >= 2 else None

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=VAL_SHARE_OF_TEMP,
        random_state=RANDOM_STATE,
        stratify=strat_for_val,
    )
    return train_df, val_df, test_df


def main() -> None:
    df = pd.read_csv(INPUT_FILE)
    run_eda(df, title="EDA ДО ОЧИСТКИ")

    df_clean = preprocess_data(df)
    run_eda(df_clean, title="EDA ПОСЛЕ ОЧИСТКИ")

    train_df, val_df, test_df = split_dataset(df_clean)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df_clean.to_csv(OUTPUT_DIR / "claims_clean.csv", index=False, encoding="utf-8-sig")
    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(OUTPUT_DIR / "val.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False, encoding="utf-8-sig")

    n = len(df_clean)
    print("=== РАЗБИЕНИЕ ЗАВЕРШЕНО ===")
    print(f"clean: {n} строк -> data/claims_clean.csv")
    print(f"train: {len(train_df)} строк ({len(train_df)/n*100:.1f}%) -> data/train.csv")
    print(f"val:   {len(val_df)} строк ({len(val_df)/n*100:.1f}%) -> data/val.csv")
    print(f"test:  {len(test_df)} строк ({len(test_df)/n*100:.1f}%) -> data/test.csv")


if __name__ == "__main__":
    main()
