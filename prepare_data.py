from pathlib import Path
import re
import pandas as pd
from sklearn.model_selection import train_test_split


INPUT_FILE = "insurance_claims_rb_5000.csv"
OUTPUT_DIR = Path("data")
RANDOM_STATE = 42

# Поля с персональными данными и техническими реквизитами, которые не нужны для обучения модели
COLUMNS_TO_DROP = ["full_name", "phone", "email", "address", "policy_number", "channel", "created"]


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
    if "claim_id" in df.columns:
        print(f"Дубли claim_id: {df['claim_id'].duplicated().sum()}")
    norm_text = df["claim_text"].fillna("").str.lower().str.strip()
    print(f"Дубли claim_text (точные): {df['claim_text'].dropna().duplicated().sum()}")
    print(f"Дубли claim_text (после нормализации): {norm_text[norm_text != ''].duplicated().sum()}\n")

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

    # 1. Удаление полных дубликатов и дубликатов по claim_id
    df = df.drop_duplicates()
    if "claim_id" in df.columns:
        df = df.drop_duplicates(subset=["claim_id"], keep="first")
    print(f"Удалено дубликатов строк/claim_id: {initial_rows - len(df)}")

    # 2. Удаление строк с пропусками в критичных полях (текст обращения и целевые классы)
    before_drop_na = len(df)
    df = df.dropna(subset=["claim_text", "claim_type", "priority"])
    df = df[df["claim_text"].astype(str).str.strip() != ""]
    print(f"Удалено строк с пустым claim_text / целевыми метками: {before_drop_na - len(df)}")

    # 3. Заполнение пропусков в остальных признаках
    if "incident_category" in df.columns:
        df["incident_category"] = df["incident_category"].fillna("не указано")
    if "incident_summary" in df.columns:
        df["incident_summary"] = df["incident_summary"].fillna("")
    if "amount" in df.columns and df["amount"].isna().any():
        df["amount"] = df["amount"].fillna(df["amount"].median())

    # 4. Нормализация текстовых полей
    df["claim_text"] = df["claim_text"].apply(normalize_text)
    if "incident_summary" in df.columns:
        df["incident_summary"] = df["incident_summary"].apply(normalize_text)

    # 5. Удаление ненужных полей (персональные данные и реквизиты)
    cols_existing = [col for col in COLUMNS_TO_DROP if col in df.columns]
    df = df.drop(columns=cols_existing)
    print(f"Удалены ненужные столбцы: {cols_existing}")
    print(f"Итоговый размер после очистки: {df.shape[0]} строк, {df.shape[1]} столбцов\n")

    return df.reset_index(drop=True)


def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Стратификация одновременно по двум целевым переменным
    strat_key = df["claim_type"].astype(str) + "||" + df["priority"].astype(str)

    # 70% train, 30% temp
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=strat_key,
    )

    # 30% temp -> 15% val, 15% test
    temp_strat = temp_df["claim_type"].astype(str) + "||" + temp_df["priority"].astype(str)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_strat,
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

    print("=== РАЗБИЕНИЕ ЗАВЕРШЕНО ===")
    print(f"clean: {len(df_clean)} строк -> data/claims_clean.csv")
    print(f"train: {len(train_df)} строк ({len(train_df)/len(df_clean)*100:.1f}%) -> data/train.csv")
    print(f"val:   {len(val_df)} строк ({len(val_df)/len(df_clean)*100:.1f}%) -> data/val.csv")
    print(f"test:  {len(test_df)} строк ({len(test_df)/len(df_clean)*100:.1f}%) -> data/test.csv")


if __name__ == "__main__":
    main()
