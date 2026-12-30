from contextlib import redirect_stdout
import io
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path("data")
DOC_DIR = Path("doc")
DATA_PATH = DATA_DIR / "insurance_claims_rb_5000.csv"
OUTPUT_CHART_PATH = DOC_DIR / "input_data_subgroups.png"

OUTPUT_CONSOLE_PATH = DOC_DIR / "depth_analysis_console.md"


def run_analysis() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    rows_count = len(df)
    exact_dupes = int(df.duplicated().sum())
    exact_text_dupes = int(df["claim_text"].dropna().duplicated().sum())

    norm_text = (
        df["claim_text"]
        .dropna()
        .str.lower()
        .str.replace(r"[^\w\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    norm_text_dupes = int(norm_text.duplicated().sum())

    print("Размер таблицы:", df.shape)
    print("Полных дубликатов строк:", exact_dupes)
    print("Точных дубликатов claim_text (без пропусков):", exact_text_dupes)
    print("Дубликатов claim_text после нормализации:", norm_text_dupes)

    df["text_words"] = df["claim_text"].fillna("").str.split().str.len()
    df["text_chars"] = df["claim_text"].fillna("").str.len()
    df["is_lowercase_text"] = df["claim_text"].dropna().apply(lambda s: s == s.lower())
    df["is_short_noisy"] = df["claim_text"].fillna("").str.len() < 45

    quantiles = df["text_words"].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    print("\nКвантили длины текста по словам:")
    print(quantiles)
    quantiles.rename("words").to_frame().to_csv(
        DATA_DIR / "text_length_quantiles.csv", encoding="utf-8-sig"
    )

    missing_by_channel = df.groupby("channel")[
        ["claim_text", "incident_category", "phone", "email", "address"]
    ].apply(lambda g: g.isna().mean().mul(100).round(2))
    print("\nДоля пропусков по каналам поступления, %:")
    print(missing_by_channel)
    missing_by_channel.to_csv(
        DATA_DIR / "missing_by_channel.csv", encoding="utf-8-sig"
    )

    cross_tab = (
        pd.crosstab(df["claim_type"], df["priority"], normalize="index") * 100
    ).round(2)
    print("\nПересечение claim_type и priority, %:")
    print(cross_tab)
    cross_tab.to_csv(
        DATA_DIR / "cross_tab_claim_type_priority.csv", encoding="utf-8-sig"
    )

    amount_stats = (
        df.groupby("priority")["amount"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
    )
    print("\nСтатистика amount по приоритетам:")
    print(amount_stats)
    amount_stats.to_csv(
        DATA_DIR / "amount_stats_by_priority.csv", encoding="utf-8-sig"
    )

    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    outliers_count = int(
        ((df["amount"] < q1 - 1.5 * iqr) | (df["amount"] > q3 + 1.5 * iqr)).sum()
    )
    print(f"\nВыбросы по amount (правило 1.5 * IQR): {outliers_count}")

    _, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ct_miss = (
        df.groupby("claim_type")["claim_text"]
        .apply(lambda s: s.isna().mean() * 100)
        .sort_values()
    )
    axes[0].barh(ct_miss.index, ct_miss.values, color="#3182ce")
    axes[0].set_title("Доля пропусков claim_text по типам обращений, %")
    axes[0].set_xlabel("Пропуски, %")

    pr_words = (
        df.groupby("priority")["text_words"]
        .median()
        .reindex(["низкий", "средний", "высокий"])
    )
    axes[1].bar(pr_words.index, pr_words.values, color=["#718096", "#3182ce", "#c53030"])
    axes[1].set_title("Медианная длина claim_text (слов) по приоритетам")
    axes[1].set_ylabel("Число слов")

    plt.tight_layout()
    plt.savefig(OUTPUT_CHART_PATH, dpi=150)
    plt.close()
    print(f"График сохранён: {OUTPUT_CHART_PATH}")


def main() -> None:
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        run_analysis()

    console_text = buffer.getvalue()
    print(console_text, end="")
    OUTPUT_CONSOLE_PATH.write_text(console_text, encoding="utf-8")
    print(f"Вывод консоли сохранён: {OUTPUT_CONSOLE_PATH}")


if __name__ == "__main__":
    main()
