from pathlib import Path
from datetime import datetime
import pandas as pd

# Путь к вашему датасету
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH_CLEAN = BASE_DIR / "data" / "claims_clean.csv"
CSV_PATH = BASE_DIR / "data" / "insurance_claims_rb_5000.csv"
DOC_PATH = BASE_DIR / "doc" 
OUTPUT_PATH = DOC_PATH / "dataset_passport.md"

# Описания полей для паспорта (взяты из схемы вашего генератора)
COLUMN_DESCRIPTIONS = {
    "claim_id": "Уникальный идентификатор страхового обращения",
    "full_name": "ФИО заявителя",
    "phone": "Контактный телефон ",
    "email": "Электронная почта ",
    "address": "Адрес заявителя по регионам РБ",
    "policy_type": "Тип страхового полиса",
    "policy_number": "Номер полиса",
    "claim_type": "Тип обращения / претензии",
    "priority": "Приоритет обработки",
    "incident_category": "Категория страхового случая",
    "incident_summary": "Краткое описание страхового события(возможны пропуски ~4%)",
    "claim_text": "Текст обращения с учётом приоритета",
    "amount": "Сумма заявленного требования / ущерба",
    "channel": "Канал поступления обращения",
    "created": "Дата и время регистрации обращения",
}


def format_distribution(series: pd.Series, top_n: int = 10) -> str:
    vc = series.value_counts(dropna=False).head(top_n)
    total = len(series)
    lines = [
        "| Значение | Количество | Доля, % |", 
        "| :--- | ---: | ---: |"]
    for val, cnt in vc.items():
        label = "<пропуск>" if pd.isna(val) else str(val)
        pct = cnt / total * 100
        lines.append(f"| {label} | {cnt} | {pct:.2f}% |")
    return "\n".join(lines)

def fields_spred(df: pd.DataFrame) -> str:
    md_parts = []
    for col, title in [
        ("claim_type", "Распределение по типам обращений (`claim_type`)"),
        ("priority", "Распределение по приоритетам (`priority`)"),
        ("incident_category", "Распределение по категориям событий (`incident_category`)"),
        ("policy_type", "Распределение по типам полисов (`policy_type`)"),
        ("incident_summary", "Распределение по инфонмации об инциденте (`incident_summary`)"),
    ]:
        if col in df.columns:
            md_parts.append(f"## {title}")
            md_parts.append(format_distribution(df[col]))
            md_parts.append("")
    return "\n".join(md_parts)

def ammount_info(df: pd.DataFrame) -> str:
    s = df["amount"].dropna()
    if s.empty:
        return "Поле `amount` не содержит числовых значений.\n\n"

    return (
        f"## Распределение по стоимости (`amount`)\n"
        f"- **Минимум:** {s.min():.2f}\n"
        f"- **Максимум:** {s.max():.2f}\n"
        f"- **Среднее:** {s.mean():.2f}\n"
        f"- **Медиана:** {s.median():.2f}\n"
        f"- **Стд. отклонение:** {s.std():.2f}\n\n"
    )

def schema_info(df: pd.DataFrame) -> str:
    n_rows = len(df)
    target_cols = {"claim_type", "priority"}

    schema_lines = [
        "##  Структура данных и пропуски",
        "",
        "| Целевой | № | Поле | Тип данных | Пропусков | Доля пропусков | Уникальных | Описание |",
        "| :---: | ---: | :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for i, col in enumerate(df.columns, start=1):
        target = "+" if col in target_cols else "-"
        miss = int(df[col].isna().sum())
        miss_pct = miss / n_rows * 100 if n_rows else 0.0
        uniq = int(df[col].nunique(dropna=True))
        dtype = str(df[col].dtype)
        desc = COLUMN_DESCRIPTIONS.get(col, "—")
        
        schema_lines.append(
            f"| {target} | {i} | `{col}` | `{dtype}` | {miss} | {miss_pct:.2f}% | {uniq} | {desc} |"
        )
    schema_lines.append("")
    return "\n".join(schema_lines)

def build_passport(csv_path: Path, csv_path_clean: Path, output_path: Path) -> None:
    DOC_PATH.mkdir(parents=True, exist_ok=True)
    for path in [csv_path, csv_path_clean]:
      if not path.exists():
          raise FileNotFoundError(f"Файл не найден: {path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    file_size_kb = csv_path.stat().st_size / 1024
    n_rows, n_cols = df.shape
    duplicates = int(df.duplicated().sum())

    df_clean = pd.read_csv(csv_path_clean, encoding="utf-8-sig")
    n_rows_clean, n_cols_clean = df_clean.shape
    
    # Диапазон дат
    date_info = "н/д"
    if "created" in df.columns:
        dt = pd.to_datetime(df["created"], errors="coerce").dropna()
        if not dt.empty:
            date_info = f"{dt.min():%Y-%m-%d %H:%M} — {dt.max():%Y-%m-%d %H:%M}"

    # Таблица структуры и пропусков
    schema_before = schema_info(df)
    schema_after = schema_info(df_clean)

    # Распределения по ключевым категориальным полям
    fields_info = fields_spred(df)
    fields_info_clean = fields_spred(df_clean)

    # Распределения по числовым полям
    ammount = ammount_info(df)
    ammount_clean = ammount_info(df_clean)

    md_parts = [
        "# Паспорт набора данных",
        "",
        "## Общие сведения",
        f"- **Название файла:** `{csv_path.name}`",
        f"- **Назначение:** Курсовая работа по дисциплине «Прикладные интеллектуальные системы» на тему: «Классификатор страховых претензий по типу и приоритету обработки»",
        f"- **Происхождение данных:** синтетический набор данных",
        f"- **Размер файла:** {file_size_kb:.1f} КБ",
        f"- **Разбивка (test/train/val):** 70/15/15",
        f"- **Количество записей (до обработки):** {n_rows}",
        f"- **Количество признаков (до обработки):** {n_cols}",
        f"- **Полных дубликатов строк:** {duplicates}",
        f"- **Период данных:** {date_info}",
        f"- **Дата формирования паспорта:** {datetime.now():%Y-%m-%d %H:%M}",
        f"- **Обработка:** удаление неинформативных признаков, пропусков и дубликатов",
        f"- **Количество записей (после обработки):** {n_rows_clean}",
        f"- **Количество признаков (после обработки):** {n_cols_clean}",
        "",
        f"{schema_before}",
        f"{fields_info}",
        f"{ammount}"
        f""
        f"##  ПОСЛЕ ОБРАБОТКИ ",
        "",
        f"{schema_after}",
        f"{fields_info_clean}"
        f"{ammount_clean}"
    ]

    output_path.write_text("\n".join(md_parts), encoding="utf-8")
    print(f"Паспорт набора данных сохранён: {output_path}")


if __name__ == "__main__":
    build_passport(CSV_PATH, CSV_PATH_CLEAN, OUTPUT_PATH)
