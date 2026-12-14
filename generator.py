import random
from datetime import datetime, timedelta
import pandas as pd


CLAIM_TYPES = {
    "payout_claim": {
        "label": "Требование выплаты возмещения",
        "templates": [
            "Направляю заявление о выплате страхового возмещения в BYN по договору страхования, акт осмотра и справка ГАИ приложены, {urgency_phrase}.",
            "Прошу произвести страховую выплату по заявленному случаю в соответствии с главой 48 ГК РБ и правилами страхования, {urgency_phrase}.",
            "Подаю обращение на возмещение расходов на восстановительный ремонт и лечение в рамках страховой суммы, {urgency_phrase}.",
            "Прошу перечислить страховое возмещение на карт-счёт в белорусских рублях по подтверждённому случаю, {urgency_phrase}.",
        ],
    },
    "delay_complaint": {
        "label": "Жалоба на затягивание сроков",
        "templates": [
            "Претензия в связи с нарушением сроков составления акта о страховом случае и выплаты возмещения по Указу № 530, {urgency_phrase}.",
            "Все документы переданы страховщику в установленный срок, однако решение до сих пор не принято и выплата в BYN не поступила, {urgency_phrase}.",
            "Жалоба на затягивание рассмотрения материалов дела и направления на СТО без мотивированного уведомления, {urgency_phrase}.",
            "Нарушены регламентные сроки урегулирования убытка по договору добровольного страхования, {urgency_phrase}.",
        ],
    },
    "amount_dispute": {
        "label": "Несогласие с суммой выплаты",
        "templates": [
            "Претензия по размеру страхового возмещения: выплаченная сумма в BYN существенно ниже фактической стоимости ремонта, {urgency_phrase}.",
            "Не согласен с калькуляцией размера вреда и процентом износа деталей при расчёте возмещения по ОСГО, {urgency_phrase}.",
            "Требую пересмотреть размер выплаты на основании заключения независимой экспертизы и заказ-наряда СТО, {urgency_phrase}.",
            "Выплаченное возмещение не покрывает реальный ущерб имуществу по смете восстановительных работ, {urgency_phrase}.",
        ],
    },
    "refusal_appeal": {
        "label": "Обжалование отказа / досудебная претензия",
        "templates": [
            "Досудебная претензия в порядке ст. 10 ГК РБ: не согласен с отказом в выплате страхового возмещения, прошу отменить решение, {urgency_phrase}.",
            "Обжалую отказ в признании события страховым случаем по правилам добровольного страхования, доводы считаю необоснованными, {urgency_phrase}.",
            "Направляю досудебную претензию по факту неправомерного отказа в покрытии медицинских расходов по ДМС, {urgency_phrase}.",
            "Требую пересмотреть отказ в выплате по полису ОСГО и направить письменный мотивированный ответ, {urgency_phrase}.",
        ],
    },
    "recalculation_correction": {
        "label": "Требование перерасчёта / исправления данных",
        "templates": [
            "Претензия из-за ошибки в банковских реквизитах и расчёте суммы в акте о страховом случае, {urgency_phrase}.",
            "Прошу произвести перерасчёт страховой выплаты после предоставления уточнённой справки и чеков из медучреждения, {urgency_phrase}.",
            "В расчёте возмещения допущена техническая ошибка, прошу скорректировать сумму в BYN и доплатить разницу, {urgency_phrase}.",
            "Требую исправить неверные данные полиса и пересчитать размер страхового возмещения по заявлению, {urgency_phrase}.",
        ],
    },
}

INCIDENT_CATEGORIES = [
    "ОСГО владельцев ТС",
    "АвтоКАСКО (добровольное)",
    "Медицинское страхование (ДМС)",
    "Страхование жилых помещений и имущества",
    "Страхование от несчастных случаев и болезней",
]

URGENCY_BY_PRIORITY = {
    "высокий": [
        "требуется срочное рассмотрение и оперативное принятие решения",
        "ситуация критическая, прошу взять претензию в работу незамедлительно",
        "срок досудебного урегулирования истекает, нужна немедленная реакция",
    ],
    "средний": [
        "прошу рассмотреть претензию в срок, установленный законодательством РБ",
        "пакет документов приложен, ожидаю письменный ответ по существу",
        "вопрос требует проверки специалистом отдела урегулирования убытков",
    ],
    "низкий": [
        "прошу разъяснить порядок расчёта и дать ответ в плановом порядке",
        "обращаюсь для уточнения деталей начисления без срочной спешки",
        "прошу проверить информацию по обращению в стандартном режиме",
    ],
}

CHANNELS = ["email", "mobile_app", "web_form", "registered_mail", "office_visit"]


def corrupt_word(word: str, rng: random.Random) -> str:
    # Ошибки в словах (перестановка соседних букв, пропуск или замена)
    letters = [i for i, ch in enumerate(word) if ch.isalpha()]
    if len(letters) < 4:
        return word

    mode = rng.choice(["swap", "drop", "replace"])
    chars = list(word)

    if mode == "swap":
        idx = rng.choice(letters[1:-1])
        if chars[idx + 1].isalpha():
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    elif mode == "drop":
        idx = rng.choice(letters[1:-1])
        chars.pop(idx)
    else:
        replacements = {"о": "а", "а": "о", "е": "и", "и": "е", "т": "д", "з": "с"}
        candidates = [i for i in letters[1:] if chars[i].lower() in replacements]
        if candidates:
            idx = rng.choice(candidates)
            orig = chars[idx]
            sub = replacements[orig.lower()]
            chars[idx] = sub.upper() if orig.isupper() else sub

    return "".join(chars)


def inject_text_typos(text: str, rng: random.Random, prob: float = 0.35) -> str:
    if rng.random() > prob:
        return text
    words = text.split(" ")
    n_errors = rng.choice([1, 2])
    for _ in range(n_errors):
        w_idx = rng.randint(0, len(words) - 1)
        words[w_idx] = corrupt_word(words[w_idx], rng)
    result = " ".join(words)
    if rng.random() < 0.2:
        result = result.lower()
    return result


def choose_priority(claim_key: str, incident_cat: str, rng: random.Random) -> str:
    weights_map = {
        "payout_claim": [0.25, 0.55, 0.20],
        "delay_complaint": [0.40, 0.45, 0.15],
        "amount_dispute": [0.35, 0.50, 0.15],
        "refusal_appeal": [0.55, 0.35, 0.10],
        "recalculation_correction": [0.20, 0.55, 0.25],
    }
    weights = list(weights_map[claim_key])
    if incident_cat in ("Медицинское страхование (ДМС)", "ОСГО владельцев ТС (Указ № 530)"):
        weights[0] += 0.10
        weights[2] = max(0.05, weights[2] - 0.10)
    return rng.choices(["высокий", "средний", "низкий"], weights=weights, k=1)[0]


def generate_dataset(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    type_keys = list(CLAIM_TYPES.keys())
    start_dt = datetime(2026, 1, 1, 9, 0, 0)
    rows = []

    for i in range(1, n_rows + 1):
        c_key = rng.choice(type_keys)
        c_info = CLAIM_TYPES[c_key]
        incident_cat = rng.choice(INCIDENT_CATEGORIES)
        priority = choose_priority(c_key, incident_cat, rng)

        template = rng.choice(c_info["templates"])
        urgency_phrase = rng.choice(URGENCY_BY_PRIORITY[priority])
        raw_text = template.format(urgency_phrase=urgency_phrase)
        text = inject_text_typos(raw_text, rng, prob=0.35)

        created_dt = start_dt + timedelta(minutes=rng.randint(0, 60 * 24 * 180))
        created_str = created_dt.strftime("%Y-%m-%d %H:%M:%S")
        channel = rng.choice(CHANNELS)


        if rng.random() < 0.015:
            text = None
        if rng.random() < 0.05:
            incident_cat = None
        if rng.random() < 0.04:
            channel = None
        if rng.random() < 0.03:
            created_str = None

        rows.append(
            {
                "claim_id": f"CLM-{i:05d}",
                "claim_text": text,
                "claim_type": c_info["label"],
                "priority": priority,
                "incident_category": incident_cat,
                "channel": channel,
                "created_at": created_str,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    df = generate_dataset(n_rows=5000, seed=42)
    out_file = "insurance_claims_rb_5000.csv"
    df.to_csv(out_file, index=False, encoding="utf-8-sig")

    print(f"Сохранено строк: {len(df)} -> {out_file}")
    print("\nКоличество пропусков по столбцам:")
    print(df.isna().sum())
    print("\nРаспределение по типам претензий:")
    print(df["claim_type"].value_counts())
    print("\nРаспределение по приоритетам:")
    print(df["priority"].value_counts())


if __name__ == "__main__":
    main()