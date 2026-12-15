import random
from datetime import datetime, timedelta
from faker import Faker
import pandas as pd


CLAIM_TYPES = {
    "payout_claim": {
        "label": "Требование выплаты возмещения",
        "templates": [
            "Направляю заявление о выплате страхового возмещения по договору страхования, акт осмотра и справка ГАИ приложены, {urgency_phrase}.",
            "Прошу произвести страховую выплату по заявленному случаю в соответствии с правилами страхования, {urgency_phrase}.",
            "Подаю обращение на возмещение расходов на восстановительный ремонт и лечение в рамках страховой суммы, {urgency_phrase}.",
            "Прошу перечислить страховое возмещение на карт-счёт по подтверждённому страховому случаю, {urgency_phrase}.",
            "Заявляю требование о выплате страхового возмещения по полису ОСГО владельцев транспортных средств, все справки переданы, {urgency_phrase}.",
            "Прошу выплатить страховое возмещение в связи с повреждением имущества по договору добровольного страхования, {urgency_phrase}.",
            "Направляю заявление на получение страховой выплаты по факту страхового случая с приложением платёжных документов, {urgency_phrase}.",
        ],
    },
    "delay_complaint": {
        "label": "Жалоба на затягивание сроков",
        "templates": [
            "Претензия в связи с нарушением сроков составления акта о страховом случае и выплаты возмещения, {urgency_phrase}.",
            "Все документы переданы страховщику в установленный срок, однако решение до сих пор не принято и выплата не поступила, {urgency_phrase}.",
            "Жалоба на затягивание рассмотрения материалов дела и направления на СТО без мотивированного уведомления, {urgency_phrase}.",
            "Нарушены регламентные сроки урегулирования убытка по договору добровольного страхования, {urgency_phrase}.",
            "Обращаюсь с жалобой на длительное нерассмотрение заявления о выплате возмещения и затягивание проверки обстоятельств случая, {urgency_phrase}.",
            "Претензия по факту просрочки выплаты страхового возмещения по полису ОСГО свыше установленных правил сроков, {urgency_phrase}.",
            "Документы направлены страховщику в полном объёме, но акт о страховом случае не оформлен и выплата задерживается, {urgency_phrase}.",
        ],
    },
    "amount_dispute": {
        "label": "Несогласие с суммой выплаты",
        "templates": [
            "Претензия по размеру страхового возмещения: выплаченная сумма существенно ниже фактической стоимости ремонта, {urgency_phrase}.",
            "Не согласен с калькуляцией размера вреда и процентом износа деталей при расчёте возмещения по ОСГО, {urgency_phrase}.",
            "Требую пересмотреть размер выплаты на основании заключения независимой экспертизы и заказ-наряда СТО, {urgency_phrase}.",
            "Выплаченное возмещение не покрывает реальный ущерб имуществу по смете восстановительных работ, {urgency_phrase}.",
            "Не согласен с определённой страховщиком суммой возмещения, прошу пересчитать ущерб по заключению специалиста по оценке, {urgency_phrase}.",
            "Претензия на занижение страховой выплаты по АвтоКАСКО: перечисленных средств недостаточно для восстановления автомобиля, {urgency_phrase}.",
            "Считаю размер выплаченного возмещения заниженным относительно понесённых затрат и прошу произвести доплату, {urgency_phrase}.",
        ],
    },
    "refusal_appeal": {
        "label": "Обжалование отказа / досудебная претензия",
        "templates": [
            "Досудебная претензия: не согласен с отказом в выплате страхового возмещения, прошу отменить решение, {urgency_phrase}.",
            "Обжалую отказ в признании события страховым случаем по правилам добровольного страхования, доводы считаю необоснованными, {urgency_phrase}.",
            "Направляю досудебную претензию по факту неправомерного отказа в покрытии медицинских расходов по ДМС, {urgency_phrase}.",
            "Требую пересмотреть отказ в выплате по полису ОСГО и направить письменный мотивированный ответ, {urgency_phrase}.",
            "Досудебная претензия об отмене решения об отказе в страховой выплате со ссылкой на условия договора и правила страхования, {urgency_phrase}.",
            "Не согласен с отказом в выплате возмещения по повреждённому имуществу и требую повторно рассмотреть материалы дела, {urgency_phrase}.",
            "Обжалую отказ страховщика в компенсации расходов и направляю досудебное требование об урегулировании спора, {urgency_phrase}.",
        ],
    },
    "recalculation_correction": {
        "label": "Требование перерасчёта / исправления данных",
        "templates": [
            "Претензия из-за ошибки в банковских реквизитах и расчёте суммы в акте о страховом случае, {urgency_phrase}.",
            "Прошу произвести перерасчёт страховой выплаты после предоставления уточнённой справки и чеков из медучреждения, {urgency_phrase}.",
            "В расчёте возмещения допущена техническая ошибка, прошу скорректировать сумму и доплатить разницу, {urgency_phrase}.",
            "Требую исправить неверные данные полиса и пересчитать размер страхового возмещения по заявлению, {urgency_phrase}.",
            "Прошу пересчитать сумму страхового возмещения после устранения опечатки в расчёте и добавления новых документов, {urgency_phrase}.",
            "Претензия по поводу некорректных сведений в акте урегулирования и необходимости перерасчёта выплаты, {urgency_phrase}.",
            "Требую исправить ошибочные реквизиты и данные заявителя в материалах дела и произвести корректный расчёт выплаты, {urgency_phrase}.",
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

INCIDENT_SUMMARIES_BY_CATEGORY = {
    "ОСГО владельцев ТС": [
        "ДТП на перекрёстке, повреждены бампер и крыло автомобиля потерпевшего",
        "Столкновение при перестроении в городском потоке, оформлен европротокол",
        "Наезд на стоящее транспортное средство во дворе, повреждена дверь",
        "ДТП с участием двух легковых автомобилей, требуется ремонт кузова",
    ],
    "АвтоКАСКО (добровольное)": [
        "Повреждение кузова и лобового стекла в результате падения ветки",
        "ДТП в сложных погодных условиях, сработали подушки безопасности",
        "Царапины и вмятина на парковке торгового центра неустановленным лицом",
        "Повреждение ходовой части при наезде на дорожное препятствие",
    ],
    "Медицинское страхование (ДМС)": [
        "Острое заболевание, потребовались консультация врача и лабораторные анализы",
        "Направление на плановую диагностику и амбулаторное лечение по программе ДМС",
        "Экстренное обращение в клинику с острой болью и назначение медикаментов",
        "Стоматологическая помощь по страховому случаю в рамках лимита полиса",
    ],
    "Страхование жилых помещений и имущества": [
        "Залитие квартиры сверху из-за разрыва подводки на кухне",
        "Повреждение отделки и бытовой техники в результате короткого замыкания",
        "Подтопление помещения после сильного ливня и протечки кровли",
        "Повреждение оконного блока и мебели из-за порывистого ветра",
    ],
    "Страхование от несчастных случаев и болезней": [
        "Бытовая травма с растяжением связок и временной потерей трудоспособности",
        "Перелом конечности при падении на скользком участке, открыт больничный лист",
        "Травма во время занятий спортом, зафиксированная в травмпункте",
        "Временная нетрудоспособность вследствие острого заболевания",
    ],
}

POLICY_TYPE_BY_CATEGORY = {
    "ОСГО владельцев ТС": "ОСГО",
    "АвтоКАСКО (добровольное)": "АвтоКАСКО",
    "Медицинское страхование (ДМС)": "ДМС",
    "Страхование жилых помещений и имущества": "имущество",
    "Страхование от несчастных случаев и болезней": "несчастный случай",
}

CITIES_BY_REGION = {
    "г. Минск": ["Минск"],
    "Минская": ["Борисов", "Солигорск", "Молодечно", "Слуцк", "Жодино"],
    "Брестская": ["Брест", "Барановичи", "Пинск", "Кобрин"],
    "Витебская": ["Витебск", "Орша", "Новополоцк", "Полоцк"],
    "Гомельская": ["Гомель", "Мозырь", "Жлобин", "Речица"],
    "Гродненская": ["Гродно", "Лида", "Слоним", "Волковыск"],
    "Могилёвская": ["Могилёв", "Бобруйск", "Осиповичи", "Горки"],
}

URGENCY_BY_PRIORITY = {
    "высокий": [
        "требуется срочное рассмотрение и оперативное принятие решения",
        "ситуация критическая, прошу взять претензию в работу незамедлительно",
        "срок досудебного урегулирования истекает, нужна немедленная реакция",
        "прошу рассмотреть обращение в приоритетном порядке в связи с острой необходимостью",
        "требуется безотлагательное вмешательство и скорейшее урегулирование вопроса",
    ],
    "средний": [
        "прошу рассмотреть претензию в установленный срок",
        "пакет документов приложен, ожидаю письменный ответ по существу",
        "вопрос требует проверки специалистом отдела урегулирования убытков",
        "прошу дать мотивированный ответ после проверки представленных материалов",
        "обращение направлено для плановой проверки и подготовки решения",
    ],
    "низкий": [
        "прошу разъяснить порядок расчёта и дать ответ в плановом порядке",
        "обращаюсь для уточнения деталей начисления без срочной спешки",
        "прошу проверить информацию по обращению в стандартном режиме",
        "буду признателен за пояснения по условиям расчёта в удобный срок",
        "прошу зафиксировать обращение и ответить при текущей загрузке специалистов",
    ],
}

CHANNELS = ["email", "mobile_app", "web_form", "registered_mail", "office_visit"]


def corrupt_word(word: str, rng: random.Random) -> str:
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


def generate_full_name(fake: Faker, rng: random.Random) -> str:
    if rng.random() < 0.5:
        full_name = f"{fake.last_name_female()} {fake.first_name_female()} {fake.middle_name_female()}"
    else:
        full_name = f"{fake.last_name_male()} {fake.first_name_male()} {fake.middle_name_male()}"

    if rng.random() < 0.08:
        parts = full_name.split(" ")
        idx = rng.randint(0, 2)
        parts[idx] = corrupt_word(parts[idx], rng)
        full_name = " ".join(parts)
    if rng.random() < 0.05:
        full_name = full_name.lower()

    return full_name


def generate_phone(rng: random.Random) -> str:
    code = rng.choice(["29", "33", "44", "25"])
    part1 = rng.randint(100, 999)
    part2 = rng.randint(10, 99)
    part3 = rng.randint(10, 99)
    return f"+375 ({code}) {part1}-{part2}-{part3}"


def generate_address(fake: Faker, rng: random.Random) -> str:
    region_weights = [22, 14, 13, 12, 14, 12, 13]
    regions = list(CITIES_BY_REGION.keys())
    region = rng.choices(regions, weights=region_weights, k=1)[0]
    place = rng.choice(CITIES_BY_REGION[region])
    if rng.random() < 0.05:
        place = corrupt_word(place, rng)

    street = fake.street_name()
    house = rng.randint(1, 180)
    flat = rng.randint(1, 240)

    if region == "г. Минск" or place.lower() == "минск":
        addr = f"г. Минск, {street}, д. {house}, кв. {flat}"
    else:
        addr = f"{region} обл., г. {place}, {street}, д. {house}, кв. {flat}"

    if rng.random() < 0.05:
        addr = addr.lower()
    return addr


def generate_policy_number(policy_type: str, created_dt: datetime, rng: random.Random) -> str:
    prefixes = {
        "ОСГО": "OSG",
        "АвтоКАСКО": "KSK",
        "ДМС": "DMS",
        "имущество": "PRP",
        "несчастный случай": "ACD",
    }
    prefix = prefixes.get(policy_type, "POL")
    num = rng.randint(100000, 999999)

    if rng.random() < 0.04:
        digits = list(str(num))
        idx = rng.randint(0, len(digits) - 1)
        digits[idx] = str((int(digits[idx]) + 1) % 10)
        num_str = "".join(digits)
    else:
        num_str = str(num)

    issue_dt = created_dt - timedelta(days=rng.randint(1, 365))
    date_str = issue_dt.strftime("%d%m%Y")
    return f"{prefix}-{num_str}-{date_str}"


def generate_amount_byn(claim_key: str, incident_cat: str, rng: random.Random) -> float:
    ranges_by_category = {
        "ОСГО владельцев ТС": (150.0, 6500.0),
        "АвтоКАСКО (добровольное)": (250.0, 9500.0),
        "Медицинское страхование (ДМС)": (80.0, 3200.0),
        "Страхование жилых помещений и имущества": (120.0, 7500.0),
        "Страхование от несчастных случаев и болезней": (100.0, 4500.0),
    }
    low, high = ranges_by_category.get(incident_cat, (100.0, 5000.0))
    
    # Для споров по сумме и перерасчёта суммы чаще меньше основной выплаты
    if claim_key in ("amount_dispute", "recalculation_correction"):
        high = min(high, 4000.0)

    return round(rng.uniform(low, high), 2)


def choose_priority(claim_key: str, incident_cat: str, rng: random.Random) -> str:
    weights_map = {
        "payout_claim": [0.25, 0.55, 0.20],
        "delay_complaint": [0.40, 0.45, 0.15],
        "amount_dispute": [0.35, 0.50, 0.15],
        "refusal_appeal": [0.55, 0.35, 0.10],
        "recalculation_correction": [0.20, 0.55, 0.25],
    }
    weights = list(weights_map[claim_key])
    if incident_cat in ("Медицинское страхование (ДМС)", "ОСГО владельцев ТС"):
        weights[0] += 0.10
        weights[2] = max(0.05, weights[2] - 0.10)
    return rng.choices(["высокий", "средний", "низкий"], weights=weights, k=1)[0]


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


def generate_dataset(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    fake = Faker("ru_RU")
    fake.seed_instance(seed)

    type_keys = list(CLAIM_TYPES.keys())
    start_dt = datetime(2026, 1, 1, 9, 0, 0)
    rows = []

    for i in range(1, n_rows + 1):
        c_key = rng.choice(type_keys)
        c_info = CLAIM_TYPES[c_key]
        incident_cat = rng.choice(INCIDENT_CATEGORIES)
        incident_summary = rng.choice(INCIDENT_SUMMARIES_BY_CATEGORY[incident_cat])
        policy_type = POLICY_TYPE_BY_CATEGORY[incident_cat]

        created_dt = start_dt + timedelta(minutes=rng.randint(0, 60 * 24 * 180))
        created_str = created_dt.strftime("%Y-%m-%d %H:%M:%S")
        policy_number = generate_policy_number(policy_type, created_dt, rng)
        priority = choose_priority(c_key, incident_cat, rng)

        template = rng.choice(c_info["templates"])
        urgency_phrase = rng.choice(URGENCY_BY_PRIORITY[priority])
        raw_text = template.format(urgency_phrase=urgency_phrase)
        text = inject_text_typos(raw_text, rng, prob=0.35)

        full_name = generate_full_name(fake, rng)
        phone = generate_phone(rng)
        address = generate_address(fake, rng)
        amount_byn = generate_amount_byn(c_key, incident_cat, rng)
        channel = rng.choice(CHANNELS)

        if rng.random() < 0.02:
            full_name = None
        if rng.random() < 0.03:
            phone = None
        if rng.random() < 0.02:
            address = None
        if rng.random() < 0.03:
            policy_number = None
        if rng.random() < 0.03:
            amount_byn = None
        if rng.random() < 0.015:
            text = None
        if rng.random() < 0.04:
            incident_summary = None
        if rng.random() < 0.05:
            incident_cat = None

        rows.append(
            {
                "claim_id": f"CLM-{i:05d}",
                "full_name": full_name,
                "phone": phone,
                "address": address,
                "policy_type": policy_type,
                "policy_number": policy_number,
                "claim_type": c_info["label"],
                "priority": priority,
                "incident_category": incident_cat,
                "incident_summary": incident_summary,
                "claim_text": text,
                "amount_byn": amount_byn,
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
    print(df.isna().sum())


if __name__ == "__main__":
    main()