from pathlib import Path
import random
from datetime import datetime, timedelta
from faker import Faker
import pandas as pd

OUT_PATH = Path(__file__).resolve().parent.parent / "data"
OUT_FILE = OUT_PATH / "insurance_claims_rb_5000.csv"
from generator.claim_constants import (
    CATEGORIES,
    CHANNELS,
    CITIES_BY_REGION,
    CLAIM_TYPES,
    URGENCY_BY_PRIORITY,
)

CATEGORY_CODES = list(CATEGORIES.keys())
TYPE_KEYS = list(CLAIM_TYPES.keys())
PRIOTITY = list(URGENCY_BY_PRIORITY.keys())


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


def generate_email(fake: Faker, channel: str, rng: random.Random) -> str | None:
    if channel not in ("email", "registered_mail"):
        return None

    email = fake.free_email()
    if rng.random() < 0.05:
        email = email.upper()
    return email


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


def generate_policy_number(prefix: str, created_dt: datetime, rng: random.Random) -> str:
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


def generate_amount(claim_key: str, range: tuple[float, float], rng: random.Random) -> float:
    low, high = range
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
    if incident_cat in ("DMS", "OSG"):
        weights[0] += 0.10
        weights[2] = max(0.05, weights[2] - 0.10)
    return rng.choices(PRIOTITY, weights=weights, k=1)[0]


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


def pick_template(claim_key: str, cat_code: str, rng: random.Random) -> str:
    claim_cfg = CLAIM_TYPES[claim_key]
    specific = claim_cfg["templates_by_category"].get(cat_code, [])
    pool = specific + claim_cfg["general_templates"]
    return rng.choice(pool)


def generate_dataset(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    fake = Faker("ru_RU")
    fake.seed_instance(seed)

    start_dt = datetime(2026, 1, 1, 9, 0, 0)
    rows = []

    for i in range(1, n_rows + 1):
        c_key = rng.choice(TYPE_KEYS)
        c_info = CLAIM_TYPES[c_key]
        cat_code = rng.choice(CATEGORY_CODES)
        cat_info = CATEGORIES[cat_code]
        cat_range = cat_info["claim_range"]

        incident_cat = cat_info["category"]
        incident_summary = rng.choice(cat_info["summaries"])
        policy_type = cat_info["policy_type"]

        created_dt = start_dt + timedelta(minutes=rng.randint(0, 60 * 24 * 180))
        created_str = created_dt.strftime("%Y-%m-%d %H:%M:%S")
        policy_number = generate_policy_number(cat_code, created_dt, rng)
        priority = choose_priority(c_key, cat_code, rng)

        template = pick_template(c_key, cat_code, rng)
        urgency_phrase = rng.choice(URGENCY_BY_PRIORITY[priority])
        raw_text = template.format(urgency_phrase=urgency_phrase)
        text = inject_text_typos(raw_text, rng, prob=0.35)

        full_name = generate_full_name(fake, rng)
        phone = generate_phone(rng)
        channel = rng.choice(CHANNELS)
        email = generate_email(fake, channel, rng)
        address = generate_address(fake, rng)
        amount = generate_amount(c_key, cat_range, rng)

        if rng.random() < 0.03:
            phone = None
        if rng.random() < 0.02:
            address = None
        if rng.random() < 0.015:
            text = None
        if rng.random() < 0.05:
            incident_cat = None

        rows.append(
            {
                "claim_id": f"CLM-{i:05d}",
                "full_name": full_name,
                "phone": phone,
                "email": email,
                "address": address,
                "policy_type": policy_type,
                "policy_number": policy_number,
                "claim_type": c_info["label"],
                "priority": priority,
                "incident_category": incident_cat,
                "incident_summary": incident_summary,
                "claim_text": text,
                "amount": amount,
                "channel": channel,
                "created": created_str,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_rows=5000, seed=42)
    df.to_csv( OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Сохранено строк: {len(df)} -> {OUT_FILE}")
    print(df.isna().sum())


if __name__ == "__main__":
    main()
