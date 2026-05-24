"""
Инструкция по запуску:
1. pip install pandas emoji
2. Проверьте INPUT_FILE и OUTPUT_DIR ниже.
3. Запуск: python C:\\Diploma\\stage_2\\parsing\\split_personalized_dataset.py

Для каждого user_id:
  - train_{user_id}.jsonl — 90% строк (как раньше)
  - test_{user_id}.csv — 10% нарезка по словам (как раньше)
  - val_{user_id}.jsonl — те же 10% исходных записей, что дали test CSV,
    в том же формате, что и train: одна JSON-строка = { "text", "user_id" }

Стабильность сплитов: RANDOM_SEED + один вызов random.seed до цикла;
порядок обхода пользователей = порядок первого появления user_id в INPUT_FILE
(словарь user_data, Python 3.7+). Не добавляйте random() без нужды — сдвинет
все шафлы после него. Для сравнения прогонов: хэш train/val файлов или
сверка с эталоном.
"""

import json
import os
import random
import re
import warnings
from collections import defaultdict

import emoji
import pandas as pd

# --- НАСТРОЙКИ ПУТЕЙ ---
INPUT_FILE = r"C:\Diploma\stage_2\data\selected_users\combined.jsonl"
OUTPUT_DIR = r"C:\Diploma\stage_2\data\selected_users\splits"

# --- НАСТРОЙКИ РАЗБИЕНИЯ ---
# Фиксирован: менять только намеренно; при смене сплиты изменятся.
RANDOM_SEED = 42

USER_RATIOS = {
    "kinochat": 0.98,
    "pikabu": 0.98,
    "butilka": 0.99,
    "deusops": 0.9,
    "default": 0.9,
}

# Тот же regex, что и раньше (mode 2)
WORD_REGEX = re.compile(r"([a-zA-Zа-яА-ЯёЁ-]+)")


def _read_jsonl_user_groups(path: str) -> dict:
    """
    user_id -> list of records in порядке строк файла.
    Порядок ключей = порядок первого появления user_id.
    """
    user_data: dict = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            uid = record.get("user_id")
            if uid is not None:
                user_data[uid].append(record)
    return user_data


def process_datasets() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(f"Нет INPUT_FILE: {INPUT_FILE}")

    # Детерминизм: один сид, один источник случайности на весь ран
    random.seed(RANDOM_SEED)

    user_data = _read_jsonl_user_groups(INPUT_FILE)
    print(
        f"RANDOM_SEED={RANDOM_SEED} (не меняйте без смены сплитов), "
        f"порядок user_id: порядок из файла, пользователей: {len(user_data)}"
    )

    # items() = порядок вставки ключей; не сортировать — иначе сплиты
    # отличаются от раннего варианта с тем же RANDOM_SEED
    for user_id, records in user_data.items():
        n = len(records)
        if n == 0:
            print(f"Пропуск user_id={user_id} (0 строк)")
            continue

        random.shuffle(records)

        # Как в исходной версии: 90% train, 10% test/val
        train_ratio = USER_RATIOS.get(str(user_id), USER_RATIOS["default"])
        split_idx = int(n * train_ratio)
        train_records = records[:split_idx]
        test_val_records = records[split_idx:]

        # --- train .jsonl (как раньше: тот же emoji, та же запись) ---
        train_path = os.path.join(OUTPUT_DIR, f"train_{user_id}.jsonl")
        with open(train_path, "w", encoding="utf-8") as f:
            for record in train_records:
                if "text" in record:
                    record["text"] = emoji.replace_emoji(
                        record["text"], replace=""
                    )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # --- val: те же сырые строки, что и для test.csv, в формате jsonl (как train) ---
        val_path = os.path.join(OUTPUT_DIR, f"val_{user_id}.jsonl")
        with open(val_path, "w", encoding="utf-8") as f:
            for record in test_val_records:
                r = dict(record)
                if "text" in r:
                    r["text"] = emoji.replace_emoji(r["text"], replace="")
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # --- test .csv: скользящее окно (как раньше), только по test_val ---
        test_rows = []
        for record in test_val_records:
            text = record.get("text", "")
            if text:
                text = emoji.replace_emoji(str(text), replace="")
            else:
                text = ""
            for match in WORD_REGEX.finditer(text):
                context = text[: match.start()]
                target = match.group(1).lower()
                test_rows.append(
                    {
                        "user_id": user_id,
                        "context": context,
                        "target": target,
                    }
                )

        test_path = os.path.join(OUTPUT_DIR, f"test_{user_id}.csv")
        if test_rows:
            pd.DataFrame(test_rows).to_csv(test_path, index=False, encoding="utf-8")
        else:
            pd.DataFrame(
                columns=["user_id", "context", "target"]
            ).to_csv(test_path, index=False, encoding="utf-8")
            print(f"  Внимание: user {user_id} — 0 пар в test CSV (пустой val)")

        print(
            f"  user {user_id}: n={n} | train {len(train_records)} | "
            f"val/test_raw {len(test_val_records)} | test пар {len(test_rows)}"
        )

    if len(user_data) == 0:
        warnings.warn("user_data пуст: проверьте INPUT_FILE", stacklevel=1)

    print(f"\nГотово! Файлы: {OUTPUT_DIR}\n  train_*.jsonl, val_*.jsonl, test_*.csv")


if __name__ == "__main__":
    process_datasets()
