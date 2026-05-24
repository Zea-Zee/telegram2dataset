import argparse
import json
import os
import random
import re
import warnings
from collections import defaultdict
from pathlib import Path

import emoji
import pandas as pd
from datasets import Dataset, DatasetDict
from tqdm.auto import tqdm
from transformers import AutoTokenizer

# --- НАСТРОЙКИ ПУТЕЙ ---
INPUT_FILE = r"C:\Diploma\stage_2\data\selected_users\combined.jsonl"
OUTPUT_DIR = r"C:\Diploma\stage_2\data\selected_users\hf_dataset"

# --- НАСТРОЙКИ РАЗБИЕНИЯ ---
RANDOM_SEED = 42

USER_RATIOS = {
    "kinochat": 0.98,
    "pikabu": 0.98,
    "butilka": 0.99,
    "deusops": 0.925,
    "default": 0.9,
}

TOKENIZER_NAME = "Qwen/Qwen3-0.6B-Base"
WORD_REGEX = re.compile(r"([a-zA-Zа-яА-ЯёЁ-]+)")


def _read_jsonl_user_groups(path: str) -> dict:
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

    random.seed(RANDOM_SEED)

    print(f"Загрузка токенизатора {TOKENIZER_NAME} для подсчета статистики...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    user_data = _read_jsonl_user_groups(INPUT_FILE)
    print(f"RANDOM_SEED={RANDOM_SEED}, пользователей: {len(user_data)}")

    stats = {}

    for user_id, records in tqdm(user_data.items(), desc="Processing users"):
        n = len(records)
        if n == 0:
            continue

        random.shuffle(records)

        train_ratio = USER_RATIOS.get(str(user_id), USER_RATIOS["default"])
        split_idx = int(n * train_ratio)

        train_records = records[:split_idx]
        test_val_records = records[split_idx:]

        # Очистка от эмодзи (как было в старом скрипте)
        for r in train_records:
            if "text" in r:
                r["text"] = emoji.replace_emoji(r["text"], replace="")
        for r in test_val_records:
            if "text" in r:
                r["text"] = emoji.replace_emoji(r["text"], replace="")

        # Создаем HuggingFace Dataset объекты
        train_ds = Dataset.from_list(train_records)
        val_ds = Dataset.from_list(test_val_records)

        # Упаковываем в DatasetDict
        dataset_dict = DatasetDict({
            "train": train_ds,
            "validation": val_ds
        })

        # Создаем папку для юзера (это будет config_name на HuggingFace)
        user_dir = Path(OUTPUT_DIR) / str(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)

        # Сохраняем в Parquet (HuggingFace Hub идеально понимает эту структуру)
        # Имена файлов должны быть data/train-00000-of-00001.parquet и т.д.
        data_dir = user_dir / "data"
        data_dir.mkdir(exist_ok=True)

        if len(train_ds) > 0:
            train_ds.to_parquet(data_dir / "train-00000-of-00001.parquet")
        if len(val_ds) > 0:
            val_ds.to_parquet(data_dir / "validation-00000-of-00001.parquet")

        # --- test .csv: скользящее окно ---
        test_rows = []
        for record in test_val_records:
            text = record.get("text", "")
            for match in WORD_REGEX.finditer(text):
                context = text[: match.start()]
                target = match.group(1).lower()
                test_rows.append({
                    "user_id": user_id,
                    "context": context,
                    "target": target,
                })

        test_path = user_dir / f"test_{user_id}.csv"
        if test_rows:
            pd.DataFrame(test_rows).to_csv(test_path, index=False, encoding="utf-8")
        else:
            pd.DataFrame(columns=["user_id", "context", "target"]).to_csv(test_path, index=False, encoding="utf-8")

        # --- Сбор статистики ---
        train_text = " ".join([r["text"] for r in train_records if "text" in r])
        val_text = " ".join([r["text"] for r in test_val_records if "text" in r])

        train_words = len(train_text.split())
        val_words = len(val_text.split())

        # Токенизация для статистики
        train_tokens = len(tokenizer.encode(train_text, add_special_tokens=False)) if train_text else 0
        val_tokens = len(tokenizer.encode(val_text, add_special_tokens=False)) if val_text else 0

        stats[user_id] = {
            "train_rows": len(train_records),
            "val_rows": len(test_val_records),
            "train_words": train_words,
            "val_words": val_words,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        }

    # Вывод красивой статистики
    print("\n" + "="*80)
    print(f"{'User ID':<15} | {'Train Rows':<10} | {'Val Rows':<10} | {'Train Words':<12} | {'Val Words':<10} | {'Train Tokens':<12} | {'Val Tokens':<10}")
    print("-" * 80)
    for uid, s in stats.items():
        print(f"{uid:<15} | {s['train_rows']:<10} | {s['val_rows']:<10} | {s['train_words']:<12} | {s['val_words']:<10} | {s['train_tokens']:<12} | {s['val_tokens']:<10}")
    print("="*80)

    print(f"\nГотово! Датасеты сохранены в {OUTPUT_DIR}")
    print("Структура папок готова для пуша на HuggingFace Hub.")
    print("Пример загрузки с Hub: dataset = load_dataset('твой_аккаунт/telegram-personal', name='user_id')")

if __name__ == "__main__":
    process_datasets()
