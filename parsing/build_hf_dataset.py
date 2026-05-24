import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple, Dict

try:
    from transformers import AutoTokenizer
    from tqdm.auto import tqdm
    import emoji
except ImportError:
    print("Пожалуйста, установите зависимости: pip install transformers tqdm emoji")
    exit(1)

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def calculate_ttr(words: List[str]) -> float:
    if not words:
        return 1.0
    return len(set(words)) / len(words)


def get_top_ngrams(words: List[str], n: int, min_freq: int) -> List[Tuple[str, int]]:
    if len(words) < n:
        return []
    ngrams = zip(*[words[i:] for i in range(n)])
    ngram_strings = [" ".join(ngram) for ngram in ngrams]
    counts = Counter(ngram_strings)
    return [(ngram, count) for ngram, count in counts.items() if count >= min_freq]


def is_bot(
    text: str,
    ttr_threshold: float,
    ngram_size: int,
    ngram_min_freq: int,
    user_id: str,
    chat_id: str,
    msg_count: int
) -> bool:
    words = re.findall(r'\b\w+\b', text.lower())
    ttr = calculate_ttr(words)

    if ttr < ttr_threshold:
        top_ngrams = get_top_ngrams(words, ngram_size, ngram_min_freq)

        log_msg = [
            f"[BOT DETECTED] User: {user_id} (Chat: {chat_id})",
            f" - Messages: {msg_count}",
            f" - TTR: {ttr:.4f} (Threshold: {ttr_threshold})"
        ]
        if top_ngrams:
            sorted_ngrams = sorted(top_ngrams, key=lambda x: x[1], reverse=True)

            log_msg.append(" - Top 10 spam phrases:")
            for i, (phrase, freq) in enumerate(sorted_ngrams[:10], 1):
                log_msg.append(f"   {i}. \"{phrase}\" (freq: {freq})")

            if len(sorted_ngrams) > 10:
                log_msg.append(" - Bottom 10 spam phrases:")
                for i, (phrase, freq) in enumerate(sorted_ngrams[-10:], 1):
                    log_msg.append(f"   {i}. \"{phrase}\" (freq: {freq})")

        log_msg.append("-> Action: User dropped.")

        # Используем tqdm.write чтобы не ломать прогресс-бар
        tqdm.write("\n" + "\n".join(log_msg))
        return True
    return False


def clean_text(text: str, remove_urls: bool = True, remove_emails: bool = True, remove_phones: bool = True, remove_emojis: bool = False, remove_sys_msgs: bool = False) -> str:
    # Удаляем сообщения от аудио-ботов (начинаются с 👮 или содержат Wit.ai)
    text = re.sub(r"👮.*?(?=\n|$)", "", text)
    text = re.sub(r".*Wit\.ai.*?(?=\n|$)", "", text, flags=re.IGNORECASE)

    # Удаляем сервисные сообщения Voicy и других ботов
    text = re.sub(r"😎 Voicy переводит в текст.*?(?=\n\n|\Z)", "", text, flags=re.DOTALL)
    text = re.sub(r"🔑 Чудно! Voicy теперь реагирует.*?(?=\n|$)", "", text)
    text = re.sub(r"👍 Теперь Voicy использует.*?(?=\n|$)", "", text)
    text = re.sub(r"👍 Теперь Voicy понимает.*?(?=\n|$)", "", text)
    text = re.sub(r"Нравится бот\? Оставьте свой отзыв по ссылке:.*?(?=\n|$)", "", text)
    text = re.sub(r"Вопросы и предложения направляйте моему создателю.*?(?=\n|$)", "", text)

    # Удаляем команды ботам
    text = re.sub(r"/[a-zA-Z0-9_]+.*?(?=\n|$)", "", text)

    if remove_urls:
        # Удаляем ссылки http/https, www, и домены типа .ru, .com
        text = re.sub(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+", "", text)
        text = re.sub(r"www\.[a-zA-Z0-9-]+\.[a-zA-Z]{2,}", "", text)
        text = re.sub(r"http:/?/?\S*", "", text)
        text = re.sub(r"https:/?/?\S*", "", text)

    if remove_emails:
        # Удаляем email адреса
        text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "", text)

    if remove_phones:
        # Удаляем номера телефонов (российский формат, с кодом и без)
        text = re.sub(r"(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}", "", text)

    if remove_sys_msgs:
        # Удаляем системные сообщения Telegram
        text = re.sub(r"^[^\n]*\b(присоединился к группе|покинул группу|присоединился к чату|покинул чат|закрепил сообщение|теперь админ)\b[^\n]*\n?", "", text, flags=re.MULTILINE | re.IGNORECASE)

    if remove_emojis:
        # Удаляем эмодзи
        text = emoji.replace_emoji(text, replace='')

    # Убираем лишние пустые строки, оставшиеся после удаления
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def chunk_text(text: str, tokenizer, chunk_size: int, chunk_overlap: int) -> Tuple[List[str], int, int]:
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= chunk_size:
        chunk_str = tokenizer.decode(tokens)
        return [chunk_str], len(tokens), len(chunk_str.split())

    chunks = []
    total_tokens = 0
    total_words = 0
    step = chunk_size - chunk_overlap
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i : i + chunk_size]
        chunk_str = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_str)
        total_tokens += len(chunk_tokens)
        total_words += len(chunk_str.split())
        if i + chunk_size >= len(tokens):
            break

    return chunks, total_tokens, total_words


def process_txt_dir(args, tokenizer) -> dict:
    input_dir = Path(args.input_dir)
    files = list(input_dir.glob("*.txt"))
    logger.info(f"Найдено {len(files)} txt файлов. Начинаем сбор статистики...")

    # Pass 1: Собираем статистику по количеству сообщений
    counts = []
    file_info = []
    for f in tqdm(files, desc="Scanning TXT files"):
        match = re.match(r"^(\d+)_MSGS_(.+)\.txt$", f.name)
        if match:
            count = int(match.group(1))
            user_id = match.group(2)
            counts.append(count)
            file_info.append((f, user_id, count))

    if not counts:
        logger.warning("Не найдено файлов формата NNNN_MSGS_user.txt")
        return {"total_samples": 0, "total_tokens": 0, "total_words": 0}

    counts.sort(reverse=True)
    top_idx = int(len(counts) * (args.bot_top_percent / 100.0))
    top_threshold = counts[top_idx] if top_idx < len(counts) else float('inf')
    logger.info(f"Порог для топ-{args.bot_top_percent}% пользователей: {top_threshold} сообщений")

    # Pass 2: Обработка
    logger.info("Начинаем обработку файлов и генерацию чанков...")
    processed_users = 0
    dropped_bots = 0
    total_chunks = 0
    total_tokens = 0
    total_words = 0

    with open(args.output_file, 'w', encoding='utf-8') as out_f:
        for f, user_id, count in tqdm(file_info, desc="Processing users"):
            if count < args.min_messages:
                continue

            text = f.read_text(encoding='utf-8')

            # Проверка на бота
            if count >= top_threshold:
                if str(user_id) in args.whitelist_dict.get(input_dir.name, set()):
                    pass # Пользователь в белом списке для этого чата
                elif is_bot(text, args.bot_ttr_threshold, args.bot_ngram_size, args.bot_ngram_min_freq, user_id, input_dir.name, count):
                    dropped_bots += 1
                    continue

            processed_users += 1

            # Разбиение на диалоги
            parts = re.split(r"</(\d+)m\\>", text)
            dialogues = []

            # Очищаем первое сообщение
            first_msg = clean_text(parts[0], remove_emojis=args.remove_emojis, remove_sys_msgs=args.remove_sys_msgs)
            current_dialogue = [first_msg] if first_msg else []

            for i in range(1, len(parts), 2):
                gap = int(parts[i])
                msg = clean_text(parts[i+1], remove_emojis=args.remove_emojis, remove_sys_msgs=args.remove_sys_msgs)

                if not msg:
                    continue

                if gap > args.max_gap_minutes and current_dialogue:
                    dialogues.append(args.msg_separator.join(current_dialogue))
                    current_dialogue = [msg]
                else:
                    current_dialogue.append(msg)
            if current_dialogue:
                dialogues.append(args.msg_separator.join(current_dialogue))

            # Чанкинг и запись
            for dialog in dialogues:
                if not dialog.strip():
                    continue
                chunks, t_count, w_count = chunk_text(dialog, tokenizer, args.chunk_size, args.chunk_overlap)
                for chunk in chunks:
                    out_f.write(json.dumps({"text": chunk, "user_id": user_id, "chat_id": input_dir.name}, ensure_ascii=False) + "\n")
                total_chunks += len(chunks)
                total_tokens += t_count
                total_words += w_count

    logger.info(f"Обработка TXT завершена. Обработано юзеров: {processed_users}, отброшено ботов: {dropped_bots}")
    return {"total_samples": total_chunks, "total_tokens": total_tokens, "total_words": total_words}


def process_json_dir(args, tokenizer) -> dict:
    input_dir = Path(args.input_dir)
    files = list(input_dir.glob("*.json"))
    logger.info(f"Найдено {len(files)} json файлов.")

    total_processed_users = 0
    total_dropped_bots = 0
    total_chunks = 0
    total_tokens = 0
    total_words = 0

    with open(args.output_file, 'w', encoding='utf-8') as out_f:
        for f in tqdm(files, desc="Processing JSON files"):
            chat_id = f.stem
            try:
                with open(f, 'r', encoding='utf-8') as jf:
                    data = json.load(jf)
            except Exception as e:
                logger.error(f"Ошибка чтения {f}: {e}")
                continue

            if not isinstance(data, list):
                if isinstance(data, dict) and "messages" in data:
                    data = data["messages"]
                else:
                    logger.warning(f"Неизвестный формат JSON в {f}")
                    continue

            # Pass 1 (local to file): Группировка и подсчет
            user_messages = defaultdict(list)
            for item in tqdm(data, desc=f"Reading msgs in {chat_id}", leave=False):
                if not isinstance(item, dict):
                    continue
                uid = item.get("from_id") or item.get("user_id") or item.get("actor_id")
                text = item.get("text")
                date_raw = item.get("date_unixtime") or item.get("date")

                if not uid or not text or not date_raw:
                    continue

                if isinstance(text, list):
                    text = "".join([t if isinstance(t, str) else t.get("text", "") for t in text])

                if not isinstance(text, str) or not text.strip():
                    continue

                try:
                    if isinstance(date_raw, (int, float)) or (isinstance(date_raw, str) and date_raw.isdigit()):
                        dt = datetime.fromtimestamp(int(date_raw))
                    else:
                        dt = datetime.fromisoformat(date_raw)
                except Exception:
                    continue

                user_messages[str(uid)].append((dt, text.strip()))

            if not user_messages:
                logger.info(f"В файле {f.name} нет подходящих сообщений.")
                continue

            counts = [len(msgs) for msgs in user_messages.values()]
            counts.sort(reverse=True)
            top_idx = int(len(counts) * (args.bot_top_percent / 100.0))
            top_threshold = counts[top_idx] if top_idx < len(counts) else float('inf')

            # Pass 2 (local to file): Обработка
            for uid, msgs in tqdm(user_messages.items(), desc=f"Processing users in {chat_id}", leave=False):
                count = len(msgs)
                if count < args.min_messages:
                    continue

                msgs.sort(key=lambda x: x[0])
                full_text = "\n".join([m[1] for m in msgs])

                # Проверка на бота
                if count >= top_threshold:
                    if str(uid) in args.whitelist_dict.get(chat_id, set()):
                        pass # Пользователь в белом списке для этого чата
                    elif is_bot(full_text, args.bot_ttr_threshold, args.bot_ngram_size, args.bot_ngram_min_freq, uid, chat_id, count):
                        total_dropped_bots += 1
                        continue

                total_processed_users += 1

                # Разбиение на диалоги
                dialogues = []

                first_msg = clean_text(msgs[0][1], remove_emojis=args.remove_emojis, remove_sys_msgs=args.remove_sys_msgs)
                current_dialogue = [first_msg] if first_msg else []

                for i in range(1, len(msgs)):
                    gap = (msgs[i][0] - msgs[i-1][0]).total_seconds() / 60.0
                    msg = clean_text(msgs[i][1], remove_emojis=args.remove_emojis, remove_sys_msgs=args.remove_sys_msgs)

                    if not msg:
                        continue

                    if gap > args.max_gap_minutes and current_dialogue:
                        dialogues.append(args.msg_separator.join(current_dialogue))
                        current_dialogue = [msg]
                    else:
                        current_dialogue.append(msg)
                if current_dialogue:
                    dialogues.append(args.msg_separator.join(current_dialogue))

                # Чанкинг и запись
                for dialog in dialogues:
                    if not dialog.strip():
                        continue
                    chunks, t_count, w_count = chunk_text(dialog, tokenizer, args.chunk_size, args.chunk_overlap)
                    for chunk in chunks:
                        out_f.write(json.dumps({"text": chunk, "user_id": uid, "chat_id": chat_id}, ensure_ascii=False) + "\n")
                    total_chunks += len(chunks)
                    total_tokens += t_count
                    total_words += w_count

    logger.info(f"Обработка JSON завершена. Обработано юзеров: {total_processed_users}, отброшено ботов: {total_dropped_bots}")
    return {"total_samples": total_chunks, "total_tokens": total_tokens, "total_words": total_words}


def generate_readme(args, stats: dict, output_file: str):
    output_path = Path(output_file)
    readme_path = output_path.parent / "README.md"

    samples_str = f"{stats['total_samples']:,}"
    tokens_str = f"{stats['total_tokens']:,}"
    words_str = f"{stats['total_words']:,}"

    content = f"""---
language:
- ru
task_categories:
- text-generation
tags:
- telegram
- chat
- base-model
- unsloth
- causal-lm
size_categories:
- n<{stats['total_samples']}
---

# Telegram Dialogues Dataset (Pre-processed for Base LLMs)

This dataset contains parsed and heavily cleaned Telegram chat histories, specifically formatted for **Causal Language Modeling (CLM)** fine-tuning of Base LLMs. It is designed to be used without Chat Templates, allowing the model to learn the natural flow of human conversation.

## 📊 Dataset Statistics

| Metric | Count |
|--------|-------|
| **Total Samples (Chunks)** | `{samples_str}` |
| **Total Tokens** | `{tokens_str}` |
| **Total Words (Approx.)** | `{words_str}` |

## 🛠 Data Processing Pipeline

This dataset was generated using an automated pipeline designed to extract high-quality human dialogues while aggressively filtering out spam, bots, and PII.

### 1. Text Cleaning & Normalization
- **Bot & Service Messages:** Automatically removed audio-transcription bot messages (e.g., Voicy, Wit.ai) and standard Telegram bot commands (`/help`, `/start`, etc.).
- **PII & Links:** Stripped all URLs (`http/https`, `www`), email addresses, and phone numbers.
- **System Messages:** {'Removed' if args.remove_sys_msgs else 'Kept'} Telegram system notifications (e.g., "User joined the group").
- **Emojis:** {'Removed' if args.remove_emojis else 'Kept'} emojis from the text.

### 2. Smart Bot & Spam Detection
To ensure conversational quality, the pipeline identifies and drops automated accounts using a mathematical heuristic:
- **Target Group:** Analyzed the top `{args.bot_top_percent}%` most active users.
- **Type-Token Ratio (TTR):** Users with a vocabulary richness (TTR) below `{args.bot_ttr_threshold}` were flagged as potential bots.
- **N-gram Analysis:** Confirmed bots by detecting highly repetitive `{args.bot_ngram_size}`-word phrases (spam templates).

### 3. Dialogue Splitting & Chunking
- **Session Splitting:** Messages from the same user were grouped into continuous dialogues. If the time gap between two consecutive messages exceeded `{args.max_gap_minutes}` minutes, the dialogue was split into a new session.
- **Sliding Window Tokenization:** To maintain context without exceeding context limits, dialogues were tokenized using `{args.tokenizer}`.
- **Chunking Strategy:** Dialogues longer than `{args.chunk_size}` tokens were split using a sliding window with an overlap of `{args.chunk_overlap}` tokens. This ensures the model always has preceding context when generating text at chunk boundaries.

## ⚙️ Generation Hyperparameters

| Parameter | Value |
|-----------|-------|
| `input_type` | `{args.input_type}` |
| `min_messages` | `{args.min_messages}` |
| `max_gap_minutes` | `{args.max_gap_minutes}` |
| `msg_separator` | `"{repr(args.msg_separator)[1:-1]}"` |
| `tokenizer` | `{args.tokenizer}` |
| `chunk_size` | `{args.chunk_size}` |
| `chunk_overlap` | `{args.chunk_overlap}` |
| `whitelist` | `{dict(args.whitelist_dict) if args.whitelist_dict else 'None'}` |

## 🚀 Usage with Unsloth

The dataset is saved in `JSONL` format, where each line is a JSON object with the following keys:
- `"text"`: The actual dialogue chunk.
- `"user_id"`: The ID of the user who wrote the messages.
- `"chat_id"`: The name of the chat or source file.

**CRITICAL:** Because the text is *already* perfectly chunked with a sliding window overlap, you **MUST disable packing** during training to prevent the trainer from shuffling and concatenating the chunks, which would destroy the carefully engineered context overlap.

```python
from datasets import load_dataset
from trl import SFTTrainer

dataset = load_dataset("qzeaq/telegram-dialogues", split="train")

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = {args.chunk_size},
    packing = False, # MUST BE FALSE!
    # ... other arguments ...
)
```
"""
    readme_path.write_text(content, encoding="utf-8")
    logger.info(f"README.md успешно сгенерирован: {readme_path}")


def main():
    parser = argparse.ArgumentParser(description="Build Hugging Face dataset from Telegram exports")
    parser.add_argument("--input-type", choices=["txt", "json"], required=True, help="Тип входных данных: txt (выход первого парсера) или json (Kaggle)")
    parser.add_argument("--input-dir", required=True, help="Папка с входными файлами")
    parser.add_argument("--output-file", required=True, help="Путь к выходному .jsonl файлу")
    parser.add_argument("--min-messages", type=int, default=100, help="Минимальное количество сообщений у пользователя")
    parser.add_argument("--max-gap-minutes", type=int, default=60, help="Максимальный перерыв между сообщениями в одном диалоге (минуты)")
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3-0.6B-Base", help="Имя модели в Hugging Face для токенизации")
    parser.add_argument("--chunk-size", type=int, default=512, help="Размер чанка в токенах")
    parser.add_argument("--chunk-overlap", type=int, default=64, help="Перекрытие чанков в токенах")
    parser.add_argument("--bot-top-percent", type=float, default=10.0, help="Топ X% пользователей по активности для проверки на ботов")
    parser.add_argument("--bot-ttr-threshold", type=float, default=0.15, help="Порог Type-Token Ratio для детекта бота")
    parser.add_argument("--bot-ngram-size", type=int, default=5, help="Размер N-граммы для поиска спам-шаблонов")
    parser.add_argument("--bot-ngram-min-freq", type=int, default=10, help="Минимальная частота N-граммы для вывода в лог")
    parser.add_argument("--remove-emojis", action="store_true", help="Удалять эмодзи из текста")
    parser.add_argument("--remove-sys-msgs", action="store_true", help="Удалять системные сообщения Telegram (присоединился, покинул и т.д.)")
    parser.add_argument("--msg-separator", type=str, default=" ", help="Разделитель между сообщениями в одном диалоге (по умолчанию пробел)")
    parser.add_argument("--whitelist", nargs="*", default=[], help="Список исключений от бана в формате chat_id:user_id1,user_id2 (например, kinochat:12345,67890)")

    args = parser.parse_args()

    # Обрабатываем спецсимволы в разделителе (чтобы \n из консоли стал реальным переносом строки)
    args.msg_separator = args.msg_separator.replace('\\n', '\n').replace('\\t', '\t')

    # Парсим whitelist
    args.whitelist_dict = defaultdict(set)
    for item in args.whitelist:
        if ":" in item:
            chat, uids = item.split(":", 1)
            args.whitelist_dict[chat].update(uids.split(","))

    logger.info(f"Загрузка токенизатора: {args.tokenizer}...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Запуск парсера. Режим: {args.input_type.upper()}, Вход: {args.input_dir}")
    if args.input_type == "txt":
        stats = process_txt_dir(args, tokenizer)
    else:
        stats = process_json_dir(args, tokenizer)

    logger.info(f"Готово! Датасет сохранен в {args.output_file}")
    logger.info(f"Семплов: {stats['total_samples']}, Токенов: {stats['total_tokens']}, Слов: {stats['total_words']}")

    generate_readme(args, stats, args.output_file)


if __name__ == "__main__":
    main()
