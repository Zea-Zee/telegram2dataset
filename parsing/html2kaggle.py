import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

try:
    from bs4 import BeautifulSoup
    from tqdm.auto import tqdm
except ImportError:
    print("Пожалуйста, установите зависимости: pip install beautifulsoup4 tqdm")
    exit(1)


def natural_sort_key(path: Path) -> tuple:
    parts = re.split(r"(\d+)", path.name.lower())
    key = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part)
    return tuple(key)


def parse_datetime(raw: str) -> int:
    raw = raw.strip()
    raw = re.sub(r"\s+UTC[+-]\d{2}:\d{2}$", "", raw)
    raw = raw.replace(" UTC", "")
    for fmt in ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M"):
        try:
            dt = datetime.strptime(raw, fmt)
            return int(dt.timestamp())
        except ValueError:
            pass
    return 0


def extract_text(message_div) -> str:
    text_block = message_div.find(class_="text")
    if text_block is None:
        return ""
    text = text_block.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_sender(from_name) -> str:
    sender = from_name.get_text(" ", strip=True)
    sender = re.sub(r"\s+\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2}:\d{2}$", "", sender)
    sender = re.sub(r"\s+\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2}$", "", sender)
    return sender.strip()


def parse_telegram_html(html_path: Path, user_id_map: Dict[str, int]) -> List[Dict[str, Any]]:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    messages = []

    for message_div in soup.select("div.message.default, div.message.default.clearfix"):
        # Пропускаем пересланные сообщения, если нужно (в Kaggle они обычно есть, но без текста или с текстом)
        # Оставим как в оригинальном парсере: пропускаем forwarded
        if message_div.select_one(".forwarded") is not None or "forwarded" in message_div.get("class", []):
            continue

        from_name = message_div.find(class_="from_name")
        date_div = message_div.find(class_=re.compile(r"\bdate\b"))
        if from_name is None or date_div is None:
            continue

        sender = extract_sender(from_name)
        text = extract_text(message_div)
        if not sender or not text:
            continue

        title = date_div.get("title") or date_div.get_text(" ", strip=True)
        if not title:
            continue

        timestamp = parse_datetime(title)
        if timestamp == 0:
            continue
            
        # Извлекаем message_id из id атрибута (например, id="message1234")
        msg_id_attr = message_div.get("id", "")
        message_id = 0
        if msg_id_attr.startswith("message"):
            try:
                message_id = int(msg_id_attr.replace("message", ""))
            except ValueError:
                pass
                
        # Извлекаем reply_to
        reply_message_id = None
        reply_to_a = message_div.select_one("a.reply_to")
        if reply_to_a and reply_to_a.get("href"):
            href = reply_to_a.get("href")
            if "message" in href:
                try:
                    reply_message_id = int(href.split("message")[-1])
                except ValueError:
                    pass

        # Генерируем или получаем числовой user_id для имени
        if sender not in user_id_map:
            user_id_map[sender] = len(user_id_map) + 1
        user_id = user_id_map[sender]

        messages.append({
            "message_id": message_id,
            "date": timestamp,
            "reply_message_id": reply_message_id,
            "user_id": user_id,
            "from_name": sender, # Добавляем оригинальное имя для удобства
            "text": text
        })

    return messages


def main():
    parser = argparse.ArgumentParser(description="Convert Telegram HTML export to Kaggle JSON format")
    parser.add_argument("--input-dir", type=Path, required=True, help="Path to messages_folder containing .html files")
    parser.add_argument("--output-file", type=Path, required=True, help="Path to output .json file")
    args = parser.parse_args()

    input_dir = args.input_dir
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Ошибка: Папка {input_dir} не найдена.")
        return

    html_files = sorted(
        [f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() == ".html"],
        key=natural_sort_key
    )

    if not html_files:
        print(f"В папке {input_dir} не найдено .html файлов.")
        return

    print(f"Найдено {len(html_files)} HTML файлов. Начинаем парсинг...")
    
    all_messages = []
    user_id_map = {}
    
    for html_file in tqdm(html_files, desc="Parsing HTML"):
        messages = parse_telegram_html(html_file, user_id_map)
        all_messages.extend(messages)
        
    # Сортируем по времени на всякий случай
    all_messages.sort(key=lambda x: x["date"])
    
    # Сохраняем в JSON
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(all_messages, f, ensure_ascii=False, indent=2)
        
    print(f"\nГотово! Обработано {len(all_messages)} сообщений.")
    print(f"Уникальных пользователей: {len(user_id_map)}")
    print(f"Результат сохранен в {args.output_file}")


if __name__ == "__main__":
    main()
