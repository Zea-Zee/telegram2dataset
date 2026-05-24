from __future__ import annotations

import argparse
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup
from tqdm.auto import tqdm


INVALID_FILENAME_CHARS = r'<>:"/\|?*'


@dataclass
class Message:
    sender: str
    timestamp: datetime
    text: str


def sanitize_filename(name: str) -> str:
    cleaned = "".join("_" if ch in INVALID_FILENAME_CHARS else ch for ch in name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "unknown"


def natural_sort_key(path: Path) -> tuple:
    parts = re.split(r"(\d+)", path.name.lower())
    key: list[object] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part)
    return tuple(key)


def parse_datetime(raw: str) -> datetime:
    raw = raw.strip()
    raw = re.sub(r"\s+UTC[+-]\d{2}:\d{2}$", "", raw)
    raw = raw.replace(" UTC", "")
    for fmt in ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unsupported datetime format: {raw!r}")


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


def parse_telegram_html(html_path: Path) -> list[Message]:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    messages: list[Message] = []

    for message_div in soup.select("div.message.default, div.message.default.clearfix"):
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

        try:
            timestamp = parse_datetime(title)
        except ValueError:
            continue

        messages.append(Message(sender=sender, timestamp=timestamp, text=text))

    return messages


def collect_html_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            [path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() == ".html"],
            key=natural_sort_key,
        )
    raise FileNotFoundError(f"Input path not found: {input_path}")


def resolve_input_and_output(basedir: Path) -> tuple[Path, Path]:
    input_dir = basedir / "messages_folder"
    output_dir = basedir / "out_folder"
    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")
    return input_dir, output_dir


def build_user_corpus(messages: Iterable[Message]) -> dict[str, list[str]]:
    grouped: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
    for message in messages:
        grouped[message.sender].append((message.timestamp, message.text))

    result: dict[str, list[str]] = {}
    for sender, items in grouped.items():
        items.sort(key=lambda item: item[0])
        chunks: list[str] = []
        prev_time: datetime | None = None

        for timestamp, text in items:
            if prev_time is None:
                chunks.append(text)
            else:
                delta_minutes = int((timestamp - prev_time).total_seconds() // 60)
                if delta_minutes < 0:
                    delta_minutes = 0
                chunks.append(f"</{delta_minutes}m\\>{text}")
            prev_time = timestamp

        result[sender] = chunks

    return result


def write_user_files(messages: Iterable[Message], output_dir: Path, top_n: int | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    corpora = build_user_corpus(messages)

    sorted_senders = sorted(corpora.items(), key=lambda item: len(item[1]), reverse=True)
    if top_n is not None:
        sorted_senders = sorted_senders[:top_n]

    used_names: dict[str, int] = {}
    for rank, (sender, chunks) in enumerate(sorted_senders, start=1):
        base_name = sanitize_filename(sender)
        index = used_names.get(base_name, 0)
        used_names[base_name] = index + 1
        filename = base_name if index == 0 else f"{base_name}_{index}"
        filename = f"{rank}. {filename}"
        path = output_dir / f"{filename}.txt"
        path.write_text("\n".join(chunks), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse Telegram HTML export into per-user text files."
    )
    parser.add_argument(
        "basedir",
        type=Path,
        help="Base directory that contains messages_folder and will receive out_folder",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Number of top participants to save (e.g., 50). If not specified, saves all.",
    )
    args = parser.parse_args()

    chat_input, output_dir = resolve_input_and_output(args.basedir)
    html_files = collect_html_files(chat_input)
    messages: list[Message] = []
    for html_file in tqdm(html_files, desc="Parsing HTML files", unit="file"):
        messages.extend(parse_telegram_html(html_file))

    messages.sort(key=lambda message: message.timestamp)
    write_user_files(messages, output_dir, top_n=args.top_n)


if __name__ == "__main__":
    main()
