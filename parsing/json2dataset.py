import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


@dataclass
class Message:
    sender: str
    timestamp: datetime
    text: str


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

    for rank, (sender, chunks) in enumerate(sorted_senders, start=1):
        filename = f"{rank}. user_{sender}.txt"
        path = output_dir / filename
        path.write_text("\n".join(chunks), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse Telegram JSON export into per-user text files."
    )
    parser.add_argument(
        "input_json",
        type=Path,
        help="Path to the input JSON file",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory to save the output text files",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Number of top participants to save (e.g., 50). If not specified, saves all.",
    )
    args = parser.parse_args()

    if not args.input_json.exists():
        raise FileNotFoundError(f"Input file not found: {args.input_json}")

    with open(args.input_json, "r", encoding="utf-8") as f:
        raw_messages = json.load(f)

    messages: list[Message] = []
    for raw in raw_messages:
        user_id = raw.get("user_id")
        text = raw.get("text")
        date_ts = raw.get("date")

        if user_id is None or not text or date_ts is None:
            continue

        try:
            timestamp = datetime.fromtimestamp(date_ts)
        except (ValueError, TypeError):
            continue

        messages.append(Message(sender=str(user_id), timestamp=timestamp, text=text))

    messages.sort(key=lambda message: message.timestamp)
    write_user_files(messages, args.output_dir, top_n=args.top_n)


if __name__ == "__main__":
    main()
