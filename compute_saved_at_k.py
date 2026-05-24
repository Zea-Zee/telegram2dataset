#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Считает saved_hit@k и saved_fhit@k: сумма «сэкономленных букв» там, где цель
попала в топ-k (точно или по fuzzy).

Одна удачная подсказка длинного слова даёт больший вклад, чем несколько коротких.

Вклад строки = число букв в целевом (Unicode isalpha) или длина (--count chars).

  • saved_hit@k — как hit@k в evaluate: (pred or "").lower() == (target or "").lower().
  • saved_fhit@k — как fhit@k: is_fuzzy_hit(pred, (target or "").lower()) из fuzzy_metrics.

Строки с пустым target после strip пропускаются (нет цели).

Пример:
  python compute_saved_at_k.py C:\\Diploma\\android_keyboard_nwp_bench\\inference_results_yandex.csv
  python compute_saved_at_k.py results.csv --k 1,3,5,10
  python compute_saved_at_k.py results.csv --count chars
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import List, Sequence

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from code.evaluation.metrics.fuzzy_metrics import is_fuzzy_hit  # noqa: E402


def count_letters(s: str) -> int:
    return sum(1 for c in (s or "").strip() if c.isalpha())


def count_chars(s: str) -> int:
    return len((s or "").strip())


def detect_target_column(fieldnames: Sequence[str]) -> str:
    for name in ("target", "next-word", "next_word"):
        if name in fieldnames:
            return name
    raise ValueError(
        "Не найдена колонка целевого слова. Ожидается одна из: "
        "target, next-word, next_word. Заголовки: "
        + ", ".join(fieldnames)
    )


def pred_columns(fieldnames: Sequence[str]) -> List[str]:
    pat = re.compile(r"^pred_(\d+)$", re.I)
    cols = []
    for h in fieldnames:
        m = pat.match(h.strip())
        if m:
            cols.append((int(m.group(1)), h.strip()))
    cols.sort(key=lambda x: x[0])
    return [h for _, h in cols]


def row_exact_hit_in_top_k(
    row: dict,
    target_col: str,
    preds: List[str],
    k: int,
) -> bool:
    """Как calculate_metrics: target — (t or '').lower(); pred — (p or '').lower()."""
    t = (row.get(target_col, "") or "").lower()
    if not t:
        return False
    for h in preds[:k]:
        if (row.get(h, "") or "").lower() == t:
            return True
    return False


def row_fuzzy_hit_in_top_k(
    row: dict,
    target_col: str,
    preds: List[str],
    k: int,
) -> bool:
    """Как calculate_metrics: is_fuzzy_hit(pred, t), t = (target or '').lower()."""
    t = (row.get(target_col, "") or "").lower()
    if not t:
        return False
    for h in preds[:k]:
        if is_fuzzy_hit(row.get(h, "") or "", t):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="saved_hit@k и saved_fhit@k по CSV с target/next-word и pred_*"
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Путь к CSV (Yandex или wsl_evals)",
    )
    parser.add_argument(
        "--k",
        default="1,3,5",
        help="Список K через запятую (по умолчанию 1,3,5)",
    )
    parser.add_argument(
        "--count",
        choices=("letters", "chars"),
        default="letters",
        help="letters: только буквы (isalpha); chars: длина строки после strip",
    )
    args = parser.parse_args()
    count_fn = count_letters if args.count == "letters" else count_chars

    k_list = [int(x.strip()) for x in args.k.split(",") if x.strip()]
    if not k_list or any(x < 1 for x in k_list):
        print("--k должен содержать целые числа >= 1", file=sys.stderr)
        return 2

    path: Path = args.csv_path
    if not path.is_file():
        print(f"Файл не найден: {path}", file=sys.stderr)
        return 1

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            print("Пустой или битый CSV", file=sys.stderr)
            return 1
        fieldnames = list(reader.fieldnames)
        target_col = detect_target_column(fieldnames)
        preds = pred_columns(fieldnames)
        if not preds:
            print("Не найдены колонки pred_1, pred_2, ...", file=sys.stderr)
            return 1
        max_k_available = len(preds)
        rows = list(reader)

    n = len(rows)
    if n == 0:
        print("0 строк")
        return 0

    potential = sum(count_fn(row.get(target_col, "")) for row in rows)

    print(f"Файл: {path.resolve()}")
    print(f"Строк: {n}")
    print(f"Целевая колонка: {target_col}")
    print(f"Предсказания: {preds[0]} … {preds[-1]} (всего {len(preds)})")
    print(f"Подсчёт вклада: {args.count} (сумма по всем строкам = {potential})")
    print()

    for k in sorted(set(k_list)):
        if k > max_k_available:
            print(
                f"saved_hit@{k} / saved_fhit@{k}: пропуск — в CSV только pred_1..pred_{max_k_available}",
                flush=True,
            )
            continue

        total_hit = 0
        n_hit = 0
        total_fhit = 0
        n_fhit = 0
        for row in rows:
            tgt = (row.get(target_col, "") or "").strip()
            if not tgt:
                continue
            w = count_fn(row.get(target_col, ""))
            if row_exact_hit_in_top_k(row, target_col, preds, k):
                total_hit += w
                n_hit += 1
            if row_fuzzy_hit_in_top_k(row, target_col, preds, k):
                total_fhit += w
                n_fhit += 1

        rate_hit = (total_hit / potential) if potential > 0 else 0.0
        rate_fhit = (total_fhit / potential) if potential > 0 else 0.0
        mean_hit = total_hit / n if n > 0 else 0.0
        mean_fhit = total_fhit / n if n > 0 else 0.0
        print(
            f"saved_hit@{k}: {total_hit} (hits: {n_hit}/{n}, "
            f"saved/potential={rate_hit:.4f}, mean_saved/строка={mean_hit:.4f})"
        )
        print(
            f"saved_fhit@{k}: {total_fhit} (fhits: {n_fhit}/{n}, "
            f"saved/potential={rate_fhit:.4f}, mean_saved/строка={mean_fhit:.4f})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
