import sys
import os
import pandas as pd

# Добавляем stage_2 в PYTHONPATH, чтобы импорты из code работали
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from code.evaluation.models.hf_backend import (
    HuggingFaceBeamSearchBackend,
    HuggingFaceBeamSearchBackendNoLeadingYery,
)
from code.evaluation.core.evaluator import Evaluator

# --- НАСТРОЙКИ ---
USE_BACKEND_NO_LEADING_YERY = False
MODEL_ID = "Qwen/Qwen3-0.6B-Base"
# ADAPTER_ID = "qzeaq/Qwen3.5-0.8B-telegram-qlora"  # Замени на None, если хочешь тестировать базовую модель
# ADAPTER_ID = None
ADAPTER_ID = r"C:\Diploma\stage_2\lora\adapters\lora_adapter_06b_many_epoch_rank8"
# Устройство: "auto" (CUDA при наличии, иначе CPU), "cpu", "cuda", "cuda:0", "cuda:1", ...
# DEVICE = "auto"
# DEVICE = "cpu"
DEVICE = "cuda"
TEST_CSV_PATH = r"C:\Diploma\stage_2\lora\data\dataset_splits\test_5.csv"
OUTPUT_CSV_PATH = r"C:\Diploma\stage_2\lora\data\dataset_splits\results_5.csv"
# Одна строка: модель + агрегированные метрики на текущий момент
OUTPUT_SUMMARY_CSV_PATH = (
    r"C:\Diploma\stage_2\lora\data\dataset_splits\results_5_summary.csv"
)

def main():
    backend_cls = (
        HuggingFaceBeamSearchBackendNoLeadingYery
        if USE_BACKEND_NO_LEADING_YERY
        else HuggingFaceBeamSearchBackend
    )
    print(f"Инициализация бекенда HuggingFace ({backend_cls.__name__})...")
    backend = backend_cls(
        model_id=MODEL_ID,
        adapter_id=ADAPTER_ID,
        max_context_tokens=256,
        num_beams=30,
        max_new_tokens=6,
        device=DEVICE,
    )

    print(f"Чтение тестового датасета: {TEST_CSV_PATH}")
    # 2. Читаем датасет
    df = pd.read_csv(TEST_CSV_PATH)

    # Для теста можно взять первые 100 строк
    # df = df.head(100)

    print("Инициализация Evaluator...")
    model_display = MODEL_ID
    if ADAPTER_ID:
        model_display = f"{MODEL_ID} + {ADAPTER_ID}"
    if USE_BACKEND_NO_LEADING_YERY:
        model_display = f"{model_display} | backend: no_leading_ыёйьъ"
    evaluator = Evaluator(
        backend=backend,
        display_every_n=1,
        clear_on_refresh=True,
        use_tqdm=True,
        model_id=MODEL_ID,
        adapter_id=ADAPTER_ID,
        model_display_name=model_display,
    )

    print("Запуск бенчмарка...")
    results_df = evaluator.evaluate_dataframe(
        df,
        output_csv_path=OUTPUT_CSV_PATH,
        summary_csv_path=OUTPUT_SUMMARY_CSV_PATH,
    )

    print(
        f"\nОценка завершена!\n  примеры: {OUTPUT_CSV_PATH}\n"
        f"  сводка:  {OUTPUT_SUMMARY_CSV_PATH}"
    )

if __name__ == "__main__":
    main()
