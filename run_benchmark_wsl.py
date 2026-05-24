import sys
import os
import pandas as pd

# Добавляем stage_2 в PYTHONPATH, чтобы импорты из code работали
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from code.evaluation.models.hf_backend import (
    HuggingFaceBeamSearchBackend,
    HuggingFaceBeamSearchBackendNoLeadingYery,
    HuggingFaceSamplingBackend,
    HuggingFaceSamplingBackendNoLeadingYery,
    HuggingFaceHybridSamplingBackend
)
from code.evaluation.core.evaluator import Evaluator

# --- НАСТРОЙКИ ---
# True: бэкенд с запретом первого токена на букву «ы»/«Ы»
USE_BACKEND_NO_LEADING_YERY = True

# Режим генерации: "beam_search", "sampling", "hybrid_sampling"
GENERATION_MODE = "sampling"
# GENERATION_MODE = "hybrid_sampling"

# --- НОВЫЕ ФИЧИ (Для экспериментов) ---
USE_CONTEXT_BOOST = False        # Идея 2: Повышать логиты слов из контекста
CONTEXT_BOOST_VALUE = 2.0

USE_DYNAMIC_TEMP = False         # Идея 3: Динамическая температура (уверен = 0.1, сомневается = 0.7)
DYN_TEMP_LOW = 0.1
DYN_TEMP_THRESHOLD = 2.0

REPETITION_PENALTY = 1.0         # Идея 5: Штраф за повторения (1.0 = выкл, >1.0 = вкл, например 1.2)

# Для hybrid_sampling (Идея 4):
FREQ_WORDS = ["и", "в", "не", "на", "я", "что", "с", "а"]
SLOTS_FOR_FREQ = 2               # Сколько слотов в топ-5 отдаем частотным словам

# MODEL_ID = "Qwen/Qwen3-0.6B-Base"
MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"
# MODEL_ID = "Qwen/Qwen3-4B-Base"
#
# Сценарий A — один адаптер (CPT с Hub, без персонального):
#   ADAPTER_ID = "qzeaq/Qwen3-0.6B-Base-telegram-qlora"
#   ADAPTER_REVISION = "big-dataset-0_33-epoch"
CPT_ADAPTER_ID = None
CPT_REVISION = None
# CPT_ADAPTER_ID = "qzeaq/Qwen3-0.6B-Base-telegram-qlora"
# CPT_REVISION = "big-dataset-0_33-epoch"
CPT_ADAPTER_ID = "qzeaq/Qwen3.5-0.8B-telegram-qlora"
CPT_REVISION = "2.8kk-samples-cpt"

ADAPTER_ID = None
ADAPTER_REVISION = None
ADAPTER_ID = 'qzeaq/telegram-personal-adapters'
# ADAPTER_REVISION = 'butilka-small-batches'
# ADAPTER_REVISION = 'butilka-one-epoch'
# ADAPTER_REVISION = 'deusops-small-batches'
# ADAPTER_REVISION = 'pikabu-small-batches'
ADAPTER_REVISION = 'deusops-one-epoch'
# ADAPTER_ID = "/home/kuzga/diploma_stage2/lora/lora_adapter_06b_personal/personal"
# ADAPTER_ID = "/home/kuzga/diploma_stage2/lora/lora_adapter_08b_CPT_and_personal_r4_many_epoch/personal"
#

# ADAPTER_ID = '/home/kuzga/diploma_stage2/lora/lora_adapter_08b_only_personal_r4_many_epoch'
# ADAPTER_REVISION = None
# CPT_ADAPTER_ID = None
# CPT_REVISION = None

# DEVICE = "auto"
# DEVICE = "cpu"
DEVICE = "cuda"
# DEVICE = "cpu"
# TEST_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/test_5.csv"
# TEST_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/test_butilka.csv"
TEST_CSV_PATH = '/home/kuzga/diploma_stage2/data/dataset_splits/train_val_data/selected_users/hf_dataset/deusops/test_deusops.csv'
# TEST_CSV_PATH = '/home/kuzga/diploma_stage2/data/dataset_splits/train_val_data/selected_users/hf_dataset/pikabu/test_pikabu.csv'


# OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_ban_first_letter_50beams_7tokens.csv"
# OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_summary_08b_CPT_ban_first_letter_50beams_7tokens.csv")
# OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_sampling_50_deusops.csv"
# OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_summary_08b_CPT_sampling_50_deusops.csv")
# OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_butilka.csv"
# OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_butilka.csv")
# OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_butilka_one_epoch.csv"
# OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_butilka_one_epoch.csv")
# OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_deusops.csv"
# OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_deusops.csv")
# OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_deusops_one_epoch.csv"
# OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_deusops_one_epoch.csv")
OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_deusops_one_epoch_.csv"
OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_deusops_one_epoch_.csv")
# OUTPUT_CSV_PATH = "/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_pikabu.csv"
# OUTPUT_SUMMARY_CSV_PATH = ("/home/kuzga/diploma_stage2/data/dataset_splits/results5_08b_CPT_personal_sampling_pikabu.csv")

def main():
    if GENERATION_MODE == "hybrid_sampling":
        backend_cls = HuggingFaceHybridSamplingBackend
    elif GENERATION_MODE == "sampling":
        backend_cls = (
            HuggingFaceSamplingBackendNoLeadingYery
            if USE_BACKEND_NO_LEADING_YERY
            else HuggingFaceSamplingBackend
        )
    else:
        backend_cls = (
            HuggingFaceBeamSearchBackendNoLeadingYery
            if USE_BACKEND_NO_LEADING_YERY
            else HuggingFaceBeamSearchBackend
        )

    print(f"Инициализация бекенда HuggingFace ({backend_cls.__name__})...")
    # 1. Создаем бекенд (он сам загрузит модель, токенизатор и адаптер)

    # Подготовим аргументы для бекенда
    backend_kwargs = dict(
        model_id=MODEL_ID,
        adapter_id=ADAPTER_ID,
        adapter_revision=ADAPTER_REVISION,
        cpt_adapter_id=CPT_ADAPTER_ID,
        cpt_revision=CPT_REVISION,
        max_context_tokens=256,
        max_new_tokens=6,
        device=DEVICE,
    )

    if GENERATION_MODE in ["sampling", "hybrid_sampling"]:
        backend_kwargs.update(dict(
            num_samples=20,
            temperature=0.7,
            top_k_sampling=50,
            top_p_sampling=0.9,
            use_context_boost=USE_CONTEXT_BOOST,
            context_boost_value=CONTEXT_BOOST_VALUE,
            use_dynamic_temp=USE_DYNAMIC_TEMP,
            dyn_temp_low=DYN_TEMP_LOW,
            dyn_temp_threshold=DYN_TEMP_THRESHOLD,
            repetition_penalty=REPETITION_PENALTY,
        ))
        if GENERATION_MODE == "hybrid_sampling":
            backend_kwargs.update(dict(
                freq_words=FREQ_WORDS,
                slots_for_freq=SLOTS_FOR_FREQ,
            ))
    else:
        backend_kwargs.update(dict(
            num_beams=30,
        ))

    backend = backend_cls(**backend_kwargs)

    print(f"Чтение тестового датасета: {TEST_CSV_PATH}")
    # 2. Читаем датасет
    df = pd.read_csv(TEST_CSV_PATH)

    # Для теста можно взять первые 100 строк
    # df = df.head(100)

    print("Инициализация Evaluator...")
    model_display = MODEL_ID
    if CPT_ADAPTER_ID:
        model_display = f"{model_display} + CPT {CPT_ADAPTER_ID}"
        if CPT_REVISION:
            model_display = f"{model_display} @ {CPT_REVISION}"
    if ADAPTER_ID:
        model_display = f"{model_display} + {ADAPTER_ID}"
    if ADAPTER_REVISION:
        model_display = f"{model_display} @ {ADAPTER_REVISION}"
    if USE_BACKEND_NO_LEADING_YERY:
        model_display = f"{model_display} | backend: no_leading_ыёйьъ"
    if GENERATION_MODE in ["sampling", "hybrid_sampling"]:
        model_display = f"{model_display} | mode: {GENERATION_MODE}"
        if USE_CONTEXT_BOOST: model_display += " | +ctx_boost"
        if USE_DYNAMIC_TEMP: model_display += " | +dyn_temp"
        if REPETITION_PENALTY > 1.0: model_display += f" | +rep_pen({REPETITION_PENALTY})"
    evaluator = Evaluator(
        backend=backend,
        display_every_n=10,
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
