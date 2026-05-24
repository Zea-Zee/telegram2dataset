import json

def clean_json_text(input_file: str, output_file: str, text_to_remove: str) -> None:
    """
    Читает JSON файл, удаляет заданную подстроку из поля 'text'
    и сохраняет результат в новый файл.
    """
    # Читаем исходный файл
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Проходим по всем элементам (словарям) в списке
    for item in data:
        # Проверяем, что ключ 'text' существует и является строкой
        if 'text' in item and isinstance(item['text'], str):
            # Удаляем точное вхождение подстроки
            item['text'] = item['text'].replace(text_to_remove, '')

            # Опционально: можно добавить .strip() если нужно убрать
            # лишние пробелы или переносы строк по краям текста после удаления
            # item['text'] = item['text'].strip()

    # Сохраняем очищенные данные в новый файл
    with open(output_file, 'w', encoding='utf-8') as f:
        # ensure_ascii=False гарантирует, что русский текст не превратится в \uXXXX
        json.dump(data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    # Настройки
    INPUT_PATH = r'C:\Diploma\stage_2\biggest_json\butilka.json'          # Путь к исходному файлу
    OUTPUT_PATH = r'C:\Diploma\stage_2\biggest_json\butilka.json' # Путь для сохранения результата
    TARGET_STRING = 'Подписаться'

    clean_json_text(INPUT_PATH, OUTPUT_PATH, TARGET_STRING)
    print(f"Очистка завершена. Результат сохранен в {OUTPUT_PATH}")
