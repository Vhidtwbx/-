import os
import spacy
from spacy import displacy
from collections import Counter

print("Загрузка языковой модели SpaCy...")
nlp = spacy.load("ru_core_news_md")


MY_CUSTOM_WORDS = {
    # Отрицательные слова (всегда будут красными)
    "вмешательство": "NEGATIVE",
    "взятка": "NEGATIVE",
    "запрет": "NEGATIVE",
    "интрига": "NEGATIVE",
    "противостояние": "NEGATIVE",
    "переворот": "NEGATIVE",
    "отставка": "NEGATIVE",
    "уволить": "NEGATIVE",
    "возмущение": "NEGATIVE",
    "протест": "NEGATIVE",
    "конфликт": "NEGATIVE",
    "санкция": "NEGATIVE",
    "претензия": "NEGATIVE",
    "заговор": "NEGATIVE",

    # Нейтральные слова
    "готов": "NEUTRAL",
    "исполнительный": "NEUTRAL",
    "революция": "NEUTRAL",
    "лидер": "NEUTRAL",
    "руководитель": "NEUTRAL",
    "глава": "NEUTRAL",
    "президент": "NEUTRAL",
    "премьер": "NEUTRAL",
    "министр": "NEUTRAL",
    "атака": "NEUTRAL",
    "представитель": "NEUTRAL",
    "власть": "NEUTRAL",
    "пандемия": "NEUTRAL",
    "активность": "NEUTRAL",

"оценить": "NEUTRAL",
"заявить": "NEUTRAL",
"отметить": "NEUTRAL",
"комментировать": "NEUTRAL",
"говорить": "NEUTRAL",
"сообщить": "NEUTRAL",
"назвать": "NEUTRAL",
"выразить": "NEUTRAL",

"развитие": "POSITIVE",
"стабильность": "POSITIVE"
}

# Слова-усилители качества (берут тон от существительного, к которому относятся)
INTENSIFIERS = {
    "глубокий", "серьезный", "огромный", "большой", "полный", "крайний",
    "высокий", "острый", "прямой", "жесткий", "тотальный", "прямая"
}


def load_rusentilex_with_custom_filters(file_path):
    """Загрузка RuSentiLex с применением пользовательских фильтров"""
    sentiment_dict = {}
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Файл {file_path} не найден!")

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                parts = [p.strip() for p in line.split("\t")]

            if len(parts) >= 4:
                word_or_lemma = parts[0].lower()
                sentiment_type = parts[3].lower()

                if "positive" in sentiment_type:
                    sentiment_dict[word_or_lemma] = "POSITIVE"
                elif "negative" in sentiment_type:
                    sentiment_dict[word_or_lemma] = "NEGATIVE"

    # Наложение правил
    for word, target_sentiment in MY_CUSTOM_WORDS.items():
        if target_sentiment == "NEUTRAL":
            # Если слово объявлено нейтральным, полностью стирается из базы оценок
            if word in sentiment_dict:
                del sentiment_dict[word]
        else:
            # Иначе тональность перезаписывается
            sentiment_dict[word] = target_sentiment

    return sentiment_dict



rusentilex_db = load_rusentilex_with_custom_filters("rusentilex.txt")


def analyze_news_with_custom_logic(text):
    doc = nlp(text)

    detected_positives = []
    detected_negatives = []
    entities = []

    # Шаг 1: Первичная разметка базовых тональностей по очищенному словарю
    base_sentiments = {}
    for token in doc:
        if token.is_punct or token.is_space:
            continue
        lemma = token.lemma_.lower()
        word = token.text.lower()

        # учет ручных правок
        if lemma in rusentilex_db:
            base_sentiments[token.i] = rusentilex_db[lemma]
        elif word in rusentilex_db:
            base_sentiments[token.i] = rusentilex_db[word]

    # Основной синтаксический анализ контекста предложений
    for token in doc:
        if token.is_punct or token.is_space:
            continue

        lemma = token.lemma_.lower()
        sentiment = base_sentiments.get(token.i, None)
        display_word = token.text

        # Если слово принудительно объявлено нейтральным в блоке - оно пропускается программой
        if MY_CUSTOM_WORDS.get(lemma) == "NEUTRAL":
            continue

        # --- СИНТАКСИЧЕСКОЕ ПРАВИЛО ДЛЯ СЛОВ-УСИЛИТЕЛЕЙ
        if lemma in INTENSIFIERS:
            head_idx = token.head.i
            head_sentiment = base_sentiments.get(head_idx, None)

            if head_sentiment:
                # Прилагательное полностью копирует тональность существительного
                sentiment = head_sentiment
                display_word = f"{token.text} (согласовано с сущ. '{token.head.text}')"
            else:
                continue

        # Синтаксическое правило для слова санкция
        elif lemma == "санкция":
            head_lemma = token.head.lemma_.lower()
            if head_lemma in ["отмена", "отменить", "ослабление", "смягчение", "снять", "снятие", "прекратить"]:
                sentiment = "POSITIVE"
                display_word = f"{token.text} (контекст отмены)"
            else:
                sentiment = "NEGATIVE"
                display_word = f"{token.text} (новостной контекст)"

        # Синтаксическое правило
        elif sentiment == "POSITIVE":
            for child in token.children:
                if base_sentiments.get(child.i) == "NEGATIVE" or child.lemma_.lower() in ["плохой", "низкий",
                                                                                          "нулевой"]:
                    sentiment = "NEGATIVE"
                    display_word = f"{token.text} (в паре с негативным определением)"
                    break

        # Синтаксическое отрицание
        if sentiment:
            has_negation = any(child.lemma_.lower() in ["не", "нет", "ни"] for child in token.children)
            if not has_negation and token.dep_ in ["amod", "nmod"]:
                has_negation = any(child.lemma_.lower() in ["не", "нет", "ни"] for child in token.head.children)

            if has_negation:
                sentiment = "NEGATIVE" if sentiment == "POSITIVE" else "POSITIVE"
                display_word = f"{token.text} (контекст отрицания)"

            # Списки вывода
            if sentiment == "POSITIVE":
                detected_positives.append(display_word)
            elif sentiment == "NEGATIVE":
                detected_negatives.append(display_word)

            entities.append({
                "start": token.idx,
                "end": token.idx + len(token.text),
                "label": sentiment
            })

    # Расчет тональности текста
    pos_count = len(detected_positives)
    neg_count = len(detected_negatives)
    total = pos_count + neg_count

    score = (pos_count - neg_count) / total if total > 0 else 0.0
    overall = "POSITIVE" if score > 0.1 else ("NEGATIVE" if score < -0.1 else "MIXED/NEUTRAL")

    print("\n" + "=" * 60)
    print(f"АНАЛИЗ (ИТОГ: {overall} | Индекс: {score:.2f})")
    print("=" * 60)
    print(f"Положительные лексемы ({pos_count}):")
    if detected_positives:
        for w, c in Counter(detected_positives).items(): print(f"  - {w} ({c} раз(а))")
    else:
        print("  (не найдено)")

    print(f"\nОтрицательные лексемы ({neg_count}):")
    if detected_negatives:
        for w, c in Counter(detected_negatives).items(): print(f"  - {w} ({c} раз(а))")
    else:
        print("  (не найдено)")
    print("=" * 60 + "\n")

    entities = sorted(entities, key=lambda x: x['start'])
    visualization_data = [{"text": text, "ents": entities, "title": None}]
    colors = {"POSITIVE": "#7aecec", "NEGATIVE": "#ff9595"}

    html = displacy.render(visualization_data, style="ent", manual=True, options={"colors": colors})
    return f'<meta charset="utf-8">\n{html}'


# вставка текста
news_text = """"""

html_markup = analyze_news_with_custom_logic(news_text)

with open("rusentilex3_local_result.html", "w", encoding="utf-8") as f:
    f.write(html_markup)

print("Анализ завершен! Обновите файл в браузере.")
