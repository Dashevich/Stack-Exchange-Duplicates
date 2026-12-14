---
marp: true
title: Поиск похожих вопросов Stack Exchange
paginate: true
theme: default
---

# Поиск похожих вопросов Stack Exchange

**FAISS + NVIDIA Triton · MLOps итоговый проект**

Каталог 100 000 заголовков · exact search на CPU

---

## Задача

- **Кто:** автор вопроса / модератор дубликатов
- **Запрос:** формулировка вопроса
- **Ответ:** 5 ближайших заголовков из каталога
- **ID:** один уникальный заголовок после дедупликации

Тема: *Stack Exchange Duplicates* (Hugging Face)

---

## Архитектура

```
текст → клиент: all-MiniLM-L6-v2 → EMBEDDING FP32[384]
        → Triton (Python backend, модель neighbors)
        → FAISS IndexFlatIP (100 000)
        → NEIGHBOR_IDS INT64[5] → catalog.parquet
```

Эмбеддинг на клиенте; сервер только ищет по готовому индексу.

---

## Данные и модель

| | |
|---|---|
| Датасет | `stackexchange-duplicates` @ `1c9657ae` |
| Каталог | 100 000, детерминированный отбор + ID |
| Модель | `all-MiniLM-L6-v2` @ `1110a243` |
| Предобработка | NFC, пробелы, mean pooling, L2 |
| Мера | косинус (= IP после нормировки) |

---

## Проверки

| Метрика | Значение |
|---|---|
| Известный объект → сам себя | **12 / 12** |
| Hit@5 · первые 10 | **0.80** |
| Hit@5 · single-expected (291) | **0.588** ← основная |
| Hit@5 · все 500 | **0.660** |

Ожидаемые ID записаны до поиска (разметка дубликатов SE).

---

## Пример

**Запрос:** How to share Mac audio over Skype with the microphone?

1. **45808** Skype with both system and microphone audio in El Capitan ✓  
2. 44777 skype has a problem with audio playback  
3. 81489 Send audio over input stream…  
4. 10833 Howto record audio output on my Mac?  
5. 74866 AirPods: Extremely poor mic quality on Mac  

---

## Воспроизводимость и итог

- Pinned версии датасета / модели / Triton / зависимостей
- `make all`, bash + PowerShell, offline + Triton tests
- **pytest: 25 passed** на полном каталоге

**Критерии курса: 10 / 10**
