---
marp: true
title: Поиск похожих вопросов Stack Exchange
paginate: true
theme: default
---

# Поиск похожих вопросов Stack Exchange

**FAISS + NVIDIA Triton · MLOps итоговый проект**

Каталог 100 000 заголовков · exact search на CPU

**Липатова Дарья · Бирюк Алиса**

---

## Задача

- **Кто:** автор вопроса / модератор дубликатов
- **Запрос:** формулировка вопроса
- **Ответ:** 5 ближайших заголовков из каталога
- **ID:** один уникальный заголовок после дедупликации

Тема: *Stack Exchange Duplicates* (Hugging Face)

---

## Схема пайплайна

**Offline**

```
HF dataset → prepare_data (100k ID)
          → encode MiniLM L2
          → faiss.index + catalog.parquet
```

**Online**

```
запрос → клиент encode → Triton neighbors
      → FAISS top-5 → NEIGHBOR_IDS → тексты
```

Сервер не считает эмбеддинги — только ищет по готовому индексу.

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

## Runtime

```
Клиент ──FP32[384]──► Triton (neighbors)
                         │
                         ▼
                      FAISS index
                         │
                         ▼
Клиент ◄──INT64[5]── NEIGHBOR_IDS → catalog
```

wrong dim → HTTP 400, следующий запрос OK

---

## Воспроизводимость

- Pinned версии датасета / модели / Triton / зависимостей
- `make all`, bash + PowerShell, offline + Triton tests
- **pytest: 25 passed** на полном каталоге
