# Поиск похожих вопросов Stack Exchange: FAISS + NVIDIA Triton

**Авторы:** Липатова Дарья, Бирюк Алиса

Сервис находит в каталоге из **100 000 заголовков вопросов Stack Exchange** пять самых похожих
на заданный. Пользователь — человек, который собирается задать вопрос на Stack Exchange (или
модератор, закрывающий дубликаты): он приходит с формулировкой своего вопроса и хочет увидеть
уже существующие вопросы о том же, чтобы не плодить дубликат. **Один ID = один уникальный
заголовок вопроса** (после дедупликации, см. ниже).

```
текст ──► клиент: all-MiniLM-L6-v2 ──► EMBEDDING FP32[384] ──HTTP──► Triton (Python backend)
                                                                      FAISS IndexFlatIP, 100 000
             catalog.parquet ◄── NEIGHBOR_IDS INT64[5] ◄─────────────┘
```

## Презентация и доклад

| Файл | Содержание |
|---|---|
| [`docs/presentation.html`](docs/presentation.html) | слайды (открыть в браузере) |
| [`docs/presentation.md`](docs/presentation.md) | Marp-исходник слайдов |
| [`docs/doklad.md`](docs/doklad.md) | текст устного доклада (~4–5 мин) |
| [`docs/description.md`](docs/description.md) | краткое описание проекта |

**Авторы:** Липатова Дарья, Бирюк Алиса.

## Состав репозитория

| Путь | Что это |
|---|---|
| `simsearch/config.py` | версии датасета и модели, пути — всё, от чего зависит воспроизводимость |
| `simsearch/encoder.py` | предобработка и кодирование (общая для сборки индекса и клиента) |
| `scripts/prepare_data.py` | детерминированный отбор 100 000 заголовков и присвоение ID, отбор запросов для проверки 2 |
| `scripts/build_index.py` | эмбеддинги партиями + FAISS-индекс + манифест с контрольными суммами |
| `scripts/select_self_test.py` | отбор объектов для проверки 1 и анализ дублей |
| `scripts/verify_artifacts.py` | сверка file-sha256 и content-digest каталога с манифестами |
| `scripts/download_artifacts.py` / `pack_artifacts.py` | скачать готовый tar.gz или упаковать индекс для Release |
| `model_repository/neighbors/` | единственная модель Triton: `config.pbtxt` + `1/model.py` (Python backend) |
| `docker/Dockerfile`, `docker-compose.yml` | образ `tritonserver:26.11-py3` + `faiss-cpu` |
| `Makefile` | обёртка: `make data index verify up test evaluate` или `make offline` |
| `simsearch/client.py` | клиент (CLI): текст → вектор → Triton → ID → тексты |
| `tests/test_search.py` | pytest + Triton: обе проверки, контракт, wrong-dim, сверка с локальным FAISS |
| `tests/test_offline.py` | pytest без Docker: схема данных, манифесты, preprocess |
| `scripts/evaluate.py` | отчёт `reports/eval_report.md` по обеим проверкам |
| `data/eval_queries.jsonl` | 500 запросов с заранее записанными ожидаемыми ID и `reason` |
| `data/eval_reason_overrides.json` | индивидуальные пояснения к ожидаемым ID (первые 20 запросов) |
| `data/self_test_ids.json` | 12 объектов для проверки 1 и статистика дублей |
| `artifacts/expected_checksums.json` | **эталонные** sha256 каталога и индекса; сборка его не перезаписывает |
| `artifacts/selection.json`, `artifacts/faiss.manifest.json` | описание последнего отбора и последней сборки (пишут `prepare_data.py` / `build_index.py`) |

Большие артефакты (`artifacts/catalog.parquet` 8 МБ, `artifacts/faiss.index` 147 МиБ) в git не
лежат: их можно **собрать** (~10 мин на CPU) или **скачать** готовый tar.gz (см. ниже). Эталонные
контрольные суммы — в `artifacts/expected_checksums.json`.

## Данные

* Источник: [`sentence-transformers/stackexchange-duplicates`](https://huggingface.co/datasets/sentence-transformers/stackexchange-duplicates),
  подмножество `title-title-pair`, ревизия **`1c9657aec12d9e101667bb9593efcc623c4a68ff`**
  (304 525 пар заголовков, помеченных на Stack Exchange как дубликаты).
* Правило отбора (`scripts/prepare_data.py`, без случайности и без зависимости от порядка строк):
  1. каждый заголовок: Unicode NFC, схлопывание пробелов, `strip`;
  2. ключ дедупликации: `casefold` + все не буквенно-цифровые символы → пробел. Заголовки с одинаковым
     ключом (различие только в регистре/пунктуации) — один объект; отображаемый текст —
     лексикографически минимальный вариант. Итого **452 454** уникальных заголовка;
  3. пары упорядочиваются по `sha256(ключ1 \t ключ2)`; первые 500 непересекающихся пар
     откладываются для проверки 2: `title2` — запрос (**в каталог не попадает**), `title1` — обязательно в каталоге;
  4. остальные ключи (кроме запросов) сортируются по `sha256(ключ)`, каталог дополняется до 100 000;
  5. **ID = позиция в каталоге, отсортированном по `sha256(ключ)`**: 0…99 999.
* Повторный запуск даёт тот же каталог. Две разные контрольные суммы (не путать), обе в
  `artifacts/expected_checksums.json`:
  * `catalog_content_sha256` — digest строк `id\ttext`: `a0425b70…64053`
    (то же значение пишет `prepare_data.py` в `selection.json`);
  * `catalog_file_sha256` — sha256 файла `catalog.parquet`: `4a36c12d…53e7`.

## Модель, предобработка, мера близости

* Модель: [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
  ревизия **`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`**, без дообучения.
* Предобработка: NFC + схлопывание пробелов (`simsearch/encoder.py::preprocess`), далее штатный
  токенизатор модели (lowercase, WordPiece, `max_seq_length=256`), mean pooling, **L2-нормировка**.
* Размерность вектора: **384**, тип FP32.
* Мера близости: **косинусная**. Векторы каталога и запроса нормированы к длине 1, поэтому
  косинус равен скалярному произведению, и используется точный `faiss.IndexFlatIP` (полный
  перебор, без приближений), обёрнутый в `IndexIDMap2` с явными ID. Модель обучалась с
  косинусной целевой функцией, поэтому эта мера для неё естественна; длина вектора у
  sentence-эмбеддингов смысла не несёт.

## Запуск

Требуется: Python 3.12, Docker (Linux-контейнеры), ~35 ГБ свободного места (образ Triton ≈ 27 ГБ).
GPU не нужен. Ниже — bash; блок PowerShell — сразу после него. Либо одной командой: `make all`
(после установки зависимостей). Офлайн без Docker: `make offline` / `pytest -v tests/test_offline.py`.

### bash

```bash
# 1. Окружение (версии зафиксированы в requirements.txt)
python -m venv .venv            # или: uv venv -p 3.12 .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2–3. Данные и индекс — либо сборка, либо скачивание готового архива
python scripts/prepare_data.py
python scripts/build_index.py
# альтернатива шагам 2–3, если выложен Release:
#   export SIMSEARCH_ARTIFACTS_URL='https://…/simsearch-artifacts.tar.gz'
#   python scripts/download_artifacts.py
python scripts/verify_artifacts.py      # file-sha256 + content-digest каталога

# 4. Triton (образ собирается один раз: nvcr.io/nvidia/tritonserver:26.11-py3 + faiss-cpu)
docker compose up -d --build
# если 26.11 не тянется (сеть/место): уже скачанный 25.08 —
#   docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
docker compose logs triton | grep -E "neighbors|READY"   # ntotal=100000 … READY

# 5. Тесты и отчёт по обеим проверкам
python -m pytest -v
python scripts/evaluate.py               # -> reports/eval_report.md, reports/summary.json

# Клиент вручную
python -m simsearch.client "How do I undo the last git commit?"
python -m simsearch.client --id 417 --raw
python -m simsearch.client --bad-dim
```

### PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/prepare_data.py
python scripts/build_index.py
python scripts/verify_artifacts.py

docker compose up -d --build
docker compose logs triton | Select-String "neighbors"

python -m pytest -v
python scripts/evaluate.py
python -m simsearch.client "How do I undo the last git commit?"
```

### Готовый индекс (опционально)

Чтобы не ждать кодирование 100 000 текстов у проверяющего:

```bash
python scripts/pack_artifacts.py   # → artifacts/simsearch-artifacts.tar.gz (~150 МБ)
# выложите архив в GitHub Release / HF и пропишите URL:
#   export SIMSEARCH_ARTIFACTS_URL='…'
#   # или ARTIFACTS_ARCHIVE_URL в simsearch/config.py
python scripts/download_artifacts.py
```

`verify_artifacts.py` сверяет файлы с **эталоном** `artifacts/expected_checksums.json`: sha256
`catalog.parquet` и `faiss.index` и content-digest каталога. Эталон не пишет ни
`prepare_data.py`, ни `build_index.py` (они обновляют только `selection.json` и
`faiss.manifest.json` — описание последней сборки), поэтому `make all` (`data index verify`)
действительно ловит расхождение пересобранных артефактов с зафиксированными. Дополнительно
проверяется, что манифест и `selection.json` описывают именно файлы на диске.
**Content-digest каталога** должен совпадать всегда. **File-sha256 индекса** может отличаться
на другой CPU/OS при тех же соседях (эмбеддинги FP32): тогда используйте
`python scripts/verify_artifacts.py --allow-index-mismatch` и обязательно прогоните
`test_triton_matches_local_faiss` / проверку 1. Эталон меняется только осознанно:
`python scripts/verify_artifacts.py --update-expected`.

`data/self_test_ids.json` закоммичен; пересобрать: `python scripts/select_self_test.py`.

Перезапуск сервера (`docker compose restart triton`) читает готовый `artifacts/faiss.index`
(загрузка ≈1 с), эмбеддинги не пересчитываются: в образе нет ни модели, ни torch.

### Версии

| Компонент | Версия |
|---|---|
| Triton | образ `nvcr.io/nvidia/tritonserver:26.11-py3` (Triton 2.75.0, Python 3.12.3 внутри) + `faiss-cpu==1.16.1`, `numpy==2.5.5` |
| Клиент / сборка | Python 3.12.7, torch 2.15.0+cpu, sentence-transformers 6.3.0, transformers 5.27.0, faiss-cpu 1.16.1, numpy 2.5.5, pandas 3.1.2, tritonclient 2.75.0 |
| Модель | all-MiniLM-L6-v2 @ `1110a243` |
| Датасет | stackexchange-duplicates @ `1c9657ae` |

### Ресурсы (Windows 11, 32 потока CPU, Docker Desktop 29.1)

| Что | Значение |
|---|---|
| Прототип 1 000 объектов | кодирование 1,6 с, индекс 1,5 МиБ |
| Полный каталог 100 000 | кодирование 614 с (≈160 текстов/с, `build_seconds` в манифесте), индекс 147,2 МиБ (154 400 090 Б = 100 000 × 384 × 4 Б + ID) |
| Пик ОЗУ сборки индекса | 1 204 МиБ (`build_peak_rss_mib` в `artifacts/faiss.manifest.json`) |
| ОЗУ контейнера Triton с индексом | 186–212 МиБ (`docker stats`), загрузка индекса 0,5–0,9 с |
| Диск | образ Triton ≈ 27 ГБ, venv ≈ 1,1 ГБ, кэш HF (модель 88 МБ + датасет 24 МБ), артефакты ≈ 160 МБ |

> Замечание для Windows: `torch` должен импортироваться раньше `faiss` (так и сделано в
> скриптах и `tests/conftest.py`), иначе две OpenMP-библиотеки конфликтуют и кодирование
> замедляется в ~80 раз.

### Проверка в чистом окружении

Репозиторий склонирован в пустую папку, создан новый venv (`uv venv -p 3.12 --seed`,
`pip install -r requirements.txt`), затем выполнены команды шагов 2–5 без правок путей:
content-digest каталога (`a0425b70…64053`) и **sha256 индекса совпали побайтно** с эталоном
`artifacts/expected_checksums.json` (`304dbaaa…4b5a`), Triton загрузил индекс (`ntotal=100000`), полный `pytest` прошёл
(офлайн-тесты + проверки против Triton).

## Сервис Triton

* В `model_repository/` одна модель — `neighbors`, `backend: "python"`.
* `initialize()` один раз читает `/artifacts/faiss.index` (том `./artifacts`) и держит его в памяти;
  `execute()` только ищет. В логе при старте: `loaded FAISS index /artifacts/faiss.index: ntotal=100000, dim=384`.
* Контракт: вход `EMBEDDING` `TYPE_FP32 [384]`, выход `NEIGHBOR_IDS` `TYPE_INT64 [5]`, `max_batch_size: 0`.
  Первым идёт ближайший ID.
* Неверная размерность отклоняется ещё ядром Triton по `config.pbtxt` (HTTP 400), в `model.py`
  дополнительно проверяются форма и NaN/Inf; ошибка одного запроса не влияет на следующие:

```
Сервер отклонил вектор размерности 385: [400] unexpected shape for input 'EMBEDDING' for model 'neighbors'. Expected [384], got [385].
Запрос: 'How do I undo the last git commit?'  (вектор FP32[384])
NEIGHBOR_IDS: [51833, 73314, 34484, 51619, 97300]
```

### Пример сетевого ответа с расшифровкой ID

`python -m simsearch.client --raw "How to share Mac audio over Skype with the microphone?"`
(запрос из отложенной пары, его нет в каталоге):

```json
{
  "model_name": "neighbors",
  "model_version": "1",
  "outputs": [
    {"name": "NEIGHBOR_IDS", "datatype": "INT64", "shape": [5],
     "data": [45808, 44777, 81489, 10833, 74866]}
  ]
}
```

| # | ID | Текст из `catalog.parquet` |
|---|---|---|
| 1 | 45808 | Skype with both system and microphone audio in El Capitan ← ожидаемый дубликат |
| 2 | 44777 | skype has a problem with audio playback |
| 3 | 81489 | Send audio over input stream like if I'm speaking with microphone |
| 4 | 10833 | Howto record audio output on my Mac? |
| 5 | 74866 | AirPods: Extremely poor mic quality on Mac |

## Результаты проверок на полном каталоге

Полный отчёт: [`reports/eval_report.md`](reports/eval_report.md), сводка — [`reports/summary.json`](reports/summary.json).

### Проверка индекса

`build_index.py`: **векторов 100 000, размерность 384, уникальных ID 100 000**. Тест
`test_index_file_has_full_catalog`: множество ID индекса совпадает с ID `catalog.parquet`,
т. е. каждый возвращённый ID открывается в исходный текст. `test_triton_matches_local_faiss`:
на 20 запросах Triton возвращает ровно те же ID в том же порядке, что локальный FAISS.

### Проверка 1: известный объект находит сам себя — **12 из 12**

Тест `test_known_object_finds_itself` читает текст из каталога, заново кодирует его и отправляет
вектор в запущенный Triton; проверяется, что все 5 ID есть в каталоге, а первый — исходный.

| ID | Текст | Ответ Triton (первые 3) |
|---|---|---|
| 88484 | Can the Sickening Radiance spell pass through a Wall of Force? | 88484, … |
| 91415 | Minecraft 1.7.9 won't launch | 91415, … |
| 96635 | Is momentum a source of Gravity in General Relativity? | 96635, … |
| 21244 | GRUB booting only Ubuntu but not Windows 8 | 21244, … |
| 20069 | Form factor and Guinier regime | 20069, … |
| 90947 | What make us fall when we move on ice? | 90947, … |
| 1039 | For any prime number $p$, let $A_p$ be the set of integers … | 1039, … |
| 3633 | how to correctly compile java files with javac? | 3633, … |
| 41697 | Copying nested lists in Python | 41697, … |
| 64478 | Neutral non offensive alternative to "slanting eyes" | 64478, … |
| 53278 | Different proofs that $\lim_{n\to\infty}\sin n$ does not exist | 53278, … |
| 51623 | How to allow snap applications to access /tmp folder? | 51623, … |

**Как обработаны дубли.** (1) Точные и «пунктуационные» дубли заголовков схлопнуты ещё при
отборе (ключ дедупликации), поэтому двух объектов с одинаковым текстом в каталоге нет.
(2) `select_self_test.py` прогнал через локальный FAISS все 100 000 векторов: каждый объект
находит себя первым (100 000 / 100 000), пар с косинусом ≥ 0,9999 («близнецов» по эмбеддингу) — **0**,
у 323 объектов второй сосед ближе 0,02 к первому. (3) Для теста взяты объекты в детерминированном
порядке `sha256(id)` только с однозначным первым ответом: зазор между косинусом к себе (1,0) и ко
второму соседу ≥ 0,02.

### Проверка 2: новые запросы, Hit@5

Запросы — вторые половины 500 отложенных пар дубликатов; **в индексе их нет** (не только
дословно, но и с точностью до регистра/пунктуации). Ожидаемые ID и поле `reason` записаны в
`data/eval_queries.jsonl` скриптом `prepare_data.py` **до построения индекса и запуска поиска**
(индивидуальные формулировки для первых 20 — в `data/eval_reason_overrides.json`):
это все вопросы каталога, которые сообщество Stack Exchange пометило как дубликат запроса,
т. е. вопрос о той же проблеме (обязательно — парный `title1`; у популярных «канонических»
вопросов дубликатов в каталоге несколько, и подходит любой).

**Основная метрика** — Hit@5 на запросах с **одним** ожидаемым ID (иначе метрика завышена:
у части канонических вопросов в каталоге сотни помеченных дубликатов, максимум 1455).

| Выборка | Hit@5 |
|---|---|
| 291 запрос с единственным ожидаемым ID | **0,588** ← основная |
| Первые 10 запросов | **0,80** (8 / 10) |
| Все 500 запросов | **0,660** (верхняя оценка) |

Позиция первого верного ответа среди 500: 1-я — 224, 2-я — 42, 3-я — 29, 4-я — 20, 5-я — 15, нет в топ-5 — 170.

pytest дополнительно проверяет регресс: Hit@5 first10 ≥ 0,5 и single-expected ≥ 0,4.

| # | Запрос | Ожидаемые ID (почему) | Ответ Triton | Hit |
|---|---|---|---|---|
| 0 | Crash course in classical thermodynamics | 99753 «What is a good thermodynamics book with problems and solutions?» — оба просят учебник по термодинамике | 21026, 38468, 75195, **99753**, 54294 | ✔ |
| 1 | How to share Mac audio over Skype with the microphone? | 45808 «Skype with both system and microphone audio in El Capitan» — та же задача: системный звук + микрофон в Skype на Mac | **45808**, 44777, 81489, 10833, 74866 | ✔ |
| 2 | How to calculate polygon area considering slopes? | 41882 «How to calculate surface area of highland region using DEM with ArcGIS» — площадь с учётом рельефа | 84848, 26963, 67486, 86688, 54307 | ✘ |
| 3 | Solving equations of the form $ae^x + bx +c =0$ | 99796 «Solving a transcendental equation with complex exponential» — оба решаются через W-функцию Ламберта | 12611, 79160, 34888, 47895, 55335 | ✘ |
| 4 | Identifying and solving javax.el.PropertyNotFoundException: Target Unreachable | 1828, 2507, 73426, … (6 шт.) — одна и та же ошибка JSF | **99751**, **1828**, 83692, 50391, 88016 | ✔ |
| 5 | If $f_k \to f$ a.e. and the $L^p$ norms converge, then $f_k \to f$ in $L^p$ | 7485, 25926, … (7 шт.) — теорема Рисса/Шеффе в разных формулировках | **99783**, **78339**, 13653, **25926**, **7485** | ✔ |
| 6 | How to create a generic array in Java? | 23 вопроса — канонический вопрос про generic-массивы | **79674**, **93489**, 88346, **99727**, **26894** | ✔ |
| 7 | Trying to send multiple text attachments via mail message | 55722 «Sending two text files with mail command - No -a support» | 49585, 35379, 26858, **55722**, 55476 | ✔ |
| 8 | How to measure time from adb shell with milliseconds resolution? | 99656 «How to get time in milliseconds in Android Shell?» | **99656**, 97751, 5604, 69298, 30945 | ✔ |
| 9 | How do I split a string, breaking at a particular character? | 14 вопросов — канонический вопрос про `split` в JS | 18847, **78536**, 67369, 5944, 85671 | ✔ |

### Разбор ответа: промах №2

```
Запрос: How to calculate polygon area considering slopes?
Ожидаемый:
  [41882] How to calculate surface area of highland region using DEM with ArcGIS (ArcEditor)?
Ответ сервера:
  1. [84848] Calculate polygon area in QGIS 2.18
  2. [26963] Calculating polygon area within polygons in QGIS?
  3. [67486] How to calculate area of a polygon in a shapefile in QGIS
  4. [86688] A nice formula for area of the triangle
  5. [54307] Calculating 3d polygons' surface area using ArcGIS Desktop?
```

Тема найдена верно (площадь полигона в ГИС), но модель ухватилась за общие слова «calculate
polygon area» и проигнорировала ключевое уточнение «considering slopes», т. е. площадь
**поверхности** с учётом рельефа. Ожидаемый вопрос говорит о том же другими словами
(«surface area», «highland region», «DEM») и не делит с запросом почти ни одного слова, поэтому
маленькая модель ставит его ниже. При этом 5-й ответ («3d polygons' surface area using ArcGIS»)
по сути тоже подходит, хотя в разметке не отмечен — Hit@5 по разметке дубликатов даёт
**нижнюю оценку** качества. Аналогично в №3: найдены уравнения похожего вида, но ожидаемый вопрос
связан с запросом только методом решения (W-функция Ламберта), а не формулировкой. Удачный пример
(№1, Skype): ожидаемый дубликат на 1-м месте, остальные четыре — про звук в Skype/на Mac, т. е.
на ту же тему, но о другой проблеме.

Основные источники промахов: заголовок — очень короткий текст, дубликаты часто сформулированы
разными словами, а в каталоге много вопросов на ту же тему, но о другой конкретной проблеме.
