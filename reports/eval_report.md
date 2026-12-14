# Результаты проверок на полном каталоге (100 000)

## 1. Известный объект находит сам себя

| ID | Текст (заново закодирован) | Ответ Triton | Первый = ID? |
|---|---|---|---|
| 88484 | Can the Sickening Radiance spell pass through a Wall of Force? | [88484, 31778, 83871, 36112, 90298] | да |
| 91415 | Minecraft 1.7.9 won't launch | [91415, 18771, 12164, 16643, 1733] | да |
| 96635 | Is momentum a source of Gravity in General Relativity? | [96635, 92000, 61739, 65414, 66091] | да |
| 21244 | GRUB booting only Ubuntu but not Windows 8 | [21244, 988, 2840, 80169, 93469] | да |
| 20069 | Form factor and Guinier regime | [20069, 33065, 59487, 1625, 9482] | да |
| 90947 | What make us fall when we move on ice? | [90947, 19994, 44533, 44747, 67922] | да |
| 1039 | For any prime number $p$, let $A_p$ be the set of integers $d\in \{1,2,\dots, 999\}$ s. Then what is the cardinality of $A_p$? | [1039, 35107, 53565, 97540, 60799] | да |
| 3633 | how to correctly compile java files with javac? | [3633, 31104, 54618, 8021, 14172] | да |
| 41697 | Copying nested lists in Python | [41697, 40937, 1221, 30522, 66096] | да |
| 64478 | Neutral non offensive alternative to "slanting eyes" | [64478, 17916, 17936, 56867, 43945] | да |
| 53278 | Different proofs that $\lim_{n\to\infty}\sin n$ does not exist | [53278, 10858, 46056, 51277, 96251] | да |
| 51623 | How to allow snap applications to access /tmp folder? | [51623, 17052, 53737, 76992, 36237] | да |

Прошло: **12 из 12**

## 2. Новые запросы: Hit@5

Основная (честная) метрика — **Hit@5 на запросах с одним ожидаемым ID**: у популярных канонических вопросов в каталоге сотни помеченных дубликатов, и Hit@5 по всем 500 получается завышенным.

- Запросы с одним ожидаемым ID (291 шт.): **Hit@5 = 0.588** ← основная
- Первые 10 запросов: **Hit@5 = 0.80** (8/10)
- Все 500 отложенных запросов: **Hit@5 = 0.660** (верхняя оценка)
- Позиция первого верного ответа: 1: 224, 2: 42, 3: 29, 4: 20, 5: 15, нет в топ-5: 170

| # | Запрос | Ожидаемые ID | Ответ Triton | Hit |
|---|---|---|---|---|
| 0 | Crash course in classical thermodynamics | [99753] | [21026, 38468, 75195, 99753, 54294] | ✔ |
| 1 | How to share Mac audio over Skype with the microphone? | [45808] | [45808, 44777, 81489, 10833, 74866] | ✔ |
| 2 | How to calculate polygon area considering slopes? | [41882] | [84848, 26963, 67486, 86688, 54307] | ✘ |
| 3 | Solving equations of the form $ae^x + bx +c =0$ | [99796] | [12611, 79160, 34888, 47895, 55335] | ✘ |
| 4 | Identifying and solving javax.el.PropertyNotFoundException: Target Unreachable | [1828, 2507, 73426, 85523, '…'] | [99751, 1828, 83692, 50391, 88016] | ✔ |
| 5 | If $f_k \to f$ a.e. and the $L^p$ norms converge, then $f_k \to f$ in $L^p$ | [7485, 25926, 40169, 50330, '…'] | [99783, 78339, 13653, 25926, 7485] | ✔ |
| 6 | How to create a generic array in Java? | [3122, 7971, 9437, 15061, '…'] | [79674, 93489, 88346, 99727, 26894] | ✔ |
| 7 | Trying to send multiple text attachments via mail message | [55722] | [49585, 35379, 26858, 55722, 55476] | ✔ |
| 8 | How to measure time from adb shell with milliseconds resolution? | [99656] | [99656, 97751, 5604, 69298, 30945] | ✔ |
| 9 | How do I split a string, breaking at a particular character? | [19980, 26327, 36923, 39633, '…'] | [18847, 78536, 67369, 5944, 85671] | ✔ |

### Разбор: удачный ответ

```
Запрос: How to share Mac audio over Skype with the microphone?
Ожидаемые:
  [45808] Skype with both system and microphone audio in El Capitan
Ответ сервера:
  1. ✔ [45808] Skype with both system and microphone audio in El Capitan
  2.   [44777] skype has a problem with audio playback
  3.   [81489] Send audio over input stream like if I'm speaking with microphone
  4.   [10833] Howto record audio output on my Mac?
  5.   [74866] AirPods: Extremely poor mic quality on Mac
```

### Разбор: промах

```
Запрос: How to calculate polygon area considering slopes?
Ожидаемые:
  [41882] How to calculate surface area of highland region using DEM with ArcGIS (ArcEditor)?
Ответ сервера:
  1.   [84848] Calculate polygon area in QGIS 2.18
  2.   [26963] Calculating polygon area within polygons in QGIS?
  3.   [67486] How to calculate area of a polygon in a shapefile in QGIS
  4.   [86688] A nice formula for area of the triangle
  5.   [54307] Calculating 3d polygons' surface area using ArcGIS Desktop?
```
