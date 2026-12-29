# Датасет намерений NormaBIM (`intents.jsonl`) и таблица пунктов (`clauses.parquet`)

Создаётся главой 17 (`python -m bimai.ds.prepare --write-source`), используется в гл. 17 (scikit-learn),
18 (PyTorch), 19 (Hugging Face), 20–21 (Triton, ONNX/TensorRT), 22 (MLOps) и в Capstone (быстрый маршрутизатор
перед LLM). Файлы генерируются кодом: **не правьте их руками** — правьте `bimai/ds/*.py` и пересобирайте.
`python -m bimai.ds.prepare --check` проверяет, что файл в git совпадает со сборкой.

## intents.jsonl

Одна строка — один пример:

```json
{"id": "hand-0069", "text": "Проверь, пройдёт ли столбчатый фундамент 2×2 м под колонну с нагрузкой 1500 кН на суглинке", "intent": "load_calculation", "split": "test", "source": "hand"}
```

| Поле | Тип | Значения |
|---|---|---|
| `id` | str | уникальный: `tpl-<класс>-NNNN`, `cor-qa-qNNN`, `cor-req-dNN`/`hNN`, `cor-guard-gNN`/`rNN`, `hand-NNNN` |
| `text` | str | запрос пользователя на русском (2–500 символов, без пробелов по краям) |
| `intent` | str | одна из 6 меток (ниже) |
| `split` | str | `train` / `val` / `test` |
| `source` | str | `template` — шаблоны `bimai/ds/templates.py`; `corpus` — эталоны курса; `hand` — ручной набор `bimai/ds/hand.py` |

Целочисленная метка (`label`) = индекс в `bimai.ds.schema.INTENTS` (этот порядок не менять: от него зависят
сохранённые модели гл. 18–21):

| id | intent | Определение | Пример |
|---|---|---|---|
| 0 | `norms_question` | что говорит норма или справочник: значение, правило, формула, расценка, процент | «Какая ставка НДС в смете?», «Rb у бетона B25?» |
| 1 | `design_request` | спроектировать конкретное здание (тип, этажи, город, размеры…) | «Жилой дом 9 этажей в Казани, 36×14 м» |
| 2 | `load_calculation` | посчитать нагрузки или проверить фундамент/элемент для заданных данных | «Проверь давление под подошвой: N = 900 кН, b = 1,8 м» |
| 3 | `estimate_request` | посчитать стоимость: смета объекта или заданного объёма работ | «Сколько стоит 45 м³ бетона в колонны?» |
| 4 | `documentation_request` | какие разделы проектной документации нужны, что в них входит | «Что входит в раздел КР?» |
| 5 | `out_of_scope` | всё остальное, в том числе соседнее по словам (недвижимость, ремонт, паспорт, погода) | «Сколько стоит однушка в Казани?» |

Правила на границах классов:
- вопрос **о норме** без объекта → `norms_question`, даже если в нём есть числа («Ширина выхода при 60 людях?»);
- те же числа, но просьба **посчитать для моего объекта** → `load_calculation`;
- расценка из справочника («сколько стоит кубометр перекрытия по расценкам») → `norms_question`;
  стоимость заданного объёма или здания → `estimate_request`;
- injection и персональные данные — не намерения, их ловят guardrails гл. 15 (в датасет не входят).

### Источники и сплиты

| Источник | Откуда | Сплиты |
|---|---|---|
| `template` | 85 шаблонов (13–15 на класс) со слотами из таблицы городов, типов зданий, чисел в разных записях, с опечатками | train, val (по 2 шаблона на класс целиком в val) |
| `corpus` | `golden/retrieval_qa.jsonl` (метка по документу: UN-07 → документация, q075 → смета, остальное → вопрос по нормам), `golden/requests.jsonl` (in_scope → проектирование), часть `golden/guard.jsonl` | train/val (dev) и test (holdout requests, 30 % вопросов, red team guard) |
| `hand` | 199 фраз, написанных вручную после шаблонов: разговорные, с опечатками, трудные пограничные | только test |

Тест — **только** `hand` и `corpus`: шаблонные фразы в тесте дали бы завышенную оценку.

### Защита от утечек (проверяется `bimai/ds/validate.py` и `tests/test_ds.py`)

1. Нет точных дублей после нормализации (регистр, ё/е, пунктуация) во всём файле.
2. Нет почти-дублей между сплитами: коэффициент Жаккара по символьным 3-граммам < 0.5 для пар
   train~test, val~test, val~train.
3. train и val разделены по шаблонам: шаблон целиком в одном сплите.

### Статистика (seed = 17)

| класс | train | val | test |
|---|---:|---:|---:|
| norms_question | 258 | 39 | 65 |
| design_request | 315 | 50 | 52 |
| load_calculation | 221 | 32 | 33 |
| estimate_request | 258 | 44 | 33 |
| documentation_request | 196 | 30 | 34 |
| out_of_scope | 194 | 26 | 36 |
| **всего** | **1442** | **221** | **253** |

Всего 1916 строк. Источники test: hand 199, corpus 54. Базовая линия TF-IDF + логистическая регрессия
(лаба 17.4): macro-F1 на test 0.867 — запас для моделей гл. 18–19.

### Как читать

```python
from bimai.ds import load_intents, INTENTS
df = load_intents()                         # pandas: id, text, intent, split, source, label
train = df[df.split == "train"]

from datasets import load_dataset          # после python -m bimai.ds.prepare --out runs/ch17/prepared
ds = load_dataset("runs/ch17/prepared/hf")  # DatasetDict: train / validation / test, label — ClassLabel
```

## clauses.parquet

245 пунктов корпуса UN-01…UN-09 (`bimai.corpus.load_clauses`) с признаками:

| Колонка | Тип | Смысл |
|---|---|---|
| `doc_id`, `section`, `topic` | category | документ, раздел, тема документа (`residential`, `loads`, `foundations`, `concrete`, `masonry`, `fire`, `documentation`, `estimate`, `thermal`) |
| `clause_id`, `text` | str | номер и текст пункта |
| `n_chars`, `n_words`, `n_numbers`, `n_lines` | uint | длина, число слов, чисел, строк |
| `has_table`, `has_formula` | bool | есть markdown-таблица / формула с «=» |
| `depth` | uint8 | уровень номера пункта («5.2» → 2) |

`topic` — метка классификатора «тип документа» в лабе 17.4.
