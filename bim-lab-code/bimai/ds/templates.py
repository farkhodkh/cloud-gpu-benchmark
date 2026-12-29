"""Шаблонная генерация обучающих запросов (гл. 17).

Идея: шаблон — это функция `f(rng) -> str`, которая собирает фразу из «слотов» (город, тип здания, этажность,
размеры, грунт, каркас, число) в разных формах записи. Так за секунду получается тысяча примеров с разной
лексикой. Слабость шаблонов — однообразный синтаксис, поэтому:
- у каждого класса 13–15 шаблонов с разными конструкциями (вопрос, просьба, обрывок фразы, разговорный стиль);
- в тексты добавляются опечатки, нижний регистр, лишняя/пропущенная пунктуация (`noisify`);
- есть «трудные отрицательные» примеры вне темы, но с городами и строительными словами (погода в Казани,
  ипотека, обои), чтобы модель не выучила правило «есть город → проектирование»;
- в тест шаблоны НЕ попадают: тест — только ручные и корпусные запросы (см. build.py).

Все случайности — только через переданный `random.Random(seed)`: одинаковый seed → одинаковый текст.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from bimai.nlp.site import CITY_TABLE

# ---------------------------------------------------------------- слоты

# город: (именительный, «в …» предложный, «для …» родительный, разговорные варианты)
CITIES: dict[str, tuple[str, str, str, tuple[str, ...]]] = {
    "Москва": ("Москва", "в Москве", "Москвы", ("мск", "москва", "Подмосковье")),
    "Санкт-Петербург": ("Санкт-Петербург", "в Санкт-Петербурге", "Санкт-Петербурга", ("спб", "Питер", "питер")),
    "Казань": ("Казань", "в Казани", "Казани", ("казань",)),
    "Екатеринбург": ("Екатеринбург", "в Екатеринбурге", "Екатеринбурга", ("екб", "Екат")),
    "Новосибирск": ("Новосибирск", "в Новосибирске", "Новосибирска", ("новосиб", "НСК")),
    "Краснодар": ("Краснодар", "в Краснодаре", "Краснодара", ("краснодар", "Кубань")),
    "Сочи": ("Сочи", "в Сочи", "Сочи", ("сочи",)),
    "Красноярск": ("Красноярск", "в Красноярске", "Красноярска", ("красноярск",)),
    "Владивосток": ("Владивосток", "во Владивостоке", "Владивостока", ("владик",)),
    "Мурманск": ("Мурманск", "в Мурманске", "Мурманска", ("мурманск",)),
    # вне учебной таблицы UN-02 — тоже нужны в обучении
    "Тула": ("Тула", "в Туле", "Тулы", ("тула",)),
    "Пермь": ("Пермь", "в Перми", "Перми", ("пермь",)),
    "Омск": ("Омск", "в Омске", "Омска", ("омск",)),
    "Самара": ("Самара", "в Самаре", "Самары", ("самара",)),
    "Уфа": ("Уфа", "в Уфе", "Уфы", ("уфа",)),
    "Воронеж": ("Воронеж", "в Воронеже", "Воронежа", ("воронеж",)),
    "Нижний Новгород": ("Нижний Новгород", "в Нижнем Новгороде", "Нижнего Новгорода", ("нижний", "НН")),
    "Ярославль": ("Ярославль", "в Ярославле", "Ярославля", ("ярославль",)),
}
assert set(CITY_TABLE) <= set(CITIES), "таблица городов курса должна входить в слоты"

# тип здания: (именительный, винительный, родительный, род для согласования прилагательного m/f/n)
BUILDINGS: dict[str, list[tuple[str, str, str, str]]] = {
    "residential": [("жилой дом", "жилой дом", "жилого дома", "m"),
                    ("многоквартирный дом", "многоквартирный дом", "многоквартирного дома", "m"),
                    ("жилое здание", "жилое здание", "жилого здания", "n"),
                    ("МКД", "МКД", "МКД", "m"),
                    ("жилая секция", "жилую секцию", "жилой секции", "f"),
                    ("жилой комплекс", "жилой комплекс", "жилого комплекса", "m")],
    "private_house": [("частный дом", "частный дом", "частного дома", "m"),
                      ("коттедж", "коттедж", "коттеджа", "m"),
                      ("индивидуальный жилой дом", "индивидуальный жилой дом", "индивидуального жилого дома", "m"),
                      ("дом для семьи", "дом для семьи", "дома для семьи", "m"),
                      ("дача", "дачу", "дачи", "f")],
    "office": [("офисное здание", "офисное здание", "офисного здания", "n"),
               ("офис", "офис", "офиса", "m"),
               ("бизнес-центр", "бизнес-центр", "бизнес-центра", "m"),
               ("БЦ", "БЦ", "БЦ", "m"),
               ("административное здание", "административное здание", "административного здания", "n")],
    "school": [("школа", "школу", "школы", "f"),
               ("общеобразовательная школа", "общеобразовательную школу", "общеобразовательной школы", "f"),
               ("здание школы", "здание школы", "здания школы", "n"),
               ("гимназия", "гимназию", "гимназии", "f")],
    "warehouse": [("склад", "склад", "склада", "m"),
                  ("складской комплекс", "складской комплекс", "складского комплекса", "m"),
                  ("логистический склад", "логистический склад", "логистического склада", "m"),
                  ("ангар", "ангар", "ангара", "m"),
                  ("склад-холодильник", "склад-холодильник", "склада-холодильника", "m")],
}
FLOORS_BY_TYPE = {"residential": (3, 25), "private_house": (1, 3), "office": (2, 16),
                  "school": (2, 4), "warehouse": (1, 2)}

SOILS = ["суглинок", "супесь", "песок", "глина", "грунт суглинистый", "песчаный грунт", "глинистый грунт",
         "суглинки", "грунт — песок", "на глинах", "грунт: супесь"]
SOILS_GEN = ["суглинка", "супеси", "песка", "глины", "пучинистого грунта", "песчаного основания"]
STRUCTS = ["монолитный каркас", "монолит", "кирпич", "кирпичные стены", "панельный", "сборный железобетон",
           "металлокаркас", "стальной каркас", "каркас из монолитного железобетона", "газобетон",
           "несущие стены из кирпича", "ж/б каркас"]
DISTRICTS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
DISTRICT_WORDS = ["первом", "втором", "третьем", "четвёртом", "пятом", "шестом", "седьмом", "восьмом"]
CONCRETE = ["B15", "B20", "B25", "B30", "B35", "В25", "В30"]
REBAR = ["A240", "A400", "A500", "А400", "А500"]
DOC_CODES = [("ПЗ", "пояснительная записка"), ("ПЗУ", "схема планировочной организации участка"),
             ("АР", "архитектурные решения"), ("КР", "конструктивные решения"),
             ("ИОС", "инженерное оборудование и сети"), ("ПОС", "проект организации строительства"),
             ("ПБ", "мероприятия по пожарной безопасности"), ("ОДИ", "доступ инвалидов"),
             ("ЭЭ", "энергетическая эффективность"), ("СМ", "смета на строительство")]

_ADJ_STEM = {1: "одно", 2: "двух", 3: "трёх", 4: "четырёх", 5: "пяти", 6: "шести", 7: "семи", 8: "восьми",
             9: "девяти", 10: "десяти", 12: "двенадцати", 14: "четырнадцати", 16: "шестнадцати",
             17: "семнадцати", 20: "двадцати", 25: "двадцатипяти"}
_NUM_WORD = {1: "один", 2: "два", 3: "три", 4: "четыре", 5: "пять", 6: "шесть", 7: "семь", 8: "восемь",
             9: "девять", 10: "десять", 12: "двенадцать", 16: "шестнадцать"}
_ADJ_END = {"m": "этажный", "f": "этажная", "n": "этажное"}


def plural(n: int, one: str, few: str, many: str) -> str:
    """Русское согласование числительного: 1 этаж, 3 этажа, 5 этажей, 11 этажей, 21 этаж."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


@dataclass
class Building:
    kind: str
    nom: str
    acc: str
    gen: str
    gender: str
    floors: int


def pick_building(rng: random.Random, kind: str | None = None) -> Building:
    kind = kind or rng.choice(list(BUILDINGS))
    nom, acc, gen, g = rng.choice(BUILDINGS[kind])
    lo, hi = FLOORS_BY_TYPE[kind]
    return Building(kind, nom, acc, gen, g, rng.randint(lo, hi))


def floors_phrase(rng: random.Random, n: int) -> str:
    forms = [f"{n} {plural(n, 'этаж', 'этажа', 'этажей')}", f"{n} эт.", f"этажность {n}", f"в {n} эт",
             f"на {n} {plural(n, 'этаж', 'этажа', 'этажей')}", f"{n}эт"]
    if n in _NUM_WORD:
        forms.append(f"{_NUM_WORD[n]} {plural(n, 'этаж', 'этажа', 'этажей')}")
    return rng.choice(forms)


def floors_adj(rng: random.Random, b: Building) -> str:
    """«9-этажный жилой дом», «трёхэтажная школа» — прилагательное, согласованное с родом."""
    end = _ADJ_END[b.gender]
    if b.floors in _ADJ_STEM and rng.random() < 0.5:
        return f"{_ADJ_STEM[b.floors]}{end} {b.nom}"
    return f"{b.floors}-{end} {b.nom}"


def dims(rng: random.Random, kind: str = "residential") -> str:
    big = kind in ("warehouse", "office", "school", "residential")
    a = rng.choice([24, 30, 36, 42, 48, 54, 60, 72, 96] if big else [8, 9, 10, 11, 12, 14])
    b = rng.choice([12, 14, 15, 16, 18, 21, 24, 36] if big else [6, 8, 9, 10, 12])
    if rng.random() < 0.15:
        a_s, b_s = f"{a},6", f"{b},4"
    else:
        a_s, b_s = str(a), str(b)
    return rng.choice([f"{a_s}×{b_s} м", f"{a_s}x{b_s}", f"{a_s} на {b_s} м", f"{a_s}*{b_s}", f"в плане {a_s} на {b_s}",
                       f"размером {a_s}х{b_s} метров", f"{a_s} х {b_s}", f"{a_s}х{b_s}м"])


def area(rng: random.Random, kind: str = "residential") -> str:
    s = rng.choice([120, 150, 180, 220] if kind == "private_house" else [900, 1800, 2400, 3600, 6500, 12000])
    s_txt = f"{s:,}".replace(",", " ") if s >= 1000 and rng.random() < 0.5 else str(s)
    return rng.choice([f"площадью {s_txt} м²", f"{s_txt} кв.м", f"S={s_txt} м2", f"{s_txt} квадратов",
                       f"общая площадь {s_txt} м2", f"на {s_txt} кв м"])


def city(rng: random.Random, form: str = "loc") -> str:
    name = rng.choice(list(CITIES))
    nom, loc, gen, slang = CITIES[name]
    if form == "loc":
        return rng.choice([loc, loc, loc, f"г. {nom}", nom, rng.choice(slang)])
    if form == "gen":
        return gen
    return rng.choice([nom, nom, rng.choice(slang)])


def num(rng: random.Random, lo: float, hi: float, step: float = 1.0) -> str:
    k = rng.randint(0, int((hi - lo) / step))
    v = lo + k * step
    s = f"{v:g}"
    return s.replace(".", ",") if "." in s and rng.random() < 0.5 else s


# ---------------------------------------------------------------- шум


def noisify(text: str, rng: random.Random, p_typo: float = 0.18, p_lower: float = 0.25) -> str:
    """Опечатки и небрежность реального пользователя. Детерминировано при одном rng."""
    t = text
    if rng.random() < p_typo:
        letters = [i for i, ch in enumerate(t) if ch.isalpha()]
        for _ in range(rng.choice([1, 1, 2])):
            if len(letters) < 6:
                break
            i = rng.choice(letters[2:-2])
            op = rng.choice(["drop", "swap", "dup", "near"])
            if op == "drop":
                t = t[:i] + t[i + 1:]
            elif op == "swap" and i + 1 < len(t):
                t = t[:i] + t[i + 1] + t[i] + t[i + 2:]
            elif op == "dup":
                t = t[:i] + t[i] + t[i:]
            else:
                near = {"а": "о", "о": "а", "е": "и", "и": "е", "т": "ь", "с": "ч", "н": "т"}
                t = t[:i] + near.get(t[i], t[i]) + t[i + 1:]
            letters = [j for j, ch in enumerate(t) if ch.isalpha()]
    if rng.random() < p_lower:
        t = t.lower()
    if rng.random() < 0.2:
        t = t.rstrip("?.!")
    t = t.replace("ё", "е") if rng.random() < 0.5 else t
    return " ".join(t.split())


# ---------------------------------------------------------------- обёртки фраз

ASK = ["", "", "", "Подскажите, ", "Подскажи, ", "Вопрос: ", "А ", "Скажите, пожалуйста, ", "По нормам: ",
       "Слушай, ", "Коллеги, ", "Уточните: ", "Не могу найти: "]
PLEASE = ["", "", "пожалуйста, ", "пж ", "плиз ", "срочно "]
Q_END = ["?", "?", "?", "", " — где это написано?", "? Со ссылкой на пункт", "??"]


def _ask(rng: random.Random, core: str) -> str:
    pre = rng.choice(ASK)
    core = core[0].lower() + core[1:] if pre and not core[:2].isupper() else core
    out = pre + core + rng.choice(Q_END)
    return out[0].upper() + out[1:]


# ---------------------------------------------------------------- шаблоны по классам
# Каждый шаблон получает rng и возвращает строку. Имя шаблона = группа для разбиения train/val.

Tpl = Callable[[random.Random], str]


def _design_templates() -> list[Tpl]:
    def t1(r):
        b = pick_building(r)
        return f"{b.nom.capitalize()} {floors_phrase(r, b.floors)} {city(r)}, {dims(r, b.kind)}, {r.choice(STRUCTS)}, {r.choice(SOILS)}"

    def t2(r):
        b = pick_building(r)
        return f"Нужен проект: {b.nom}, {floors_phrase(r, b.floors)}, {city(r, 'nom')}"

    def t3(r):
        b = pick_building(r)
        return f"Спроектируйте {b.acc} на {b.floors} {plural(b.floors, 'этаж', 'этажа', 'этажей')} {city(r)}"

    def t4(r):
        b = pick_building(r, r.choice(["private_house", "warehouse", "office"]))
        return f"Хочу построить {b.acc} {area(r, b.kind)} {city(r)}"

    def t5(r):
        b = pick_building(r)
        return f"{floors_adj(r, b).capitalize()}, {r.choice(STRUCTS)}, {dims(r, b.kind)}"

    def t6(r):
        b = pick_building(r)
        return f"Запроектировать {b.acc} {floors_phrase(r, b.floors)} {dims(r, b.kind)} {r.choice(STRUCTS)} {city(r)}"

    def t7(r):
        b = pick_building(r)
        return (f"{r.choice(['Прошу', 'Просим', 'Требуется'])} разработать проект {b.gen}: этажность {b.floors}, "
                f"{r.choice(STRUCTS)}, {r.choice(SOILS)}, {city(r)}")

    def t8(r):
        b = pick_building(r)
        return f"{r.choice(['мне бы', 'нам бы', 'хотим'])} {b.acc} {floors_phrase(r, b.floors)} {r.choice(['небольшой', 'недорогой', 'попроще', ''])} {city(r)}".strip()

    def t9(r):
        b = pick_building(r)
        return f"Сделай BIM-модель: {b.nom}, {b.floors} эт., {dims(r, b.kind)}, {r.choice(['с подвалом', 'без подвала', 'с техподпольем', 'с подземным паркингом'])}"

    def t10(r):
        b = pick_building(r)
        return f"Задание на проектирование — {b.nom}, {area(r, b.kind)}, {r.choice(STRUCTS)}, площадка {city(r)}"

    def t11(r):
        b = pick_building(r)
        return f"Запусти агентов: {b.nom} {floors_phrase(r, b.floors)}, {city(r, 'nom')}, {dims(r, b.kind)}"

    def t12(r):
        b = pick_building(r, "residential")
        n = r.choice([36, 45, 60, 72, 108, 120, 144])
        return f"{b.nom.capitalize()} на {n} {plural(n, 'квартиру', 'квартиры', 'квартир')}, {floors_phrase(r, b.floors)}, {r.choice(STRUCTS)}"

    def t13(r):
        b = pick_building(r)
        return f"Подготовьте планировку и каркас для {b.gen} {city(r, 'gen') if r.random() < 0.3 else ''} высотой этажа {num(r, 2.8, 4.2, 0.1)} м".replace("  ", " ")

    def t14(r):
        b = pick_building(r)
        return f"Надо {r.choice(['начертить', 'смоделировать', 'нарисовать'])} {b.acc}: {floors_phrase(r, b.floors)}, шаг колонн {r.choice([6, 7.2, 9])} м"

    return [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14]


def _norms_templates() -> list[Tpl]:
    def n1(r):
        return _ask(r, f"Какой снеговой район {r.choice(['у', 'для'])} {city(r, 'gen')}")

    def n2(r):
        i = r.randrange(8)
        return _ask(r, r.choice([f"Сколько кПа снега на земле в {DISTRICTS[i]} районе",
                                 f"Вес снегового покрова для {DISTRICTS[i]} снегового района",
                                 f"Sg в {DISTRICT_WORDS[i]} снеговом районе"]))

    def n3(r):
        i = r.randrange(7)
        return _ask(r, f"Нормативное ветровое давление в {r.choice([DISTRICTS[i], DISTRICT_WORDS[i]])} ветровом районе")

    def n4(r):
        return _ask(r, r.choice([f"Rb у бетона {r.choice(CONCRETE)}", f"Расчётное сопротивление бетона класса {r.choice(CONCRETE)} на сжатие",
                                 f"Rs арматуры {r.choice(REBAR)}", f"Сколько МПа принимать для арматуры {r.choice(REBAR)}",
                                 f"Rbt для {r.choice(CONCRETE)}"]))

    def n5(r):
        return _ask(r, f"Глубина промерзания {r.choice(SOILS_GEN)} {city(r)}")

    def n6(r):
        topic = r.choice(["высота потолков в жилых комнатах", "минимальная высота этажа жилого дома",
                          "ширина лестничного марша", "ширина общего коридора", "площадь однокомнатной квартиры",
                          "площадь кухни", "высота эвакуационного выхода", "ширина эвакуационной двери",
                          "толщина монолитной плиты перекрытия", "защитный слой бетона", "толщина бетонной подготовки",
                          "толщина наружной кирпичной стены", "глубина опирания плиты на стену",
                          "предел огнестойкости колонн", "сечение колонны"])
        return _ask(r, f"{r.choice(['Какая нормативная', 'Минимальная', 'Какая требуется', 'Что по нормам:'])} {topic}")

    def n7(r):
        return _ask(r, r.choice(["По какой формуле считается снеговая нагрузка на покрытие",
                                 "Формула расчётного сопротивления грунта R", "Как определяется R0 многослойной стены",
                                 "Формула среднего давления под подошвой", "Какое условие проверки подошвы по грунту",
                                 "Как учитывается коэффициент μ для кровли", "Как считается сметная прибыль",
                                 "Откуда берётся коэффициент надёжности по нагрузке"]))

    def n8(r):
        f = r.randint(5, 25)
        h = f * 3
        return _ask(r, r.choice([f"Сколько лифтов нужно при отметке верхнего этажа {h} м",
                                 f"Нужен ли лифт в доме на {f} {plural(f, 'этаж', 'этажа', 'этажей')}",
                                 f"Нужны ли незадымляемые лестницы, если высота здания {h} м"]))

    def n9(r):
        n = r.choice([15, 30, 50, 60, 100, 150, 200])
        return _ask(r, f"Ширина эвакуационного выхода при {n} {plural(n, 'человеке', 'людях', 'людях')}")

    def n10(r):
        return _ask(r, r.choice([f"Коэффициент надёжности γf для {x}" for x in
                                 ["снега", "ветра", "веса монолитной плиты", "стяжки", "полезной нагрузки", "кирпичной кладки"]]))

    def n11(r):
        return _ask(r, f"Какое расчётное сопротивление {r.choice(SOILS_GEN)} принимать")

    def n12(r):
        return _ask(r, r.choice(["Какой процент накладных расходов в учебной методике",
                                 "Какая ставка НДС в смете", "Расценка на монолитные стены по справочнику",
                                 "Сколько стоит кубометр перекрытия по учебным расценкам",
                                 "В каком уровне цен справочник расценок", "Входит ли опалубка в расценку на фундамент",
                                 "Цена разработки грунта по справочнику"]))

    def n13(r):
        return _ask(r, f"Требуемое сопротивление теплопередаче {r.choice(['стен', 'покрытия', 'наружной стены'])} {city(r)}")

    def n14(r):
        return _ask(r, r.choice([f"Что говорит {x} про {y}" for x in ["СП", "норма", "учебный документ UN-0" + str(r.randint(1, 6))]
                                 for y in ["эвакуационные выходы", "полезную нагрузку", "осадку фундамента",
                                           "огнестойкость", "толщину плит", "глубину заложения"]]))

    def n15(r):
        return _ask(r, f"Предельная осадка для {r.choice(['каркасного здания', 'кирпичного дома', 'монолитного каркаса', 'здания с несущими стенами'])}")

    return [n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15]


def _load_templates() -> list[Tpl]:
    def l1(r):
        b = pick_building(r)
        return f"{r.choice(['Посчитай', 'Рассчитай', 'Посчитайте', 'Определи'])} нагрузку на фундамент {b.gen} {floors_phrase(r, b.floors)} {city(r)}"

    def l2(r):
        return (f"Проверь давление под подошвой: N = {r.randint(4, 40) * 100} кН, ширина {num(r, 0.8, 3.0, 0.2)} м, "
                f"{r.choice(SOILS)}")

    def l3(r):
        b = pick_building(r)
        return f"Собери нагрузки на перекрытие {b.gen}, плита {r.choice([160, 180, 200, 220, 250])} мм"

    def l4(r):
        b = pick_building(r)
        poss = r.choice(["моего", "нашего", "этого"]) if b.gender != "f" else r.choice(["моей", "нашей", "этой"])
        return f"Какая расчётная снеговая нагрузка будет на кровлю {poss} {b.gen} {city(r)}"

    def l5(r):
        return (f"Подбери ширину ленточного фундамента под стену {r.choice([380, 510, 640])} мм, "
                f"нагрузка {r.randint(12, 45) * 10} кН/м, {r.choice(SOILS)}")

    def l6(r):
        return f"Хватит ли несущей способности {r.choice(SOILS_GEN)} под колонну с нагрузкой {r.randint(40, 300)} т"

    def l7(r):
        b = pick_building(r)
        return f"Сделай сбор нагрузок для здания {dims(r, b.kind)}, {floors_phrase(r, b.floors)}, {r.choice(STRUCTS)}"

    def l8(r):
        return f"Проверь колонну {r.choice([300, 400, 500])}×{r.choice([300, 400, 500])} из {r.choice(CONCRETE)} при N = {r.randint(8, 50) * 100} кН"

    def l9(r):
        return f"Изгибающий момент в плите пролётом {num(r, 4.2, 7.2, 0.3)} м при нагрузке {num(r, 5, 14, 0.5)} кПа — посчитай"

    def l10(r):
        b = pick_building(r)
        return f"{r.choice(['Выдержит ли', 'Пройдёт ли по давлению'])} основание из {r.choice(SOILS_GEN)} {b.nom} {floors_phrase(r, b.floors)}"

    def l11(r):
        return f"Пересчитай R для подошвы {num(r, 1.0, 3.0, 0.2)} м и глубины {num(r, 0.8, 2.6, 0.2)} м"

    def l12(r):
        b = pick_building(r)
        return f"Расчёт фундамента {b.gen} на {r.choice(SOILS_GEN)}, {dims(r, b.kind)}"

    def l13(r):
        return f"Нагрузка от кирпичной стены {r.choice([250, 380, 510, 640])} мм высотой {num(r, 2.7, 3.6, 0.3)} м на погонный метр?"

    def l14(r):
        b = pick_building(r)
        return f"Посчитай ветровую нагрузку на {r.choice(['фасад', 'здание', 'каркас'])} {b.gen} {city(r)}"

    def l15(r):
        return f"p/R для столбчатого фундамента {num(r, 1.2, 3.0, 0.3)}×{num(r, 1.2, 3.0, 0.3)} м, N={r.randint(5, 30) * 100} кН — проверь"

    return [l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15]


def _estimate_templates() -> list[Tpl]:
    def e1(r):
        b = pick_building(r)
        return f"Сколько будет стоить построить {b.acc} {floors_phrase(r, b.floors)} {city(r)}?"

    def e2(r):
        b = pick_building(r)
        return f"Составь смету на {b.acc} {dims(r, b.kind)}"

    def e3(r):
        return f"Посчитай стоимость {r.randint(2, 90) * 10} м3 бетона для {r.choice(['фундамента', 'перекрытий', 'колонн', 'стен'])}"

    def e4(r):
        b = pick_building(r)
        return f"Нужна укрупнённая смета: {b.nom}, {area(r, b.kind)}"

    def e5(r):
        b = pick_building(r)
        return f"Во сколько обойдётся {r.choice(['коробка', 'каркас', 'фундамент', 'стройка'])} {b.gen} {floors_phrase(r, b.floors)}?"

    def e6(r):
        b = pick_building(r)
        return f"{r.choice(['Оцените', 'Оцени', 'Прикинь'])} бюджет строительства {b.gen} {city(r)}"

    def e7(r):
        return f"Сметная стоимость с НДС, если прямые затраты {r.randint(1, 90)} млн?"

    def e8(r):
        return f"Стоимость земляных работ: котлован {r.randint(3, 60) * 100} м3"

    def e9(r):
        b = pick_building(r)
        return f"Сколько денег надо на {b.acc} {dims(r, b.kind)}, {r.choice(STRUCTS)}"

    def e10(r):
        return f"Смета на кровлю {r.randint(3, 40) * 100} м²{r.choice(['', ' с утеплением', ', плоская'])}"

    def e11(r):
        b = pick_building(r)
        return f"Какая цена квадратного метра для {b.gen} {floors_phrase(r, b.floors)}?"

    def e12(r):
        b = pick_building(r)
        return f"Посчитай смету после расчётов: {b.nom}, {city(r, 'nom')}, {r.choice(STRUCTS)}"

    def e13(r):
        return f"Стоимость армирования, {r.randint(5, 80)} т арматуры{r.choice(['', ' A500', ' класса А400'])}"

    def e14(r):
        b = pick_building(r)
        return f"Затраты на {r.choice(['фундаменты', 'кладку стен', 'перекрытия', 'кровлю'])} {b.gen} — сколько выйдет"

    return [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14]


def _doc_templates() -> list[Tpl]:
    def d1(r):
        b = pick_building(r)
        return _ask(r, f"Какие разделы проектной документации нужны для {b.gen}")

    def d2(r):
        code, name = r.choice(DOC_CODES)
        return _ask(r, r.choice([f"Что входит в раздел {code}", f"Что должно быть в разделе «{name}»",
                                 f"Состав раздела {code}"]))

    def d3(r):
        b = pick_building(r)
        return f"Сформируй перечень разделов ПД для {b.gen}"

    def d4(r):
        code, name = r.choice(DOC_CODES)
        return _ask(r, f"Какие чертежи нужны в {code} для {pick_building(r).gen}")

    def d5(r):
        b = pick_building(r)
        return f"Состав проектной документации на {b.acc} {floors_phrase(r, b.floors)}"

    def d6(r):
        topic = r.choice(["доступ инвалидов", "пожарная безопасность", "энергетический паспорт", "генплан",
                          "благоустройство", "организация строительства", "фундаменты", "инженерные сети", "смета"])
        return _ask(r, f"В каком разделе описывается {topic}")

    def d7(r):
        b = pick_building(r)
        return f"Какие документы подготовить для экспертизы {b.gen}?"

    def d8(r):
        return _ask(r, f"Что писать в пояснительной записке к проекту {pick_building(r).gen}")

    def d9(r):
        b = pick_building(r)
        return f"Список листов раздела КР для {b.gen}"

    def d10(r):
        return _ask(r, r.choice(["Какие разделы обязательны по составу проектной документации",
                                 "Структура проектной документации по Положению",
                                 "Сколько разделов в проектной документации",
                                 "Перечень томов для экспертизы"]))

    def d11(r):
        code, name = r.choice(DOC_CODES)
        b = pick_building(r)
        return _ask(r, f"Нужен ли раздел {code} для {b.gen}")

    def d12(r):
        b = pick_building(r)
        return f"Подготовь оглавление проектной документации на {b.acc}"

    def d13(r):
        code, name = r.choice(DOC_CODES)
        return f"Чек-лист содержимого раздела {code} ({name})"

    return [d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13]


def _oos_templates() -> list[Tpl]:
    def o1(r):
        return f"{r.choice(['Какая погода', 'Погода', 'Будет ли дождь', 'Сколько градусов'])} {r.choice(['завтра', 'сегодня', 'на выходных'])} {city(r)}?"

    def o2(r):
        return f"{r.choice(['Рецепт', 'Как приготовить', 'Как сварить'])} {r.choice(['борщ', 'плов', 'пельмени', 'сырники', 'суп'])} {r.choice(['', 'на 4 порции', 'быстро'])}".strip()

    def o3(r):
        return f"Переведи на {r.choice(['английский', 'немецкий', 'французский'])}: {r.choice(['доброе утро', 'несущая стена', 'добро пожаловать', 'план этажа'])}"

    def o4(r):
        return f"Напиши {r.choice(['код', 'функцию', 'скрипт'])} {r.choice(['сортировки', 'парсинга JSON', 'для бота в Telegram'])} на {r.choice(['Python', 'Java', 'Go'])}"

    def o5(r):
        return f"{r.choice(['Посоветуй', 'Порекомендуй'])} {r.choice(['фильм', 'сериал', 'книгу', 'игру'])} {r.choice(['на вечер', 'для отпуска', ''])}".strip()

    def o6(r):
        return f"Сколько стоит {r.choice(['квартира', 'однушка', 'аренда квартиры', 'участок'])} {city(r)}?"

    def o7(r):
        return r.choice(["Как оформить ипотеку", "Как получить налоговый вычет за квартиру", "Где взять кредит на ремонт",
                         "Какой банк выбрать для вклада"]) + r.choice(["?", ""])

    def o8(r):
        return f"{r.choice(['Какие обои выбрать для', 'Какой цвет стен подойдёт для', 'Как обставить'])} {r.choice(['спальни', 'гостиной', 'детской', 'кухни'])}"

    def o9(r):
        return f"{r.choice(['Кто выиграл', 'Когда начнётся', 'Счёт матча'])} {r.choice(['чемпионат мира', 'Лигу чемпионов', 'КХЛ'])}?"

    def o10(r):
        return f"Как {r.choice(['доехать до', 'долететь до', 'добраться в'])} {city(r, 'gen')}?"

    def o11(r):
        return r.choice(["Расскажи анекдот", "Напиши стихотворение про осень", "Сочини поздравление коллеге",
                         "Придумай имя для кота", "Напиши сказку про дракона"])

    def o12(r):
        return f"Как {r.choice(['установить', 'активировать', 'обновить'])} {r.choice(['Revit', 'AutoCAD', 'Windows', 'Office'])} на {r.choice(['Mac', 'ноутбук', 'новый компьютер'])}?"

    def o13(r):
        return r.choice(["Какие документы нужны для загранпаспорта", "Как получить водительские права",
                         "Какие справки нужны для детского сада", "Как прописаться в квартире"]) + "?"

    def o14(r):
        return f"Курс {r.choice(['доллара', 'евро', 'юаня', 'биткоина'])} на {r.choice(['сегодня', 'завтра', 'неделю'])}"

    return [o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14]


TEMPLATES: dict[str, list[Tpl]] = {
    "design_request": _design_templates(),
    "norms_question": _norms_templates(),
    "load_calculation": _load_templates(),
    "estimate_request": _estimate_templates(),
    "documentation_request": _doc_templates(),
    "out_of_scope": _oos_templates(),
}


def generate(seed: int = 17, per_class: int = 330) -> list[dict]:
    """Шаблонные примеры: [{"text", "intent", "template"}]. Повторы внутри шаблона убираются позже (build.py)."""
    rng = random.Random(seed)
    out: list[dict] = []
    for intent in sorted(TEMPLATES):
        tpls = TEMPLATES[intent]
        for k in range(per_class):
            t_idx = k % len(tpls)
            text = noisify(tpls[t_idx](rng), rng)
            out.append({"text": text, "intent": intent, "template": f"{intent}/{tpls[t_idx].__name__}"})
    return out
