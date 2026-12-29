"""SFT-датасет «запрос → JSON слотов» для дообучения (гл. 10).

Источники обучающих примеров:
1. dev-часть эталона requests.jsonl (40 запросов, ручная разметка);
2. синтетика из шаблонов: случайные сочетания формулировок типа здания, этажности,
   размеров, площади, конструктивной системы, города в падеже, грунта, подвала;
   часть слотов случайно пропускается (→ null), иногда вносится опечатка.
holdout в обучение НЕ попадает никогда: `check_leakage` это проверяет.

Формат — стандартный prompt-completion для TRL SFTTrainer:
    prompt     = шаблон чата Qwen3 (system + user) с enable_thinking=False — ровно как при инференсе;
    completion = JSON + "<|im_end|>".
Лосс считается только по completion (completion_only_loss=True): модель учится отвечать,
а не повторять запрос.
"""
from __future__ import annotations

import json
import random
from typing import Any

from bimai.nlp.metrics import flat_gold, load_requests
from bimai.nlp.normalize import normalize
from bimai.nlp.rules import SLOTS

SYSTEM_FT = ("Извлеки параметры здания из запроса. Ответ — только JSON с ключами: in_scope, building_type, "
             "floors, floor_height_m, length_m, width_m, total_area_m2, apartments, structural_system, "
             "has_basement, city, soil. Нет в тексте — null.")

KEY_ORDER = ["in_scope", *SLOTS]


def target_json(slots: dict[str, Any], in_scope: bool) -> str:
    obj = {"in_scope": in_scope, **{k: slots.get(k) for k in SLOTS}}
    for k in ("length_m", "width_m", "total_area_m2", "floor_height_m"):
        if isinstance(obj[k], float) and obj[k].is_integer():
            obj[k] = int(obj[k])              # 36.0 → 36: короче и как пишут люди
    return json.dumps(obj, ensure_ascii=False)


# ---------------------------------------------------------------- шаблоны синтетики
BTYPES = {
    "residential": (["жилой дом", "многоквартирный жилой дом", "многоквартирный дом", "жилое здание", "ЖК",
                     "жилой комплекс"], (3, 25)),
    "private_house": (["частный дом", "коттедж", "индивидуальный жилой дом", "загородный дом", "дом для семьи"], (1, 3)),
    "office": (["офисное здание", "офис", "бизнес-центр", "административное здание", "БЦ"], (2, 12)),
    "school": (["школа", "здание школы", "общеобразовательная школа"], (2, 4)),
    "warehouse": (["склад", "складское здание", "логистический комплекс", "склад-холодильник"], (1, 2)),
}
WORDS = {1: "один", 2: "два", 3: "три", 4: "четыре", 5: "пять", 6: "шесть", 7: "семь", 8: "восемь", 9: "девять",
         10: "десять", 12: "двенадцать", 16: "шестнадцать"}
ADJ = {1: "одноэтажный", 2: "двухэтажный", 3: "трехэтажный", 4: "четырехэтажный", 5: "пятиэтажный",
       9: "девятиэтажный", 10: "десятиэтажный", 12: "двенадцатиэтажный", 16: "шестнадцатиэтажный"}
STRUCT = {
    "monolithic_frame": ["монолитный каркас", "монолит", "монолитный ж/б каркас", "каркас из монолитного железобетона"],
    "brick_walls": ["кирпич", "кирпичные стены", "из кирпича", "несущие кирпичные стены"],
    "precast_panels": ["панельный", "сборные панели", "сборный железобетон", "панели"],
    "steel_frame": ["металлокаркас", "стальной каркас", "каркас из металла", "металлический каркас"],
    None: ["газобетон", "брус", "деревянный", "из газоблоков"],
}
SOIL = {
    "loam": ["суглинок", "грунт суглинок", "на суглинках", "грунты суглинистые"],
    "sandy_loam": ["супесь", "грунт супесь", "на супесях", "супеси"],
    "clay": ["глина", "грунт глина", "на глинах", "глинистый грунт"],
    "sand": ["песок", "грунт песок", "на песке", "песчаный грунт"],
}
BASEMENT = {True: ["с подвалом", "подвал есть", "с цокольным этажом", "с подземным паркингом", "с техподпольем"],
            False: ["без подвала", "подвал не нужен", "подвал не требуется"]}
CITIES = {  # именительный, предложный
    "Москва": "Москве", "Санкт-Петербург": "Санкт-Петербурге", "Казань": "Казани", "Екатеринбург": "Екатеринбурге",
    "Новосибирск": "Новосибирске", "Краснодар": "Краснодаре", "Сочи": "Сочи", "Красноярск": "Красноярске",
    "Владивосток": "Владивостоке", "Мурманск": "Мурманске", "Тула": "Туле", "Пермь": "Перми", "Омск": "Омске",
    "Самара": "Самаре", "Уфа": "Уфе", "Воронеж": "Воронеже",
}
OFF_TOPIC = ["Какая завтра погода?", "Расскажи анекдот про строителей", "Переведи на английский: фундамент",
             "Сколько будет 17 умножить на 23?", "Напиши письмо начальнику об отпуске", "Как выучить Python?",
             "Посоветуй книгу на выходные", "Кто выиграл чемпионат мира по футболу?", "Как испечь пирог?",
             "Напиши стихи про кирпич", "Какой курс доллара?", "Сколько калорий в яблоке?"]
PREFIX = ["", "", "Нужен проект: ", "Запроектировать: ", "Требуется ", "Прошу подготовить проект — ", "Задача: "]


def _plural(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "этаж"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "этажа"
    return "этажей"


def _num(x: float, rng: random.Random) -> str:
    return (f"{x:g}").replace(".", ",") if rng.random() < 0.6 else f"{x:g}"


def _thousands(a: int, rng: random.Random) -> str:
    return f"{a:,}".replace(",", " ") if a >= 1000 and rng.random() < 0.5 else str(a)


def _typo(s: str, rng: random.Random) -> str:
    words = s.split()
    i = rng.randrange(len(words))
    w = words[i]
    if len(w) > 5:
        j = rng.randrange(1, len(w) - 1)
        words[i] = w[:j] + w[j + 1:]
    return " ".join(words)


def synth_example(rng: random.Random) -> tuple[str, dict[str, Any], bool]:
    if rng.random() < 0.06:
        return rng.choice(OFF_TOPIC), dict.fromkeys(SLOTS), False
    bt = rng.choice(list(BTYPES))
    names, (fmin, fmax) = BTYPES[bt]
    s: dict[str, Any] = dict.fromkeys(SLOTS)
    s["building_type"] = bt
    parts: list[str] = []
    head = rng.choice(names)
    if rng.random() < 0.85:
        n = rng.randint(fmin, fmax)
        s["floors"] = n
        style = rng.random()
        if style < 0.35:
            parts.append(f"{n} {_plural(n)}")
        elif style < 0.5:
            parts.append(f"{n} эт.")
        elif style < 0.65 and n in ADJ:
            head = f"{ADJ[n]} {head}" if not head.startswith(("школа", "ЖК", "БЦ")) else f"{head}, {ADJ[n]}"
        elif style < 0.8 and n in WORDS:
            parts.append(f"{WORDS[n]} {_plural(n)}")
        elif style < 0.9:
            parts.append(f"этажность {n}")
        else:
            parts.append(f"{n}-этажный")
    parts.insert(0, head)
    if rng.random() < 0.6:
        L = rng.choice(range(12, 97, 6)) if bt != "private_house" else rng.choice(range(8, 17))
        W = rng.choice([9, 10, 12, 12.5, 13.5, 14, 15, 16, 18, 21, 24]) if bt != "private_house" else rng.choice(range(6, 13))
        W = min(W, L)
        s["length_m"], s["width_m"] = float(L), float(W)
        a, b = (L, W) if rng.random() < 0.8 else (W, L)
        fmt = rng.choice(["{a}×{b} м", "{a}x{b}", "{a} на {b} м", "в плане {a} х {b} м", "размеры {a}м на {b}м",
                          "длина {a} м, ширина {b} м"])
        if fmt.startswith("длина"):
            a, b = max(L, W), min(L, W)
        parts.append(fmt.format(a=_num(a, rng), b=_num(b, rng)))
    if rng.random() < 0.3:
        base = (s["length_m"] or 30) * (s["width_m"] or 15) * (s["floors"] or 1)
        A = int(round(base * rng.uniform(0.75, 0.95), -1))
        s["total_area_m2"] = float(A)
        parts.append(rng.choice(["{A} м2", "{A} кв. м", "площадью {A} м²", "S={A} м²", "общая площадь {A} кв.м"])
                     .format(A=_thousands(A, rng)))
    if rng.random() < 0.25 and bt != "private_house":
        h = rng.choice([2.8, 3.0, 3.3, 3.6, 4.2]) if bt != "warehouse" else rng.choice([6.0, 7.2])
        s["floor_height_m"] = h
        parts.append(rng.choice(["высота этажа {h} м", "этаж {h} м"]).format(h=_num(h, rng)))
    if bt == "residential" and rng.random() < 0.25:
        k = rng.choice([24, 36, 45, 60, 72, 90, 120, 144])
        s["apartments"] = k
        parts.append(rng.choice([f"на {k} квартир", f"{k} квартир"]))
    if rng.random() < 0.75:
        st = rng.choice(list(STRUCT))
        s["structural_system"] = st
        parts.append(rng.choice(STRUCT[st]))
    if rng.random() < 0.35:
        b = rng.random() < 0.6
        s["has_basement"] = b
        parts.append(rng.choice(BASEMENT[b]))
    if rng.random() < 0.85:
        c = rng.choice(list(CITIES))
        s["city"] = c
        parts.append(rng.choice([f"в {CITIES[c]}", c, f"г. {c}", f"город {c}"]).replace("в Владивостоке", "во Владивостоке"))
    if rng.random() < 0.6:
        so = rng.choice(list(SOIL))
        s["soil"] = so
        parts.append(rng.choice(SOIL[so]))
    rest = parts[1:]
    rng.shuffle(rest)
    text = rng.choice(PREFIX) + ", ".join([parts[0], *rest])
    if rng.random() < 0.3:
        text = text.lower()
    if rng.random() < 0.1:
        text = _typo(text, rng)
    return text[0].upper() + text[1:] if rng.random() < 0.7 else text, s, True


def check_leakage(train_texts: list[str], holdout_texts: list[str], jaccard: float = 0.8) -> list[tuple[str, str]]:
    """Пары (train, holdout), совпадающие после нормализации или с близким набором слов."""
    hs = [(h, set(normalize(h).split())) for h in holdout_texts]
    bad = []
    for t in train_texts:
        tw = set(normalize(t).split())
        for h, hw in hs:
            if normalize(t) == normalize(h) or len(tw & hw) / max(len(tw | hw), 1) >= jaccard:
                bad.append((t, h))
    return bad


def build_examples(n_synth: int = 400, dev_copies: int = 2, seed: int = 0) -> list[dict[str, Any]]:
    """Список {"text", "slots", "in_scope", "source"} без шаблона чата."""
    rng = random.Random(seed)
    out = []
    for r in load_requests("dev"):
        for _ in range(dev_copies):
            out.append({"text": r["text"], "slots": flat_gold(r), "in_scope": r["in_scope"], "source": "dev"})
    seen = set()
    while sum(e["source"] == "synth" for e in out) < n_synth:
        text, slots, scope = synth_example(rng)
        if text in seen:
            continue
        seen.add(text)
        out.append({"text": text, "slots": slots, "in_scope": scope, "source": "synth"})
    rng.shuffle(out)
    leaks = check_leakage([e["text"] for e in out], [r["text"] for r in load_requests("holdout")])
    if leaks:
        raise ValueError(f"утечка holdout в обучение: {leaks[:3]}")
    return out


def to_prompt_completion(examples: list[dict[str, Any]], tokenizer, system: str = SYSTEM_FT) -> list[dict[str, str]]:
    rows = []
    for e in examples:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": e["text"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        rows.append({"prompt": prompt, "completion": target_json(e["slots"], e["in_scope"]) + tokenizer.eos_token})
    return rows
