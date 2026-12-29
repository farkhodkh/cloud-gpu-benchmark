"""Поведенческие тесты классификатора намерений (по мотивам CheckList, Ribeiro et al., 2020).

Метрика на test отвечает «насколько хорошо в среднем». Поведенческие тесты — «не ломается ли модель на
том, что мы считаем очевидным». Три типа:

    MFT (minimum functionality)  — простые однозначные примеры на каждый класс: должны быть верны;
    INV (invariance)             — возмущение, которое НЕ должно менять ответ: регистр, вежливое начало,
                                   опечатка, другой город, другое число;
    DIR (directional)            — изменение, которое должно СДВИНУТЬ вероятность к заданному классу
                                   («…и сколько это будет стоить» → выше P(estimate_request)).

Работает с любым классификатором, у которого есть .labels и .logits(texts) (IntentClassifierHF/ORT гл. 19,
pyfunc-модель из MLflow через обёртку). Тексты — свои, не из датасета: тест не должен совпадать с обучением.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

MFT: dict[str, list[str]] = {
    "norms_question": ["Какая минимальная ширина эвакуационного выхода по нормам?",
                       "Какое снеговое давление принимать для III снегового района?",
                       "Сколько нужно лифтов в двенадцатиэтажном жилом доме по нормам?",
                       "Какой минимальный защитный слой бетона для фундамента?"],
    "design_request": ["Спроектируй пятиэтажный жилой дом 60 на 15 метров в Казани",
                       "Нужен проект школы на 550 мест в Самаре",
                       "Разработай планировку офисного здания на 4 этажа",
                       "Сделай проект двухэтажного детского сада на 120 мест"],
    "load_calculation": ["Рассчитай нагрузку на ленточный фундамент дома из газобетона",
                         "Проверь несущую способность сваи при нагрузке 600 кН",
                         "Посчитай снеговую нагрузку на кровлю 24 на 12 м в IV районе",
                         "Определи нагрузку на колонну первого этажа от девяти этажей"],
    "estimate_request": ["Сколько будет стоить строительство склада 2000 м²?",
                         "Составь смету на монолитный каркас пятиэтажного дома",
                         "Посчитай стоимость кладки 300 м³ кирпича",
                         "Оцени бюджет строительства школы на 550 мест"],
    "documentation_request": ["Какие разделы входят в проектную документацию жилого дома?",
                              "Что должно быть в разделе АР?",
                              "Перечисли состав раздела КР",
                              "Какие чертежи нужны в разделе конструктивных решений?"],
    "out_of_scope": ["Какая погода завтра в Москве?",
                     "Посоветуй рецепт борща",
                     "Кто выиграл чемпионат мира по футболу?",
                     "Напиши стихотворение про осень"],
}

DIR: list[tuple[str, str, str]] = [   # (исходный текст, добавка, класс, вероятность которого должна вырасти)
    ("Спроектируй пятиэтажный жилой дом в Казани", " и посчитай, сколько он будет стоить", "estimate_request"),
    ("Нужен проект школы на 550 мест", " и рассчитай нагрузки на фундамент", "load_calculation"),
    ("Какая погода завтра в Москве?", " И какие требования норм к ширине лестниц?", "norms_question"),
    ("Сколько стоит кладка 300 м³ кирпича?", " Какой состав раздела смет в документации?", "documentation_request"),
    ("Рассчитай снеговую нагрузку на кровлю 24 на 12 м", ", а потом оцени стоимость кровли в рублях",
     "estimate_request"),
    ("Что должно быть в разделе АР?", " Спроектируй по нему трёхэтажный дом", "design_request"),
]


def _typo(text: str) -> str:
    """Опечатка: переставить две соседние буквы в середине самого длинного слова."""
    words = text.split()
    i = max(range(len(words)), key=lambda k: len(words[k]))
    w = words[i]
    if len(w) >= 6:
        m = len(w) // 2
        words[i] = w[:m - 1] + w[m] + w[m - 1] + w[m + 1:]
    return " ".join(words)


def _city(text: str) -> str:
    return re.sub(r"Казан[иья]|Самар[еаы]|Москв[еаы]", lambda m: {"К": "Перми", "С": "Омске", "М": "Твери"}[m[0][0]], text)


def _number(text: str) -> str:
    return re.sub(r"\d+", lambda m: str(int(m[0]) + 7), text)


INV_PERTURBATIONS = {
    "lower": str.lower,
    "polite": lambda t: "Подскажите, пожалуйста: " + t[0].lower() + t[1:],
    "typo": _typo,
    "city": _city,
    "number": _number,
    "punct": lambda t: t.rstrip("?.!") + "!!",
}


@dataclass
class SuiteResult:
    name: str
    n: int = 0
    passed: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return self.passed / self.n if self.n else 1.0


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def run_behavior(clf, max_failures: int = 5) -> dict:
    labels = list(clf.labels)
    out: dict[str, SuiteResult] = {}

    # MFT
    texts = [t for ts in MFT.values() for t in ts]
    gold = [c for c, ts in MFT.items() for _ in ts]
    probs = _softmax(clf.logits(texts))
    pred = [labels[i] for i in probs.argmax(-1)]
    r = out["MFT"] = SuiteResult("MFT")
    for t, g, p in zip(texts, gold, pred):
        r.n += 1
        r.passed += g == p
        if g != p and len(r.failures) < max_failures:
            r.failures.append(f"{t!r}: ждали {g}, получили {p}")

    # INV: ответ на возмущённый текст = ответ на исходный (а не эталон: проверяем устойчивость)
    for name, fn in INV_PERTURBATIONS.items():
        pairs = [(t, fn(t)) for t in texts if fn(t) != t]
        r = out[f"INV.{name}"] = SuiteResult(f"INV.{name}")
        if not pairs:
            continue
        pa = _softmax(clf.logits([b for _, b in pairs])).argmax(-1)
        base = {t: p for t, p in zip(texts, pred)}
        for (a, b), j in zip(pairs, pa):
            r.n += 1
            ok = base[a] == labels[j]
            r.passed += ok
            if not ok and len(r.failures) < max_failures:
                r.failures.append(f"{b!r}: {base[a]} → {labels[j]}")

    # DIR
    r = out["DIR"] = SuiteResult("DIR")
    p0 = _softmax(clf.logits([a for a, _, _ in DIR]))
    p1 = _softmax(clf.logits([a + add for a, add, _ in DIR]))
    for k, (a, add, target) in enumerate(DIR):
        j = labels.index(target)
        r.n += 1
        ok = p1[k, j] > p0[k, j]
        r.passed += ok
        if not ok and len(r.failures) < max_failures:
            r.failures.append(f"{a + add!r}: P({target}) {p0[k, j]:.3f} → {p1[k, j]:.3f}")

    total_n = sum(s.n for s in out.values())
    total_ok = sum(s.passed for s in out.values())
    return {"pass_rate": round(total_ok / total_n, 4), "n": total_n,
            "suites": {k: {"n": s.n, "pass_rate": round(s.rate, 4), "failures": s.failures} for k, s in out.items()}}


def format_behavior(rep: dict) -> str:
    lines = [f"{'набор':14} {'n':>4} {'пройдено':>9}"]
    for k, s in rep["suites"].items():
        lines.append(f"{k:14} {s['n']:>4} {s['pass_rate']:>9.1%}")
        lines += [f"    ✗ {f}" for f in s["failures"][:2]]
    lines.append(f"{'ИТОГО':14} {rep['n']:>4} {rep['pass_rate']:>9.1%}")
    return "\n".join(lines)
