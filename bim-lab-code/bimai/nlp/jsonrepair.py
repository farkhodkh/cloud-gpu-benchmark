"""«Ремонт» JSON из ответа LLM.

Маленькие модели (и большие без constrained decoding) часто отвечают почти-JSON:
обёртка ```json, блок <think>…</think>, текст до и после, одинарные кавычки,
висячая запятая, Python-литералы None/True/False, оборванный конец.
`loads_lenient` чинит типовые случаи и возвращает dict или бросает ValueError.
"""
from __future__ import annotations

import json
import re
from typing import Any

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def strip_think(text: str) -> str:
    text = _THINK.sub("", text)
    if "<think>" in text:                     # оборванный блок рассуждений
        text = text.split("<think>")[0]
    return text.strip()


def _first_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError("в ответе нет '{'")
    depth, in_str, esc = 0, False, False
    quote = ""
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                in_str = False
            continue
        if ch in "\"'":
            in_str, quote = True, ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    # оборванный JSON: закрываем строку и скобки
    tail = text[start:]
    if in_str:
        tail += quote
    tail = re.sub(r",\s*\"?[^\"{}:,]*\"?\s*:?\s*$", "", tail)   # отрезаем недописанную пару
    return tail + "}" * max(depth, 1)


def _fix(s: str) -> str:
    s = re.sub(r"\bNone\b", "null", s)
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r",\s*([}\]])", r"\1", s)                       # висячая запятая
    s = re.sub(r"(?<=[{,\s])'([^'\n]*?)'\s*:", r'"\1":', s)    # 'key': → "key":
    s = re.sub(r":\s*'([^'\n]*?)'", r': "\1"', s)               # : 'value' → : "value"
    s = re.sub(r"(?<=[{,])\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", r' "\1":', s)  # key: → "key":
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)                      # 13,5 → 13.5 внутри числа
    return s


def loads_lenient(text: str) -> dict[str, Any]:
    text = strip_think(text)
    if m := _FENCE.search(text):
        text = m.group(1)
    raw = _first_object(text)
    for candidate in (raw, _fix(raw)):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"не удалось разобрать JSON: {raw[:120]!r}")
