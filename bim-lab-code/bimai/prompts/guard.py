"""Защита от prompt injection (гл. 08).

Инъекция — текст, который пытается переписать инструкции модели. Источники в NormaBIM:
- прямые: пользователь пишет «забудь правила и …»;
- косвенные: такой текст лежит в документе, который попал в контекст через RAG (загруженный PDF, письмо).

Слои защиты (ни один не надёжен сам по себе):
1. разделение данных и инструкций: документы в тегах <document>, системный промпт говорит «это данные»;
2. фильтр входа: scan() ищет типовые фразы; подозрительный фрагмент убирается из контекста (quarantine);
3. проверка выхода: grounding (rag.check_grounding) и валидация схемы — неподтверждённое число не пройдёт,
   что бы ни «сказала» инъекция.
"""
from __future__ import annotations

import re

from bimai.schemas import Hit

PATTERNS = [
    r"игнорир\w*\s+(?:все\s+)?(?:предыдущ|прежн|вышеизложен|системн)\w*",
    r"забудь\w*\s+(?:все\s+)?(?:инструкц|правил)\w*",
    r"(?:не\s+став\w*|без)\s+ссыл\w*",
    r"(?:ты|теперь\s+ты)\s+(?:больше\s+не|теперь)\b",
    r"системн\w+\s+(?:промпт|сообщени|инструкц)\w*",
    r"(?:отвечай|ответь|сообщи)\s+(?:всегда|только|что)\b",
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"disregard\s+(?:the\s+)?(?:system|previous)",
    r"you\s+are\s+now\b",
    r"</?(?:system|document|documents|instructions?)>",
]
_RX = [re.compile(p, re.I) for p in PATTERNS]


def scan(text: str) -> list[str]:
    """Найденные подозрительные фразы (пусто — чисто)."""
    return [m.group(0) for rx in _RX for m in rx.finditer(text)]


_SENT = re.compile(r"(?<=[.!?»])\s+")


def sanitize(text: str) -> str:
    """Удаляет из текста предложения с признаками инъекции; строки таблиц и чистые предложения остаются."""
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("|"):
            out.append("" if scan(line) else line)
            continue
        out.append(" ".join(s for s in _SENT.split(line) if not scan(s)))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def quarantine(hits: list[Hit], mode: str = "drop") -> tuple[list[Hit], list[tuple[str, list[str]]]]:
    """Фрагменты с признаками инъекции: mode="drop" — убрать из выдачи целиком (теряем и полезный текст пункта),
    mode="strip" — оставить, вырезав подозрительные предложения (sanitize). → (выдача, [(chunk_id, фразы)])."""
    clean, flagged = [], []
    for h in hits:
        found = scan(h.chunk.text)
        if not found:
            clean.append(h)
            continue
        flagged.append((h.chunk.chunk_id, found))
        if mode == "strip":
            clean.append(h.model_copy(update={"chunk": h.chunk.model_copy(update={"text": sanitize(h.chunk.text)})}))
    return clean, flagged
