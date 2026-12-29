"""Выбор LLM по переменной LLM_BACKEND и детерминированная «извлекающая» заглушка для CPU-стенда.

    fake   → ExtractiveLLM: не генерирует, а выбирает из контекста предложение (или строку таблицы), больше
             всего похожее на вопрос, и ставит ссылку [UN-xx п. y]. Числа берутся из пункта как есть, поэтому
             grounding проходит по построению. Это базовая линия (baseline) для тестов, CI и Docker-образа
             без GPU, а не модель: на перефразированные вопросы и расчёты она отвечает плохо;
    hf     → HFLocalClient (гл. 07): Qwen3-0.6B в процессе через transformers (нужен torch);
    openai → OpenAICompatClient (гл. 07): vLLM / TensorRT-LLM (trtllm-serve) / NIM по OPENAI_BASE_URL.

ExtractiveLLM понимает три промпта реестра (гл. 08): norms_qa (ответ), build_spec (возвращает пустой список —
build_spec в режиме auto уходит в детерминированный fallback) и judge (правило: все числа ответа есть
в процитированных пунктах и есть ссылка).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from bimai.interfaces import LLMClient
from bimai.llm import FakeLLM, HFLocalClient, LLMConfigError, OpenAICompatClient
from bimai.rag import REFUSAL, ContextBlock, check_grounding, numbers_in, tokenize_ru

from .config import Settings

_DOC = re.compile(r'<document id="(UN-\d{2}) п\. ([\d.]+)">\s*(.*?)\s*</document>', re.S)
_DOC_V1 = re.compile(r"\[(UN-\d{2}) п\. ([\d.]+)\] (.*?)(?=\n\[UN-\d{2} п\.|\n\s*\nВопрос:|\Z)", re.S)
_SENT = re.compile(r"(?<=[.;:])\s+(?=[А-ЯA-Z(])")
_ROMAN = re.compile(r"\b(VIII|VII|VI|IV|V|III|II|I|Ia)\b")


def parse_blocks(text: str) -> list[ContextBlock]:
    """Пункты контекста из отрендеренного промпта (теги <document> версии 1.1.0 или «[UN-02 п. 6.2] …» 1.0.0)."""
    found = _DOC.findall(text) or _DOC_V1.findall(text)
    return [ContextBlock(f"[{d} п. {c}]", d, c, "", t.strip(), 0.0) for d, c, t in found]


def _last(pattern: str, text: str) -> str:
    m = re.findall(pattern, text)
    return m[-1].strip() if m else ""


def _units(block: ContextBlock) -> list[str]:
    """Кандидаты в ответ: предложения текста и строки таблиц. Строка таблицы идёт вместе с заголовком таблицы
    и шапкой: «Таблица 6.2 — Вес снегового покрова: Снеговой район I II …; Sg, кПа 0.5 1.0 …»."""
    out, table, caption = [], [], ""

    def flush() -> None:
        if table:
            head = table[0]
            rows = table[1:] or [""]
            out.extend(f"{caption + ': ' if caption else ''}{head}; {r}".rstrip("; ") for r in rows)
            table.clear()

    for line in block.text.splitlines():
        s = line.strip()
        if s.startswith("|"):
            if not re.fullmatch(r"\|[\s\-|:]+\|", s):
                table.append(" ".join(c.strip() for c in s.strip("|").split("|")))
            continue
        flush()
        if s.lower().startswith("таблица"):
            caption = s                                 # подпись таблицы — не ответ, а контекст её строк
            continue
        out += [x.strip() for x in _SENT.split(s) if len(x.strip()) > 15]
    flush()
    return out


def extractive_answer(question: str, blocks: list[ContextBlock], *, min_overlap: int = 2, cite: bool = True,
                      max_chars: int = 320) -> str:
    q = set(tokenize_ru(question, "stem"))
    q_roman = set(_ROMAN.findall(question))
    best, best_score, best_tag = "", 0.0, ""
    for rank, b in enumerate(blocks):
        for u in _units(b):
            toks = set(tokenize_ru(u, "stem"))
            overlap = len(q & toks)
            if overlap < min_overlap:
                continue
            score = (overlap / math.sqrt(len(toks) + 1) + 0.3 * len(q_roman & set(_ROMAN.findall(u)))
                     + 0.4 * bool(numbers_in(u)) - 0.02 * rank)     # вопрос о нормах обычно ждёт число
            if score > best_score:
                best, best_score, best_tag = u, score, b.tag
    if not best:
        return REFUSAL
    if len(best) > max_chars:
        best = best[:max_chars].rsplit(" ", 1)[0] + " …"
    return f"{best} {best_tag}" if cite else best


def rule_judge(answer: str, blocks: list[ContextBlock], question: str = "") -> dict[str, Any]:
    """Судья-правило: «верен», если все числа ответа есть в процитированных пунктах и ссылка есть."""
    if answer.strip() == REFUSAL:
        return {"faithful": True, "score": 3, "unsupported_claims": [], "comment": "отказ"}
    rep = check_grounding(answer, blocks, question=question)
    score = 5 if rep.ok else (2 if rep.has_citation else 1)
    return {"faithful": rep.ok, "score": score,
            "unsupported_claims": [str(x) for x in rep.unsupported_numbers] + rep.unknown_citations,
            "comment": rep.reason or "все числа подтверждены"}


class ExtractiveLLM(FakeLLM):
    """Детерминированный LLMClient для fake-бэкенда. cite=False — «неряшливая» версия без ссылок
    (нужна лабе 15.2, чтобы показать, как регрессионный барьер ловит падение citation rate)."""

    def __init__(self, *, cite: bool = True, min_overlap: int = 2, model: str = "extractive-fake"):
        self.cite, self.min_overlap = cite, min_overlap
        super().__init__(self._handle, model=model)

    def _handle(self, messages: list[dict[str, Any]], tools: Any = None) -> str:
        system = str(messages[0].get("content", "")) if messages else ""
        user = str(messages[-1].get("content", ""))
        if "Ты проверяешь ответы" in system:                                  # judge
            blocks = parse_blocks(user)
            return json.dumps(rule_judge(_last(r"Ответ системы:\s*(.*)", user), blocks,
                                         _last(r"Вопрос:\s*(.*)", user)), ensure_ascii=False)
        if "requirements" in system and "Тема:" in user:                       # build_spec → fallback
            return '{"requirements": []}'
        # norms_qa; при повторной генерации (гл. 06, regenerate) последнее сообщение — замечание проверки,
        # а вопрос и контекст — в одном из предыдущих сообщений пользователя
        qa = next((str(m.get("content", "")) for m in reversed(messages)
                   if m.get("role") == "user" and "Вопрос:" in str(m.get("content", ""))), "")
        if qa:
            return extractive_answer(_last(r"Вопрос:\s*(.*)", qa), parse_blocks(qa),
                                     min_overlap=self.min_overlap, cite=self.cite)
        return "{}"


def make_llm(settings: Settings) -> LLMClient:
    b = settings.llm_backend
    if b == "fake":
        return ExtractiveLLM()
    if b == "hf":
        return HFLocalClient(settings.llm_model)
    if b == "openai":
        if not settings.openai_base_url:
            raise LLMConfigError("LLM_BACKEND=openai: задайте OPENAI_BASE_URL, например http://vllm:8000/v1")
        return OpenAICompatClient(settings.llm_model, base_url=settings.openai_base_url, max_retries=3)
    raise LLMConfigError(f"неизвестный LLM_BACKEND={b!r}: ожидается fake | hf | openai")
