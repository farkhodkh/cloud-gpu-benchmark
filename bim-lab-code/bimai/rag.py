"""RAG по нормам (гл. 06): поиск → реранкинг → контекст → LLM → ответ со ссылками → проверка.

    bm25  = Bm25Retriever(chunks)                                 # лексический поиск, русская морфология
    dense = DenseRetriever(E5Embedder(), FaissStore(384), chunks)  # плотный поиск
    hyb   = HybridRetriever([dense, bm25])                         # слияние Reciprocal Rank Fusion
    best  = RerankingRetriever(hyb, Reranker())                    # cross-encoder поверх top-20
    rag   = RagPipeline(best, llm)
    ans   = rag.answer("Какой вес снегового покрова для IV района?")
    ans.text, ans.citations, ans.grounding.ok

Формат ссылки в ответе: [UN-02 п. 6.2]. Проверка обоснованности (grounding): каждое число ответа должно
встречаться в тексте процитированного пункта (или в вопросе). Не прошло — ответ помечается и, если включено,
перегенерируется с подсказкой; LLM никогда не «придумывает» нагрузку молча.

build_spec(request, llm, retriever) собирает ProjectSpec: темы → запросы → поиск → требования с Citation.
Значения из закреплённых таблиц (снег, ветер, полезные, R0, промерзание, R0тр) при слабой LLM берутся
детерминированно прямо из текста найденных пунктов (fallback).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, Field

from .interfaces import Embedder, LLMClient, Retriever, VectorStore
from .schemas import (Chunk, Citation, DocSection, Hit, ProjectRequest, ProjectSpec, Requirement)

# ------------------------------------------------------------------ русская токенизация для BM25

_WORD = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[a-zа-яё]+(?:-[a-zа-яё0-9]+)*", re.I)
STOPWORDS = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне
было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять
уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто
чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем
чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти
нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой
им более всегда конечно всю между какие каком какое какую какой сколько ли нужно надо""".split())


@lru_cache(maxsize=1)
def _snowball():
    try:
        import snowballstemmer
        return snowballstemmer.stemmer("russian")
    except ImportError:
        return None


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3            # pip install pymorphy3 (словарь OpenCorpora, ~15 МБ)
    return pymorphy3.MorphAnalyzer()


_SUFFIXES = sorted("""ами ями ого его ому ему ыми ими ой ей ий ый ая яя ое ее ые ие ую юю ом ем ах ях ов ев ам ям
ой ою ею ть ти ет ит ут ют ат ят ешь ишь а я о е ы и у ю ь""".split(), key=len, reverse=True)


def light_stem(word: str) -> str:
    """Запасной стеммер без зависимостей: отрезает одно типичное окончание (слова длиннее 4 букв)."""
    if len(word) <= 4 or not word.isalpha():
        return word
    for s in _SUFFIXES:
        if word.endswith(s) and len(word) - len(s) >= 3:
            return word[: -len(s)]
    return word


@lru_cache(maxsize=200_000)
def _norm_word(w: str, mode: str) -> str:
    if mode == "lemma":
        return _morph().parse(w)[0].normal_form
    if mode == "stem":
        st = _snowball()
        return st.stemWord(w) if st is not None else light_stem(w)
    return w


def tokenize_ru(text: str, mode: Literal["none", "stem", "lemma"] = "stem", *, drop_stop: bool = True) -> list[str]:
    """Слова в нижнем регистре + числа как есть ("2.5" и "2,5" → "2.5"). mode: none | stem (Snowball) |
    lemma (pymorphy3: «нагрузки» → «нагрузка»). Римские цифры районов (iv, viii) сохраняются."""
    out = []
    for m in _WORD.finditer(text.lower().replace("ё", "е")):
        w = m.group(0)
        if w[0].isdigit():
            out.append(w.replace(",", "."))
        elif not (drop_stop and w in STOPWORDS):
            out.append(_norm_word(w, mode))
    return out


# ------------------------------------------------------------------ ретриверы


def _filter_chunks(chunks: list[Chunk], where: dict[str, Any] | None) -> list[int]:
    from .store import matches
    return [i for i, c in enumerate(chunks) if matches(c, where)]


class Bm25Retriever:
    """BM25 Okapi (rank-bm25) по токенам tokenize_ru. Хорош на точных словах и числах: «IV район», «B25»."""

    def __init__(self, chunks: list[Chunk], *, mode: Literal["none", "stem", "lemma"] = "stem",
                 k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.mode = mode
        self.bm25 = BM25Okapi([tokenize_ru(c.text, mode) for c in chunks], k1=k1, b=b)

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize_ru(query, self.mode))
        idx = _filter_chunks(self.chunks, where) if where else range(len(self.chunks))
        best = sorted(idx, key=lambda i: -scores[i])[:k]
        return [Hit(chunk=self.chunks[i], score=float(scores[i]), source="bm25") for i in best if scores[i] > 0]


class DenseRetriever:
    """Плотный поиск: Embedder (гл. 04) + VectorStore (гл. 05). chunks передаются — сразу индексируются."""

    def __init__(self, embedder: Embedder, store: VectorStore, chunks: list[Chunk] | None = None):
        self.embedder = embedder
        self.store = store
        if chunks:
            self.store.add(chunks, embedder.encode([c.text for c in chunks], "passage"))

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]:
        q = self.embedder.encode([query], "query")[0]
        return [h.model_copy(update={"source": "dense"}) for h in self.store.search(q, k, where)]


def rrf_fuse(rankings: list[list[Hit]], *, k_rrf: int = 60, weights: list[float] | None = None) -> list[Hit]:
    """Reciprocal Rank Fusion: score(d) = Σ w_i / (k_rrf + rank_i(d)). Шкалы оценок не важны — только ранги."""
    weights = weights or [1.0] * len(rankings)
    score: dict[str, float] = {}
    chunk: dict[str, Chunk] = {}
    for w, hits in zip(weights, rankings):
        for rank, h in enumerate(hits, start=1):
            score[h.chunk.chunk_id] = score.get(h.chunk.chunk_id, 0.0) + w / (k_rrf + rank)
            chunk[h.chunk.chunk_id] = h.chunk
    order = sorted(score, key=lambda cid: -score[cid])
    return [Hit(chunk=chunk[c], score=score[c], source="hybrid") for c in order]


class HybridRetriever:
    """Гибрид: каждый ретривер отдаёт fetch_k кандидатов, списки сливаются RRF."""

    def __init__(self, retrievers: list[Retriever], *, fetch_k: int = 30, k_rrf: int = 60,
                 weights: list[float] | None = None):
        self.retrievers, self.fetch_k, self.k_rrf, self.weights = retrievers, fetch_k, k_rrf, weights

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]:
        lists = [r.retrieve(query, max(k, self.fetch_k), where) for r in self.retrievers]
        return rrf_fuse(lists, k_rrf=self.k_rrf, weights=self.weights)[:k]


class Reranker:
    """Cross-encoder: пара (вопрос, фрагмент) → релевантность. Точнее bi-encoder, но O(кандидатов) прогонов,
    поэтому ставится вторым этапом поверх 20–50 кандидатов."""

    def __init__(self, model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", device: str | None = None,
                 max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)

    def rerank(self, query: str, hits: list[Hit], top_k: int | None = None) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.chunk.text) for h in hits], batch_size=32, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        out = [Hit(chunk=hits[i].chunk, score=float(scores[i]), source="rerank") for i in order]
        return out[:top_k] if top_k else out


class RerankingRetriever:
    def __init__(self, base: Retriever, reranker: Reranker, *, fetch_k: int = 20):
        self.base, self.reranker, self.fetch_k = base, reranker, fetch_k

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]:
        return self.reranker.rerank(query, self.base.retrieve(query, self.fetch_k, where), top_k=k)


# ------------------------------------------------------------------ переписывание запроса


def expand_queries(llm: LLMClient, query: str, n: int = 3) -> list[str]:
    """Multi-query: LLM перефразирует вопрос n способами (синонимы, термины норм). Возвращает [исходный, ...]."""
    msgs = [{"role": "system", "content": "Ты переформулируешь вопросы о строительных нормах для поиска. "
                                          "Выведи только варианты, по одному в строке, без нумерации."},
            {"role": "user", "content": f"Дай {n} разные формулировки вопроса, используя термины норм:\n{query}"}]
    text = llm.chat(msgs, temperature=0.0, max_tokens=200).text
    lines = [re.sub(r"^[\s\-\d.)•]+", "", ln).strip() for ln in text.splitlines()]
    return [query] + [ln for ln in lines if len(ln) > 5][:n]


def hyde_passage(llm: LLMClient, query: str) -> str:
    """HyDE: LLM пишет гипотетический пункт нормы; ищем по его эмбеддингу (похож на ответ, а не на вопрос).
    Числа в таком тексте могут быть выдуманы — он нужен только для поиска, в ответ не идёт."""
    msgs = [{"role": "system", "content": "Напиши короткий пункт строительной нормы (2–3 предложения), "
                                          "который отвечал бы на вопрос. Без вступлений."},
            {"role": "user", "content": query}]
    return llm.chat(msgs, temperature=0.0, max_tokens=160).text


class MultiQueryRetriever:
    """Ищет по нескольким формулировкам (и, по желанию, по HyDE-тексту) и сливает результаты RRF."""

    def __init__(self, base: Retriever, llm: LLMClient, *, n: int = 3, hyde: bool = False, fetch_k: int = 20):
        self.base, self.llm, self.n, self.hyde, self.fetch_k = base, llm, n, hyde, fetch_k

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]:
        queries = expand_queries(self.llm, query, self.n)
        if self.hyde:
            queries.append(hyde_passage(self.llm, query))
        return rrf_fuse([self.base.retrieve(q, self.fetch_k, where) for q in queries])[:k]


# ------------------------------------------------------------------ контекст и ссылки

CITE_RE = re.compile(r"\[\s*(UN-\d{2})\s*,?\s*п\.?\s*(\d+(?:\.\d+)*)\s*\]")


def cite_tag(chunk: Chunk) -> str:
    return f"[{chunk.doc_id} п. {chunk.clause_ids[0]}]" if chunk.clause_ids else f"[{chunk.doc_id}]"


def approx_tokens(text: str) -> int:
    """Грубая оценка: ~3 символа кириллицы на токен у BPE-токенизаторов Qwen/Llama."""
    return max(1, len(text) // 3)


def _body(chunk: Chunk) -> str:
    """Текст фрагмента без строки-заголовка, которую добавляет chunk_by_clause."""
    first, _, rest = chunk.text.partition("\n")
    return rest.strip() if first.startswith(chunk.doc_id) and rest else chunk.text


@dataclass
class ContextBlock:
    tag: str            # "[UN-02 п. 6.2]"
    doc_id: str
    clause_id: str
    section: str
    text: str
    score: float


def build_context(hits: list[Hit], *, budget_tokens: int = 1500,
                  count_tokens: Callable[[str], int] = approx_tokens) -> list[ContextBlock]:
    """Фрагменты по убыванию релевантности, без дублей, пока помещаются в бюджет токенов.
    Фрагмент, который не влезает целиком, пропускается (обрезанная таблица хуже, чем никакой)."""
    out, used, seen = [], 0, set()
    for h in hits:
        c = h.chunk
        if c.chunk_id in seen:
            continue
        body = _body(c)
        cost = count_tokens(body) + 12
        if used + cost > budget_tokens:
            continue
        seen.add(c.chunk_id)
        used += cost
        out.append(ContextBlock(cite_tag(c), c.doc_id, c.clause_ids[0] if c.clause_ids else "",
                                str(c.meta.get("section", "")), body, h.score))
    return out


def extract_citations(text: str) -> list[Citation]:
    seen, out = set(), []
    for doc, cl in CITE_RE.findall(text):
        if (doc, cl) not in seen:
            seen.add((doc, cl))
            out.append(Citation(doc_id=doc, clause_id=cl))
    return out


# ------------------------------------------------------------------ проверка обоснованности

_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")
_NOT_VALUES = [CITE_RE, re.compile(r"UN-\d{2}"), re.compile(r"(?:п\.|пункт[а-я]*|табл\.|таблиц[а-я]*|раздел[а-я]*)\s*"
                                                             r"\d+(?:\.\d+)*", re.I)]


def numbers_in(text: str) -> set[float]:
    for rx in _NOT_VALUES:
        text = rx.sub(" ", text)
    out = set()
    for m in _NUM.findall(text):
        try:
            out.add(round(float(m.replace(",", ".")), 6))
        except ValueError:
            pass
    return out


@dataclass
class GroundingReport:
    ok: bool
    numbers: list[float]
    unsupported_numbers: list[float]
    unknown_citations: list[str]        # ссылки на пункты, которых не было в контексте
    has_citation: bool
    reason: str = ""


def check_grounding(answer: str, blocks: list[ContextBlock], *, question: str = "",
                    allowed_numbers: set[float] | None = None, require_citation: bool = True) -> GroundingReport:
    """Каждое число ответа должно быть в тексте процитированного пункта (или в вопросе / allowed_numbers).
    Ссылка на пункт, которого нет в контексте, — тоже ошибка (модель выдумала источник)."""
    by_tag = {(b.doc_id, b.clause_id): b for b in blocks}
    cits = extract_citations(answer)
    unknown = [f"{c.doc_id} п. {c.clause_id}" for c in cits if (c.doc_id, c.clause_id) not in by_tag]
    cited_text = " ".join(by_tag[(c.doc_id, c.clause_id)].text for c in cits if (c.doc_id, c.clause_id) in by_tag)
    support = numbers_in(cited_text) | numbers_in(question) | (allowed_numbers or set())
    nums = sorted(numbers_in(answer))
    bad = [x for x in nums if x not in support]
    reasons = []
    if bad:
        reasons.append(f"числа без опоры в процитированных пунктах: {bad}")
    if unknown:
        reasons.append(f"ссылки вне контекста: {unknown}")
    if require_citation and nums and not cits:
        reasons.append("в ответе есть числа, но нет ни одной ссылки")
    return GroundingReport(ok=not reasons, numbers=nums, unsupported_numbers=bad, unknown_citations=unknown,
                           has_citation=bool(cits), reason="; ".join(reasons))


# ------------------------------------------------------------------ пайплайн вопрос → ответ

REFUSAL = "В найденных пунктах норм ответа нет."


@dataclass
class RagAnswer:
    question: str
    text: str
    citations: list[Citation]
    hits: list[Hit]
    context: list[ContextBlock]
    grounding: GroundingReport
    attempts: int = 1
    latency_s: dict[str, float] = field(default_factory=dict)
    prompt_id: str = ""


class RagPipeline:
    """retrieve → build_context → промпт (реестр гл. 08, шаблон norms_qa) → LLM → ссылки → grounding.

    regenerate=True: если проверка не пройдена, LLM получает ответ обратно с перечнем ошибок и ещё одну попытку.
    """

    def __init__(self, retriever: Retriever, llm: LLMClient, *, k: int = 5, budget_tokens: int = 1500,
                 prompt_id: str = "norms_qa", prompt_version: str | None = None, regenerate: bool = True,
                 max_tokens: int = 300, count_tokens: Callable[[str], int] = approx_tokens):
        from .prompts import get_registry

        self.retriever, self.llm, self.k, self.budget = retriever, llm, k, budget_tokens
        self.prompt = get_registry().get(prompt_id, prompt_version)
        self.regenerate, self.max_tokens, self.count_tokens = regenerate, max_tokens, count_tokens

    def answer(self, question: str, *, where: dict[str, Any] | None = None,
               hits: list[Hit] | None = None) -> RagAnswer:
        t0 = time.perf_counter()
        hits = hits if hits is not None else self.retriever.retrieve(question, self.k, where)
        t1 = time.perf_counter()
        blocks = build_context(hits, budget_tokens=self.budget, count_tokens=self.count_tokens)
        messages = self.prompt.render(question=question, context=blocks).messages
        res = self.llm.chat(messages, temperature=0.0, max_tokens=self.max_tokens)
        text = _clean(res.text)
        rep = check_grounding(text, blocks, question=question) if text != REFUSAL else _refusal_report()
        attempts = 1
        if not rep.ok and self.regenerate:
            attempts = 2
            fix = (f"Проверка ответа не пройдена: {rep.reason}. Перепиши ответ: используй только числа из "
                   f"пунктов контекста и ставь ссылку вида [UN-02 п. 6.2] после каждого числа. "
                   f"Если ответа в пунктах нет — ответь: «{REFUSAL}»")
            res = self.llm.chat(messages + [{"role": "assistant", "content": text}, {"role": "user", "content": fix}],
                                temperature=0.0, max_tokens=self.max_tokens)
            text = _clean(res.text)
            rep = check_grounding(text, blocks, question=question) if text != REFUSAL else _refusal_report()
        t2 = time.perf_counter()
        return RagAnswer(question, text, extract_citations(text), hits, blocks, rep, attempts,
                         {"retrieve": t1 - t0, "generate": t2 - t1}, f"{self.prompt.id}@{self.prompt.version}")


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return REFUSAL if REFUSAL.rstrip(".") in text and len(text) < len(REFUSAL) + 40 else text


def _refusal_report() -> GroundingReport:
    return GroundingReport(True, [], [], [], False, "отказ: ответа в контексте нет")


# ------------------------------------------------------------------ метрики поиска


def retrieval_metrics(ranked_ids: list[list[str]], gold_ids: list[set[str]], ks: tuple[int, ...] = (1, 5)) -> dict:
    """recall@k (доля эталонных пунктов в top-k), hit@k, MRR по первому эталонному пункту."""
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = float(np.mean([len(set(r[:k]) & g) / len(g) for r, g in zip(ranked_ids, gold_ids)]))
        out[f"hit@{k}"] = float(np.mean([bool(set(r[:k]) & g) for r, g in zip(ranked_ids, gold_ids)]))
    rr = []
    for r, g in zip(ranked_ids, gold_ids):
        rr.append(next((1.0 / (i + 1) for i, c in enumerate(r) if c in g), 0.0))
    out["mrr"] = float(np.mean(rr))
    return out


# ------------------------------------------------------------------ build_spec: запрос → ProjectSpec


class TopicRequirements(BaseModel):
    """Схема ответа LLM для одной темы."""
    requirements: list[Requirement] = Field(default_factory=list)


@dataclass
class Topic:
    key: str
    title: str                                      # = Requirement.topic
    queries: list[str]
    doc: str                                        # основной документ (для целевого поиска)
    units: tuple[str, ...] = ()                     # допустимые единицы value ("" — безразмерный коэффициент)


SOIL_RU = {"sand": "Песок", "sandy_loam": "Супесь", "loam": "Суглинок", "clay": "Глина"}
HEAVING = {"sandy_loam", "loam", "clay"}
LIVE_ROW = {"residential": "Квартиры", "private_house": "Квартиры", "office": "офисы", "school": "Классы",
            "warehouse": "Склады"}


def spec_topics(req: ProjectRequest) -> list[Topic]:
    city = req.site.city or "город строительства"
    soil = SOIL_RU.get(req.site.soil or "", "грунт").lower()
    use = {"residential": "квартиры жилых зданий", "office": "служебные помещения офисы",
           "school": "классы школ", "warehouse": "склады"}.get(str(req.building_type or "residential"),
                                                               "квартиры жилых зданий")
    t = [
        Topic("climate", "климат", [f"снеговой и ветровой район нормативная глубина промерзания {city}"],
              "UN-02", ("м",)),
        Topic("snow", "снеговая нагрузка", ["вес снегового покрова Sg по снеговым районам",
                                            "коэффициент надёжности для снеговой нагрузки",
                                            "коэффициент μ для плоских покрытий уклон 12"], "UN-02", ("кПа", "")),
        Topic("wind", "ветровая нагрузка", ["нормативное ветровое давление w0 по ветровым районам",
                                            "коэффициент надёжности по нагрузке для ветровой нагрузки"], "UN-02", ("кПа", "")),
        Topic("live", "полезная нагрузка", [f"нормативная полезная нагрузка на перекрытия {use}",
                                            "коэффициент надёжности для полезных нагрузок"], "UN-02", ("кПа", "")),
        Topic("floor_height", "высота этажа", ["высота этажа жилого здания от пола до пола",
                                               "высота от пола до потолка жилых комнат"], "UN-01", ("м",)),
        Topic("lifts", "лифты", ["число лифтов при отметке пола верхнего этажа"], "UN-01", ("шт", "", "м")),
        Topic("fire", "эвакуация", ["число эвакуационных выходов с этажа секции",
                                    "ширина и высота эвакуационного выхода",
                                    "незадымляемые лестничные клетки высота здания"], "UN-06", ("м", "м²", "")),
        Topic("foundation", "глубина заложения", [f"глубина заложения фундаментов {soil} промерзание",
                                                  "глубина заложения в песках"], "UN-03", ("м",)),
        Topic("soil", "основание", [f"расчётное сопротивление грунта R0 {soil}",
                                    "формула расчётного сопротивления R ширина и глубина"], "UN-03", ("кПа",)),
        Topic("concrete", "конструкции ж/б", ["минимальная толщина монолитных плит перекрытий",
                                              "минимальное сечение колонн каркаса",
                                              "класс бетона для колонн многоэтажных зданий"], "UN-04", ("м", "мм", "")),
        Topic("thermal", "тепловая защита", [f"требуемое сопротивление теплопередаче наружных стен {city}"], "UN-09", ("м²·°С/Вт",)),
        Topic("docs", "состав документации", ["состав разделов проектной документации"], "UN-07"),
    ]
    if str(req.building_type) not in ("residential", "None"):
        t = [x for x in t if x.key != "lifts"]
    return t


# --- разбор текста пунктов (детерминированно)


def md_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|") and not re.fullmatch(r"\|[\s\-|:]+\|", line):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def _num(s: str) -> float | None:
    m = re.search(r"\d+(?:[.,]\d+)?", s)
    return float(m.group(0).replace(",", ".")) if m else None


class ClauseBook:
    """Пункты, найденные для одной темы, плюс целевой довыбор: book.get("UN-02", "6.2", "запрос")."""

    def __init__(self, retriever: Retriever, hits: list[Hit]):
        self.retriever = retriever
        self.by_id: dict[tuple[str, str], Chunk] = {}
        self.add(hits)

    def add(self, hits: list[Hit]) -> None:
        for h in hits:
            for cl in h.chunk.clause_ids:
                self.by_id.setdefault((h.chunk.doc_id, cl), h.chunk)

    def find(self, doc: str, contains: str, query: str, also: str = "") -> Chunk | None:
        """Пункт документа doc, содержащий строки contains (и also); если среди найденного нет — ищем ещё
        раз с фильтром doc_id."""
        for attempt in range(2):
            for (d, _), c in self.by_id.items():
                if d == doc and contains in c.text and also in c.text:
                    return c
            if attempt == 0:
                self.add(self.retriever.retrieve(query, 8, {"doc_id": doc}))
        return None


def _cit(chunk: Chunk, quote: str = "") -> Citation:
    return Citation(doc_id=chunk.doc_id, clause_id=chunk.clause_ids[0], quote=quote[:120])


def _table_lookup(chunk: Chunk, row_key: str) -> list[str] | None:
    for r in md_rows(chunk.text):
        if r and row_key.lower() in r[0].lower():
            return r
    return None


def _district_value(chunk: Chunk, district: str) -> float | None:
    """Таблица «район → значение» в две строки: | Снеговой район | I | II | … и | Sg, кПа | 0.5 | …"""
    rows = md_rows(chunk.text)
    for i in range(len(rows) - 1):
        if district in rows[i][1:]:
            j = rows[i].index(district)
            return _num(rows[i + 1][j])
    return None


def _after(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1).replace(",", ".")) if m else None


def deterministic_requirements(req: ProjectRequest, topic: Topic, book: ClauseBook,
                               state: dict[str, Any]) -> tuple[list[Requirement], list[str], list[str]]:
    """Требования темы, значения — прямо из текста найденных пунктов. → (требования, допущения, вопросы)."""
    R, A, Q = [], [], []
    city, soil = req.site.city, req.site.soil
    floors = req.floors or 1
    h_floor = req.floor_height_m
    k = topic.key
    if k == "climate":
        c = book.find("UN-02", f"| {city} |", f"климатические данные городов {city}") if city else None
        row = _table_lookup(c, city) if c else None
        if row:
            state.update(snow_district=row[1], wind_district=row[2], frost_depth=_num(row[3]), climate_chunk=c)
            R.append(Requirement(topic="климат", statement=f"{city}: снеговой район {row[1]}, ветровой район {row[2]}, "
                                 f"нормативная глубина промерзания {row[3]} м", value=_num(row[3]), unit="м",
                                 citations=[_cit(c, "| ".join(row))]))
        else:
            state.update(snow_district=req.site.snow_district, wind_district=req.site.wind_district,
                         frost_depth=req.site.frost_depth_m)
            Q.append(f"Город «{city}» не найден в таблице климатических данных: уточните снеговой и ветровой районы "
                     "и глубину промерзания по действующим картам.")
    elif k == "snow" and state.get("snow_district"):
        sd = state["snow_district"]
        c = book.find("UN-02", "Sg, кПа", "вес снегового покрова Sg по снеговым районам")
        g = book.find("UN-02", "для снеговой нагрузки", "коэффициент надёжности снеговой нагрузки")
        mu = book.find("UN-02", "μ = 1", "плоские покрытия уклон 12 μ")
        if c and (sg := _district_value(c, sd)) is not None:
            cits = [_cit(c, f"район {sd}: Sg = {sg}")] + ([_cit(state["climate_chunk"])] if state.get("climate_chunk") else [])
            R.append(Requirement(topic=topic.title, statement=f"Вес снегового покрова для {sd} района Sg = {sg} кПа; "
                                 "для плоской кровли S0 = Sg", value=sg, unit="кПа", citations=cits))
        if g and (gf := _after(g.text, r"равным (\d+[.,]\d+)")):
            R.append(Requirement(topic=topic.title, statement=f"Коэффициент надёжности снеговой нагрузки γf = {gf}",
                                 value=gf, citations=[_cit(g)]))
        if mu:
            R.append(Requirement(topic=topic.title, statement="Плоская кровля (уклон ≤ 12°): μ = 1, ce = ct = 1",
                                 value=1.0, citations=[_cit(mu, "μ = 1")]))
            A.append("Кровля плоская, уклон не более 12°; снеговые мешки не рассматриваются")
    elif k == "wind" and state.get("wind_district"):
        wd = state["wind_district"]
        c = book.find("UN-02", "w0, кПа", "нормативное ветровое давление w0 по ветровым районам")
        g = book.find("UN-02", "для ветровой нагрузки", "коэффициент надёжности ветровой нагрузки")
        if c and (w0 := _district_value(c, wd)) is not None:
            R.append(Requirement(topic=topic.title, statement=f"Нормативное ветровое давление для района {wd} "
                                 f"w0 = {w0} кПа", value=w0, unit="кПа", citations=[_cit(c, f"район {wd}: w0 = {w0}")]))
        if g and (gf := _after(g.text, r"равным (\d+[.,]\d+)")):
            R.append(Requirement(topic=topic.title, statement=f"Коэффициент надёжности ветровой нагрузки γf = {gf}",
                                 value=gf, citations=[_cit(g)]))
    elif k == "live":
        key = LIVE_ROW.get(str(req.building_type or "residential"), "Квартиры")
        c = book.find("UN-02", "Нормативные полезные нагрузки", "нормативные полезные нагрузки на перекрытия")
        g = book.find("UN-02", "при нормативном значении менее", "коэффициент надёжности полезные нагрузки")
        if c and (row := _table_lookup(c, key)):
            q = _num(row[1])
            R.append(Requirement(topic=topic.title, statement=f"{row[0]} — нормативная полезная нагрузка {q} кПа",
                                 value=q, unit="кПа", citations=[_cit(c, " | ".join(row))]))
            if key == "Квартиры" and (cor := _table_lookup(c, "Коридоры")):
                R.append(Requirement(topic=topic.title, statement=f"{cor[0]} — {_num(cor[1])} кПа",
                                     value=_num(cor[1]), unit="кПа", citations=[_cit(c, " | ".join(cor))]))
            if g and q is not None:
                lo = re.search(r"(\d+[.,]\d+) при нормативном значении менее (\d+[.,]\d+)", g.text)
                hi = re.search(r"(\d+[.,]\d+) при нормативном значении \d+[.,]\d+ кПа и более", g.text)
                if lo and hi:
                    thr = float(lo.group(2))
                    gf = float(lo.group(1)) if q < thr else float(hi.group(1))
                    R.append(Requirement(topic=topic.title, statement=f"γf полезной нагрузки {q} кПа = {gf} "
                                         f"(порог {thr} кПа)", value=gf, citations=[_cit(g)]))
    elif k == "floor_height":
        c = book.find("UN-01", "от пола до пола", "высота этажа жилого здания")
        r = book.find("UN-01", "до потолка", "высота от пола до потолка жилых комнат")
        if c and (hmin := _after(c.text, r"не менее (\d+[.,]\d+) м")):
            state["floor_min"] = hmin
            R.append(Requirement(topic=topic.title, statement=f"Высота этажа (пол — пол) не менее {hmin} м",
                                 value=hmin, unit="м", citations=[_cit(c, f"не менее {hmin} м")]))
            if h_floor is None:
                A.append(f"Высота этажа не задана — принята минимальная {hmin} м (уточнить у заказчика)")
            elif h_floor < hmin:
                Q.append(f"Заданная высота этажа {h_floor} м меньше нормативной {hmin} м")
        if r and (rmin := _after(r.text, r"не менее (\d+[.,]\d+) м")):
            R.append(Requirement(topic=topic.title, statement=f"Высота от пола до потолка жилых комнат и кухонь "
                                 f"не менее {rmin} м", value=rmin, unit="м", citations=[_cit(r)]))
    elif k == "lifts":
        c = book.find("UN-01", "не менее одного лифта", "число лифтов при отметке пола верхнего этажа")
        if c:
            t1 = _after(c.text, r"более (\d+(?:[.,]\d+)?) м следует")
            t2 = _after(c.text, r"более (\d+(?:[.,]\d+)?) м — не менее двух")
            h = h_floor or state.get("floor_min") or 2.8
            top = round((floors - 1) * h, 2)
            state["top_floor_m"] = top
            n = 2 if (t2 and top > t2) else 1 if (t1 and top > t1) else 0
            R.append(Requirement(topic=topic.title, statement=f"Отметка пола верхнего этажа {top} м "
                                 f"({floors - 1} × {h} м) → не менее {n} лифт(ов); пороги {t1} м и {t2} м",
                                 value=float(n), unit="шт", citations=[_cit(c)]))
    elif k == "fire":
        c = book.find("UN-06", "эвакуационных выходов", "число эвакуационных выходов с этажа секции")
        w = book.find("UN-06", "Ширина эвакуационного выхода", "ширина эвакуационного выхода")
        hh = book.find("UN-06", "Высота эвакуационного выхода", "высота эвакуационного выхода")
        st = book.find("UN-06", "незадымляемые", "незадымляемые лестничные клетки")
        if c and (thr := _after(c.text, r"превышает (\d+) м²")):
            R.append(Requirement(topic=topic.title, statement=f"Не менее двух эвакуационных выходов с этажа секции, "
                                 f"если площадь квартир на этаже секции > {thr:g} м²", value=thr, unit="м²",
                                 citations=[_cit(c)]))
            if req.length_m and req.width_m:
                Q.append(f"Площадь этажа в габаритах {req.length_m:g}×{req.width_m:g} = "
                         f"{req.length_m * req.width_m:g} м²: уточните площадь квартир на этаже секции "
                         f"(порог {thr:g} м²) и число секций")
        if w and (w1 := _after(w.text, r"не менее (\d+[.,]\d+) м")):
            R.append(Requirement(topic=topic.title, statement=f"Ширина эвакуационного выхода не менее {w1} м "
                                 "(1.2 м при числе эвакуирующихся > 50)", value=w1, unit="м", citations=[_cit(w)]))
        if hh and (h1 := _after(hh.text, r"не менее (\d+[.,]\d+) м")):
            R.append(Requirement(topic=topic.title, statement=f"Высота эвакуационного выхода не менее {h1} м",
                                 value=h1, unit="м", citations=[_cit(hh)]))
        if st and (hs := _after(st.text, r"высотой более (\d+) м")):
            top = state.get("top_floor_m")
            need = top is not None and top > hs
            R.append(Requirement(topic=topic.title, statement=(f"Здание высотой {top} м ≤ {hs:g} м: незадымляемые "
                                 f"лестничные клетки не требуются" if not need else
                                 f"Здание высотой {top} м > {hs:g} м: нужны незадымляемые лестничные клетки"),
                                 value=hs, unit="м", citations=[_cit(st)]))
    elif k == "foundation" and soil:
        if soil in HEAVING:
            c = book.find("UN-03", "пучинистых грунтах", "глубина заложения пучинистые грунты промерзание")
            d = state.get("frost_depth")
            if c and d:
                cits = [_cit(c)] + ([_cit(state["climate_chunk"])] if state.get("climate_chunk") else [])
                R.append(Requirement(topic=topic.title, statement=f"{SOIL_RU[soil]} — пучинистый грунт: глубина "
                                     f"заложения не менее нормативной глубины промерзания {d} м", value=d, unit="м",
                                     citations=cits))
        else:
            c = book.find("UN-03", "в песках", "глубина заложения в песках")
            if c and (d := _after(c.text, r"не менее (\d+[.,]\d+) м")):
                R.append(Requirement(topic=topic.title, statement=f"Песок: глубина заложения не менее {d} м",
                                     value=d, unit="м", citations=[_cit(c)]))
    elif k == "soil" and soil:
        c = book.find("UN-03", "R0, кПа", f"расчётное сопротивление грунта R0 {SOIL_RU[soil]}")
        f = book.find("UN-03", "R = R0", "формула расчётного сопротивления R ширина глубина")
        if c and (row := _table_lookup(c, SOIL_RU[soil])):
            R.append(Requirement(topic=topic.title, statement=f"{row[0]}: R0 = {_num(row[1]):g} кПа (b = 1 м, d = 2 м)",
                                 value=_num(row[1]), unit="кПа", citations=[_cit(c, " | ".join(row))]))
        if f:
            R.append(Requirement(topic=topic.title, statement="R = R0 · (1 + 0.05 · (b − 1)) · (d + 2) / 4 при "
                                 "0.5 ≤ d ≤ 2.5 м; проверка p ≤ R выполняется расчётом (гл. 12)",
                                 citations=[_cit(f)]))
    elif k == "concrete":
        s = book.find("UN-04", "плит перекрытий", "толщина монолитных плит перекрытий")
        col = book.find("UN-04", "сечение колонн", "минимальное сечение колонн каркаса")
        b = book.find("UN-04", "не ниже B15", "класс бетона для колонн")
        if s and (t := _after(s.text, r"не менее (\d+[.,]\d+) м")):
            R.append(Requirement(topic="толщина плиты", statement=f"Толщина монолитной плиты не менее {t} м и не "
                                 "менее L/30", value=t, unit="м", citations=[_cit(s)]))
        if col:
            big = re.search(r"более (\d+) .*?(\d+[.,]\d+)×", col.text)
            small = _after(col.text, r"(\d+[.,]\d+)×")
            if big and floors > int(big.group(1)):
                v, note = float(big.group(2)), f"при числе этажей более {big.group(1)}"
            else:
                v, note = small, "минимальное"
            R.append(Requirement(topic="сечение колонн", statement=f"Сечение колонн не менее {v}×{v} м ({note})",
                                 value=v, unit="м", citations=[_cit(col)]))
        if b:
            R.append(Requirement(topic="бетон", statement="Бетон не ниже B15; для колонн многоэтажных зданий — "
                                 "не ниже B25", citations=[_cit(b)]))
    elif k == "thermal" and city:
        c = book.find("UN-09", f"| {city} |", f"требуемое сопротивление теплопередаче наружных стен {city}")
        if c and (row := _table_lookup(c, city)):
            R.append(Requirement(topic=topic.title, statement=f"{city}: требуемое сопротивление теплопередаче "
                                 f"наружных стен R0тр = {row[1]} м²·°С/Вт", value=_num(row[1]), unit="м²·°С/Вт",
                                 citations=[_cit(c, " | ".join(row))]))
    return R, A, Q


def doc_sections(retriever: Retriever) -> list[DocSection]:
    """Разделы документации из UN-07: коды и названия — из таблицы п. 2.1, чек-листы — из пп. 3.x."""
    hits = retriever.retrieve("состав разделов проектной документации ПЗ ПЗУ АР КР ИОС", 30, {"doc_id": "UN-07"})
    book = ClauseBook(retriever, hits)
    table = book.find("UN-07", "| ПЗ |", "проектная документация включает разделы")
    if table is None:
        return []
    out = []
    for row in md_rows(table.text)[1:]:
        code, title = row[0], row[1]
        if code not in ("ПЗ", "ПЗУ", "АР", "КР", "ИОС", "ПОС", "ПБ", "ОДИ", "ЭЭ", "СМ"):
            continue
        content = book.find("UN-07", f"Раздел {code} ", f"раздел {code} должен содержать", also="должен содержать")
        items: list[str] = []
        if content and (m := re.search(r"содержать[^:]*:", content.text)):
            tail = content.text[m.end():]
            items = [x.strip(" .\n") for x in re.split(r";", tail) if x.strip(" .\n")][:8]
        out.append(DocSection(code=code, title=title, checklist=items))
    return out


def _request_summary(req: ProjectRequest, state: dict[str, Any]) -> str:
    d = req.model_dump(mode="json", exclude={"missing"}, exclude_none=True)
    for k in ("snow_district", "wind_district", "frost_depth", "top_floor_m"):
        if state.get(k) is not None:
            d[k] = state[k]
    return json.dumps(d, ensure_ascii=False)


def _norm_unit(u: str | None) -> str:
    u = (u or "").strip().lower().replace(" ", "").replace("^2", "²").replace("2", "²") if u else ""
    return {"-": "", "безразм.": "", "m": "м", "kpa": "кпа", "шт.": "шт"}.get(u, u)


def validate_llm_requirements(reqs: list[Requirement], blocks: list[ContextBlock], topic: Topic,
                              allowed_numbers: set[float]) -> tuple[list[Requirement], list[str]]:
    """Оставляем требования, у которых есть ссылка на пункт из контекста, единица value допустима для темы
    и value (если есть) встречается в тексте процитированного пункта. Возвращает (принятые, причины отказа)."""
    by_id = {(b.doc_id, b.clause_id): b for b in blocks}
    ok, why = [], []
    for r in reqs:
        cits = [c for c in r.citations if (c.doc_id, c.clause_id) in by_id]
        if not cits:
            why.append(f"«{r.statement[:50]}»: нет ссылки на пункт из контекста")
            continue
        unit = _norm_unit(r.unit)
        if r.value is not None and topic.units and unit not in {_norm_unit(u) for u in topic.units}:
            why.append(f"«{r.statement[:50]}»: единица {r.unit!r} не подходит теме «{topic.title}» "
                       f"(ожидается {', '.join(u or 'безразм.' for u in topic.units)})")
            continue
        text = " ".join(by_id[(c.doc_id, c.clause_id)].text for c in cits)
        if r.value is not None and round(float(r.value), 6) not in numbers_in(text) | allowed_numbers:
            why.append(f"«{r.statement[:50]}»: значение {r.value} не найдено в {cits[0].doc_id} п. {cits[0].clause_id}")
            continue
        ok.append(r.model_copy(update={"topic": r.topic or topic.title, "citations": cits}))
    return ok, why


@dataclass
class SpecTrace:
    """Что произошло при сборке спецификации: по темам — сколько требований дала LLM, сколько принято."""
    rows: list[dict[str, Any]] = field(default_factory=list)


def build_spec(request: ProjectRequest, llm: LLMClient | None, retriever: Retriever, *,
               mode: Literal["auto", "llm", "fallback"] = "auto", k: int = 4, budget_tokens: int = 1200,
               prompt_version: str | None = None, trace: SpecTrace | None = None) -> ProjectSpec:
    """ProjectRequest → ProjectSpec.

    mode="fallback" — только детерминированное извлечение из найденных пунктов (LLM не нужна);
    mode="llm"      — только LLM (требования проходят проверку ссылок и чисел; непрошедшие отбрасываются);
    mode="auto"     — LLM, а для тем, где после проверки ничего не осталось, — детерминированный fallback.
    Для тем climate/lifts/docs числа всегда считает код (пороговые правила, таблица разделов).
    """
    from .llm import structured
    from .prompts import get_registry

    prompt = get_registry().get("build_spec", prompt_version) if mode != "fallback" else None
    trace = trace if trace is not None else SpecTrace()
    state: dict[str, Any] = {}
    reqs: list[Requirement] = []
    assumptions: list[str] = []
    questions: list[str] = [f"Не задано: {m}" for m in request.missing]
    for topic in spec_topics(request):
        if topic.key == "docs":
            continue
        hits: list[Hit] = []
        for q in topic.queries:
            hits += retriever.retrieve(q, k)
        book = ClauseBook(retriever, hits)
        det, a, qs = deterministic_requirements(request, topic, book, state)
        assumptions += [x for x in a if x not in assumptions]
        questions += [x for x in qs if x not in questions]
        row = {"topic": topic.title, "hits": len({h.chunk.chunk_id for h in hits}), "llm": 0, "accepted": 0,
               "source": "fallback", "rejected": []}
        use_llm = mode != "fallback" and llm is not None and topic.key not in ("climate", "lifts")
        accepted: list[Requirement] = []
        if use_llm:
            blocks = build_context(_dedup(hits + [Hit(chunk=c, score=0.0) for c in book.by_id.values()]),
                                   budget_tokens=budget_tokens)
            msgs = prompt.render(request=_request_summary(request, state), topic=topic.title, context=blocks).messages
            res = structured(llm, msgs, TopicRequirements, retries=1, max_tokens=700)
            got = res.value.requirements if res.value else []
            allowed = numbers_in(request.raw_text) | {float(v) for v in (state.get("top_floor_m"),) if v}
            accepted, why = validate_llm_requirements(got, blocks, topic, allowed)
            row.update(llm=len(got), accepted=len(accepted), rejected=why, source="llm" if accepted else "fallback")
        if accepted:
            reqs += accepted
        elif mode != "llm" or topic.key in ("climate", "lifts"):
            reqs += det
            row["source"] = "fallback" if not use_llm else "fallback (LLM не прошла проверку)"
        trace.rows.append(row)
    if state.get("snow_district") and not request.site.snow_district:
        request = request.model_copy(update={"site": request.site.model_copy(update={
            "snow_district": state["snow_district"], "wind_district": state["wind_district"],
            "frost_depth_m": state.get("frost_depth")})})
    return ProjectSpec(request=request, requirements=reqs, sections=doc_sections(retriever),
                       assumptions=assumptions, open_questions=questions)


def _dedup(hits: list[Hit]) -> list[Hit]:
    seen, out = set(), []
    for h in hits:
        if h.chunk.chunk_id not in seen:
            seen.add(h.chunk.chunk_id)
            out.append(h)
    return out
