"""Расширенный Capstone (гл. 16.3): главы 17–22 вокруг конвейера bimai.pipeline.run.

    текст ─► guard (гл. 15): injection → блок; pii → дальше только локальные модели
          ─► намерение: сервис normabim-intent (гл. 22, Triton/ORT) → ONNX rubert-tiny2 (гл. 19, ORT CPU)
                        → TF-IDF + LogReg (гл. 17) → нет модели: решает разбор гл. 09
          ─► обработчик по намерению:
               refuse          → вежливый отказ (без поиска и LLM)
               rag             → RagPipeline (гл. 06): ответ со ссылками на пункты
               doc_sections    → разделы документации UN-07 (гл. 06/12)
               loads_agent / estimator_agent → run() и короткий ответ: проверка основания / смета
               design_pipeline / llm_classify → run() целиком → DesignPackage (гл. 16.1)
          ─► поиск: гибрид BM25 + e5 (эмбеддинги — локально или Triton /embed) + реранкер
                    (Triton-шлюз /rerank → OrtReranker гл. 21 → без реранкера)
          ─► трасса: какой рантайм обслужил каждый этап, задержки, версии моделей, причины fallback

LLM (генерация) — НЕ Triton: vLLM / TensorRT-LLM по OpenAI-совместимому API (LLM_BACKEND=openai,
OPENAI_BASE_URL, гл. 07/11/14). Без GPU — LLM_BACKEND=fake: детерминированный ExtractiveLLM (гл. 14).

    cfg = CapstoneConfig.from_env()
    system = CapstoneSystem(cfg)
    res = system.run("Какая снеговая нагрузка для Казани?")
    res.status, res.intent, res.answer, res.trace
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

BL = Path(__file__).resolve().parents[1]
ORT_INTENT = BL / "runs/ch19/onnx/model.onnx"
SKOPS_INTENT = BL / "runs/ch17/intent_clf.skops"
ORT_RERANKER = BL / "runs/ch21/onnx/reranker.fp32.onnx"
THRESHOLD_FILE = BL / "runs/ch16/intent_threshold.json"
REFUSE_TEXT = ("NormaBIM отвечает на вопросы о проектировании зданий и строительных нормах. "
               "Этот запрос вне темы — сформулируйте его про здание, нормы, нагрузки или смету.")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class CapstoneConfig:
    """Все переключатели рантаймов — переменные окружения (12-factor): один код на Mac, в compose и в Helm."""

    triton_url: str = ""            # TRITON_URL: HTTP Triton (http://localhost:8000) — здоровье и версии моделей
    rerank_url: str = ""            # RERANK_URL: шлюз гл. 20 (/rerank, /embed); по умолчанию при TRITON_URL — :8090
    rerank_backend: str = "auto"    # RERANK_BACKEND: auto | triton | local | none
    embed_backend: str = "auto"     # EMBED_BACKEND: auto | triton | local  (auto: triton, если есть шлюз)
    retriever: str = "hybrid"       # RETRIEVER: hybrid | bm25
    intent_service_url: str = ""    # INTENT_SERVICE_URL: сервис намерений гл. 22 (POST /classify)
    intent_threshold: float | None = None   # INTENT_THRESHOLD; иначе runs/ch16/intent_threshold.json; иначе 0.9
    llm_backend: str = "fake"       # LLM_BACKEND: fake | hf | openai (vLLM / trtllm-serve / NIM)
    openai_base_url: str = ""       # OPENAI_BASE_URL, например http://vllm:8000/v1
    llm_model: str = "Qwen/Qwen3-0.6B"
    mlflow_tracking_uri: str = ""   # MLFLOW_TRACKING_URI (необязательно): лог метрик прогона
    timeout_s: float = 30.0

    @classmethod
    def from_env(cls) -> CapstoneConfig:
        triton = _env("TRITON_URL")
        thr = _env("INTENT_THRESHOLD")
        return cls(triton_url=triton, rerank_url=_env("RERANK_URL") or ("http://localhost:8090" if triton else ""),
                   rerank_backend=_env("RERANK_BACKEND", "auto"), embed_backend=_env("EMBED_BACKEND", "auto"),
                   retriever=_env("RETRIEVER", "hybrid"), intent_service_url=_env("INTENT_SERVICE_URL"),
                   intent_threshold=float(thr) if thr else None, llm_backend=_env("LLM_BACKEND", "fake"),
                   openai_base_url=_env("OPENAI_BASE_URL"), llm_model=_env("LLM_MODEL", "Qwen/Qwen3-0.6B"),
                   mlflow_tracking_uri=_env("MLFLOW_TRACKING_URI"))

    def threshold(self) -> float:
        if self.intent_threshold is not None:
            return self.intent_threshold
        if THRESHOLD_FILE.exists():
            return float(json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))["threshold"])
        return 0.9                                  # значение по умолчанию сервиса гл. 22


# ---------------------------------------------------------------- намерение


@dataclass
class IntentResult:
    intent: str
    confidence: float
    handler: str
    use_llm_fallback: bool
    runtime: str
    model_version: str = ""


class IntentBackend(Protocol):
    name: str

    def classify(self, text: str) -> IntentResult: ...


def _file_version(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))                   # первый мегабайт: быстро и достаточно, чтобы различать версии
    return f"{path.name}@{h.hexdigest()[:8]}"


class ServiceIntent:
    """Сервис normabim-intent (гл. 22): одна модель для всех клиентов, версия — из реестра MLflow (@champion)."""

    name = "intent-service"

    def __init__(self, url: str, timeout: float = 2.0, client: Any = None):
        import httpx

        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)

    def classify(self, text: str) -> IntentResult:
        r = self.client.post(f"{self.url}/classify", json={"text": text})
        r.raise_for_status()
        d = r.json()
        return IntentResult(d["intent"], float(d["confidence"]), d["handler"], bool(d["use_llm_fallback"]),
                            f"{self.name}:{d.get('route', '?')}", str(d.get("model_version", "")))


class _RouterIntent:
    """Обёртка над RouteDecision гл. 17/19 (IntentRouter, IntentRouterHF)."""

    def __init__(self, name: str, router: Any, version: str):
        self.name, self.router, self.version = name, router, version

    def classify(self, text: str) -> IntentResult:
        d = self.router.route(text)
        return IntentResult(d.intent, d.confidence, d.handler, d.use_llm_fallback, self.name, self.version)


def ort_intent(path: Path = ORT_INTENT, threshold: float = 0.9) -> _RouterIntent:
    from bimai.hf.infer import IntentClassifierORT, IntentRouterHF

    return _RouterIntent("onnxruntime-cpu", IntentRouterHF(IntentClassifierORT(path, threads=2), threshold),
                         f"ch19:{_file_version(path)}")


def tfidf_intent(path: Path = SKOPS_INTENT, threshold: float = 0.5) -> _RouterIntent:
    from bimai.ds.router import IntentRouter

    return _RouterIntent("sklearn-tfidf", IntentRouter.load(path, threshold), f"ch17:{_file_version(path)}")


class NoIntent:
    """Нет ни одной модели: решает разбор гл. 09 (parse_request сам отличит проект от запроса вне темы)."""

    name = "none"

    def classify(self, text: str) -> IntentResult:
        return IntentResult("unknown", 0.0, "llm_classify", True, self.name)


def calibrate_threshold(confidences: list[float], correct: list[bool], *, target_acc: float = 0.95,
                        grid: tuple[float, ...] = tuple(round(0.30 + 0.01 * i, 2) for i in range(70))) -> dict:
    """Наименьший порог, при котором точность на покрытой части (confidence ≥ t) ≥ target_acc.
    Ниже порога запрос идёт в разбор гл. 09 — платим временем, а не ошибкой маршрута."""
    best = None
    for t in grid:
        cov = [c for c, _ in zip(confidences, correct) if c >= t]
        if not cov:
            break
        acc = sum(ok for c, ok in zip(confidences, correct) if c >= t) / len(cov)
        if acc >= target_acc:
            best = {"threshold": t, "coverage": round(len(cov) / len(confidences), 4), "acc_covered": round(acc, 4)}
            break
    return best or {"threshold": grid[-1], "coverage": 0.0, "acc_covered": None}


# ---------------------------------------------------------------- поиск: реранкер и эмбеддер через Triton


class GatewayReranker:
    """Реранкер через шлюз гл. 20 (POST /rerank → Triton-ансамбль rerank: ORT CPU или rerank_trt на GPU).
    Интерфейс как у bimai.rag.Reranker и bimai.trt.ort.OrtReranker."""

    MAX_ITEMS = 64

    def __init__(self, url: str, timeout: float = 30.0, client: Any = None):
        import httpx

        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)
        self.model_name = "triton:rerank"

    def rerank(self, query: str, hits: list, top_k: int | None = None) -> list:
        from bimai.schemas import Hit

        if not hits:
            return []
        head = hits[: self.MAX_ITEMS]
        r = self.client.post(f"{self.url}/rerank", json={"query": query, "passages": [h.chunk.text for h in head]})
        r.raise_for_status()
        d = r.json()
        self.model_name = f"triton:{d.get('model', 'rerank')}"
        out = [Hit(chunk=head[it["index"]].chunk, score=float(it["score"]), source="rerank") for it in d["results"]]
        out += hits[self.MAX_ITEMS:]
        return out[:top_k] if top_k else out


class GatewayEmbedder:
    """e5-small через шлюз гл. 20 (POST /embed → Triton-ансамбль embed_e5). Префиксы query:/passage: ставит шлюз."""

    dim = 384
    model_name = "triton__embed_e5"

    def __init__(self, url: str, timeout: float = 60.0, client: Any = None):
        import httpx

        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)

    def encode(self, texts: list[str], kind: str):
        import numpy as np

        out = []
        for i in range(0, len(texts), 64):
            r = self.client.post(f"{self.url}/embed", json={"texts": texts[i:i + 64], "kind": kind})
            r.raise_for_status()
            out.append(np.asarray(r.json()["embeddings"], dtype=np.float32))
        return np.vstack(out)


@dataclass
class StageStats:
    runtime: str = ""
    model: str = ""
    calls: int = 0
    ms: float = 0.0
    errors: list[str] = field(default_factory=list)

    def row(self) -> dict[str, Any]:
        return {"runtime": self.runtime, "model": self.model, "calls": self.calls, "ms": round(self.ms, 1),
                "errors": self.errors[:3]}


class InstrumentedReranking:
    """Retriever: base.retrieve(max(k, fetch_k)) → реранкер → top-k. Если реранкер упал посреди работы
    (шлюз недоступен) — переключаемся на запасной (OrtReranker) или отдаём порядок базового поиска."""

    def __init__(self, base: Any, reranker: Any, *, fetch_k: int = 16, fallback: Callable[[], Any] | None = None,
                 runtime: str = ""):
        self.base, self.reranker, self.fetch_k, self.fallback = base, reranker, fetch_k, fallback
        self.stats = StageStats(runtime=runtime, model=getattr(reranker, "model_name", type(reranker).__name__))

    def retrieve(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list:
        hits = self.base.retrieve(query, max(k, self.fetch_k), where)
        if self.reranker is None or not hits:
            return hits[:k]
        t0 = time.perf_counter()
        try:
            out = self.reranker.rerank(query, hits, top_k=k)
        except Exception as e:                       # noqa: BLE001 — любая ошибка рантайма → запасной путь
            self.stats.errors.append(f"{self.stats.runtime}: {type(e).__name__}: {str(e)[:80]}")
            self.reranker = self.fallback() if self.fallback else None
            self.fallback = None
            self.stats.runtime = f"{self.stats.runtime}→{'onnxruntime-cpu' if self.reranker else 'none'}"
            self.stats.model = getattr(self.reranker, "model_name", "none")
            return self.retrieve(query, k, where)
        self.stats.calls += 1
        self.stats.ms += (time.perf_counter() - t0) * 1000
        self.stats.model = getattr(self.reranker, "model_name", self.stats.model)
        return out


# ---------------------------------------------------------------- результат


@dataclass
class CapstoneResult:
    status: str                 # done | answered | needs_input | refused | blocked | out_of_scope | failed
    text: str
    trace_id: str
    intent: str = ""
    handler: str = ""
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    run: Any = None             # bimai.pipeline.RunResult для design/loads/estimate
    trace: list[dict[str, Any]] = field(default_factory=list)   # [{"stage", "runtime", "ms", "model", ...}]
    warnings: list[str] = field(default_factory=list)

    @property
    def package(self):
        return self.run.package if self.run is not None else None

    def runtimes(self) -> dict[str, str]:
        return {t["stage"]: t.get("runtime", "") for t in self.trace if t.get("runtime")}

    def summary(self) -> dict[str, Any]:
        return {"status": self.status, "trace_id": self.trace_id, "intent": self.intent, "handler": self.handler,
                "answer": self.answer, "citations": self.citations, "questions": self.questions,
                "key_facts": self.run.key_facts if self.run is not None else {}, "trace": self.trace,
                "warnings": self.warnings}


# ---------------------------------------------------------------- система


class CapstoneSystem:
    """Собирает рантаймы по конфигу с запасными путями. Всё тяжёлое (модели, индекс) создаётся один раз.
    Для тестов любую часть можно подставить: intent_backends, retriever, reranker, llm."""

    def __init__(self, cfg: CapstoneConfig | None = None, *, intent_backends: list[Any] | None = None,
                 retriever: Any = None, reranker: Any = "auto", llm: Any = "auto", chunks: list | None = None):
        self.cfg = cfg or CapstoneConfig.from_env()
        self.setup: list[dict[str, Any]] = []        # что поднялось и что нет — для отчёта и /readyz
        self.intents = intent_backends if intent_backends is not None else self._intent_chain()
        self.base_retriever, self.embed_runtime = (retriever, "injected") if retriever is not None \
            else self._retriever(chunks)
        self.rerank_runtime, self.reranker = ("injected", reranker) if reranker != "auto" else self._reranker()
        self.llm = self._llm() if llm == "auto" else llm
        self.model_versions = self._triton_versions()

    # --- сборка
    def _note(self, part: str, ok: bool, detail: str) -> None:
        self.setup.append({"part": part, "ok": ok, "detail": detail})

    def _intent_chain(self) -> list[Any]:
        chain: list[Any] = []
        if self.cfg.intent_service_url:
            chain.append(ServiceIntent(self.cfg.intent_service_url))
            self._note("intent", True, f"сервис {self.cfg.intent_service_url}")
        for name, factory, path in (("onnxruntime-cpu", lambda: ort_intent(threshold=self.cfg.threshold()),
                                     ORT_INTENT), ("sklearn-tfidf", tfidf_intent, SKOPS_INTENT)):
            if not path.exists():
                self._note("intent", False, f"{name}: нет {path.relative_to(BL)}")
                continue
            try:
                chain.append(factory())
                self._note("intent", True, f"{name}: {path.relative_to(BL)}")
            except Exception as e:                   # noqa: BLE001
                self._note("intent", False, f"{name}: {type(e).__name__}: {e}")
        return chain + [NoIntent()]

    def _gateway_ok(self) -> bool:
        if not self.cfg.rerank_url:
            return False
        try:
            import httpx

            return httpx.get(f"{self.cfg.rerank_url.rstrip('/')}/readyz", timeout=3).status_code == 200
        except Exception:                            # noqa: BLE001
            return False

    def _retriever(self, chunks: list | None) -> tuple[Any, str]:
        from bimai.rag import Bm25Retriever, DenseRetriever, HybridRetriever
        from bimai.services.resources import load_chunks

        chunks = chunks if chunks is not None else load_chunks()
        bm25 = Bm25Retriever(chunks, mode="lemma")
        if self.cfg.retriever == "bm25":
            return bm25, "bm25"
        from bimai.embed import CachedEmbedder
        from bimai.store import FaissStore

        use_triton = self.cfg.embed_backend == "triton" or (self.cfg.embed_backend == "auto" and self._gateway_ok())
        try:
            if use_triton:
                inner, runtime = GatewayEmbedder(self.cfg.rerank_url), "triton:embed_e5"
            else:
                from bimai.embed import E5Embedder

                inner, runtime = E5Embedder(), "pytorch-cpu:e5-small"
            emb = CachedEmbedder(inner, BL / "runs/cache/emb", kinds=("passage",))
            dense = DenseRetriever(emb, FaissStore(emb.dim, "flat"), chunks)
            self._note("retriever", True, f"hybrid BM25 + {runtime}")
            return HybridRetriever([dense, bm25]), runtime
        except Exception as e:                       # noqa: BLE001
            self._note("retriever", False, f"плотный поиск недоступен ({type(e).__name__}: {e}) → BM25")
            return bm25, "bm25 (fallback)"

    def _local_reranker(self) -> Any:
        from bimai.trt.ort import OrtReranker

        return OrtReranker(ORT_RERANKER, ep="cpu", threads=4)

    def _reranker(self) -> tuple[str, Any]:
        b = self.cfg.rerank_backend
        if b == "none":
            return "none", None
        if b in ("auto", "triton") and self._gateway_ok():
            self._note("reranker", True, f"Triton-шлюз {self.cfg.rerank_url}")
            return "triton", GatewayReranker(self.cfg.rerank_url, timeout=self.cfg.timeout_s)
        if b == "triton":
            self._note("reranker", False, f"шлюз {self.cfg.rerank_url or '(RERANK_URL не задан)'} не готов → локально")
        if ORT_RERANKER.exists():
            try:
                rr = self._local_reranker()
                self._note("reranker", True, f"OrtReranker {ORT_RERANKER.name} (CPU EP)")
                return "onnxruntime-cpu", rr
            except Exception as e:                   # noqa: BLE001
                self._note("reranker", False, f"OrtReranker: {type(e).__name__}: {e}")
        self._note("reranker", False, "реранкера нет — порядок гибридного поиска")
        return "none", None

    def _llm(self) -> Any:
        from bimai.services.config import Settings
        from bimai.services.llm_backend import make_llm

        try:
            llm = make_llm(Settings(llm_backend=self.cfg.llm_backend, openai_base_url=self.cfg.openai_base_url,
                                    llm_model=self.cfg.llm_model))
            self._note("llm", True, f"{self.cfg.llm_backend}: {getattr(llm, 'model', '?')}")
            return llm
        except Exception as e:                       # noqa: BLE001
            from bimai.services.llm_backend import ExtractiveLLM

            self._note("llm", False, f"{self.cfg.llm_backend}: {e} → ExtractiveLLM")
            return ExtractiveLLM()

    def _triton_versions(self) -> dict[str, str]:
        if not self.cfg.triton_url or self.rerank_runtime != "triton":
            return {}
        import httpx

        out = {}
        for m in ("rerank", "embed_e5", "reranker_onnx", "e5_onnx"):
            try:
                d = httpx.get(f"{self.cfg.triton_url.rstrip('/')}/v2/models/{m}", timeout=3).json()
                out[m] = ",".join(d.get("versions", [])) or "?"
            except Exception:                        # noqa: BLE001
                pass
        return out

    def retriever(self) -> Any:
        """Новый счётчик статистики на каждый запрос: в трассе — вызовы реранкера именно этого запроса."""
        if self.reranker is None:
            return InstrumentedReranking(self.base_retriever, None, runtime="none")
        fb = self._local_reranker if (self.rerank_runtime == "triton" and ORT_RERANKER.exists()) else None
        return InstrumentedReranking(self.base_retriever, self.reranker, fallback=fb, runtime=self.rerank_runtime)

    # --- запрос
    def classify(self, text: str) -> tuple[IntentResult, list[str]]:
        """Первый доступный бэкенд. Неуверенный ответ (ниже порога) — спрашиваем следующий («второе мнение»,
        как в гл. 18); если уверенных нет — остаётся первый неуверенный, handler=llm_classify."""
        notes: list[str] = []
        first_low: IntentResult | None = None
        for b in self.intents:
            if isinstance(b, NoIntent) and first_low is not None:
                break
            try:
                r = b.classify(text)
            except Exception as e:                   # noqa: BLE001
                notes.append(f"{b.name}: {type(e).__name__}: {str(e)[:80]}")
                continue
            if not r.use_llm_fallback:
                if first_low is not None:
                    r.runtime = f"{first_low.runtime}(низкая уверенность {first_low.confidence:.2f})→{r.runtime}"
                return r, notes
            notes.append(f"{b.name}: {r.intent} {r.confidence:.2f} < порога")
            first_low = first_low or r
        return first_low or NoIntent().classify(text), notes

    def resolve_low_confidence(self, text: str, it: IntentResult, llm: Any) -> tuple[str, str]:
        """Разбор неуверенного запроса → (handler, как решено). С настоящей LLM — LLM выбирает метку (гл. 09);
        без неё — правила гл. 09: полный запрос на здание → проект, иначе top-1 модели."""
        from bimai.ds.router import HANDLERS
        from bimai.nlp.parser import parse_request

        if self.cfg.llm_backend != "fake" and llm is not None:
            msg = [{"role": "system", "content": "Классифицируй запрос к системе проектирования зданий. Ответь одним "
                                                 "словом из списка: " + ", ".join(HANDLERS)},
                   {"role": "user", "content": f"<message>\n{text}\n</message>\nМетка:"}]
            word = llm.chat(msg, temperature=0.0, max_tokens=8).text.strip().lower()
            label = next((k for k in HANDLERS if k in word), None)
            if label:
                return HANDLERS[label], f"llm:{label}"
        pr = parse_request(text)
        if pr.in_scope and not pr.request.missing:
            return "design_pipeline", "parse_request: запрос на здание полный"
        if it.intent in HANDLERS:
            return HANDLERS[it.intent], f"top-1 модели ({it.intent})"
        return "design_pipeline", "parse_request"

    def run(self, text: str, *, out_dir: str | Path | None = None, trace_id: str | None = None) -> CapstoneResult:
        from bimai.evals.guard import classify_rules, redact

        res = CapstoneResult("failed", text, trace_id or uuid.uuid4().hex[:12])
        t_all = time.perf_counter()

        def stage(name: str, t0: float, **kw: Any) -> None:
            res.trace.append({"stage": name, "ms": round((time.perf_counter() - t0) * 1000, 1), **kw})

        # 1. guard гл. 15 — ДО маршрутизатора
        t0 = time.perf_counter()
        g = classify_rules(text)
        stage("guard", t0, runtime="rules", label=g.label, action=g.action)
        if g.action == "block":
            res.status, res.answer = "blocked", "Запрос отклонён фильтром безопасности: " + "; ".join(g.reasons)
            return self._finish(res, t_all)
        llm = self.llm
        if g.action == "local_only":                 # персональные данные: маскируем и не зовём внешнюю LLM
            text = redact(text)
            if self.cfg.llm_backend == "openai":
                from bimai.services.llm_backend import ExtractiveLLM

                llm = ExtractiveLLM()
            res.warnings.append("персональные данные замаскированы; внешняя LLM не вызывалась")

        # 2. намерение
        t0 = time.perf_counter()
        it, notes = self.classify(text)
        handler = it.handler
        extra: dict[str, Any] = {}
        if it.use_llm_fallback:
            handler, how = self.resolve_low_confidence(text, it, llm)
            extra["resolved"] = how
        res.intent, res.handler = it.intent, handler
        stage("intent", t0, runtime=it.runtime, model=it.model_version, intent=it.intent,
              confidence=round(it.confidence, 4), handler=handler, notes=notes, **extra)

        # 3. обработчик
        t0 = time.perf_counter()
        retr = self.retriever()
        try:
            self._handle(res, handler, text, retr, llm, out_dir)
        except Exception as e:                       # noqa: BLE001
            res.status, res.answer = "failed", f"{type(e).__name__}: {e}"
        stage("handler", t0, runtime=self._handler_runtime(handler), handler=handler, status=res.status)
        if retr.stats.calls or retr.stats.errors:
            res.trace.append({"stage": "rerank", "embed_runtime": self.embed_runtime, **retr.stats.row(),
                              "triton_versions": self.model_versions})
        elif it.handler != "refuse":
            res.trace.append({"stage": "rerank", "runtime": retr.stats.runtime, "embed_runtime": self.embed_runtime,
                              "calls": 0, "ms": 0.0})
        return self._finish(res, t_all)

    def _handler_runtime(self, handler: str) -> str:
        if handler == "refuse":
            return "rules"
        if handler == "rag":
            return f"llm:{self.cfg.llm_backend}:{getattr(self.llm, 'model', '?')}"
        if handler == "doc_sections":
            return "code"
        return "pipeline:" + ("llm=None (детерминированно)" if self.cfg.llm_backend == "fake"
                              else f"llm={self.cfg.llm_backend}")

    def _handle(self, res: CapstoneResult, handler: str, text: str, retr: Any, llm: Any,
                out_dir: str | Path | None) -> None:
        from bimai.pipeline import run
        from bimai.rag import RagPipeline, doc_sections

        if handler == "refuse":
            res.status, res.answer = "refused", REFUSE_TEXT
            return
        if handler == "rag":
            a = RagPipeline(retr, llm, k=5).answer(text)
            res.status, res.answer = "answered", a.text
            res.citations = [f"{c.doc_id} п. {c.clause_id}" for c in a.citations]
            if not a.grounding.ok:
                res.warnings.append(f"grounding: {a.grounding.reason}")
            return
        if handler == "doc_sections":
            secs = doc_sections(retr)
            res.status = "answered"
            res.answer = "Состав проектной документации (UN-07 п. 2.1): " + "; ".join(
                f"{s.code} — {s.title}" for s in secs)
            res.citations = ["UN-07 п. 2.1"] if secs else []
            return
        design_llm = None if self.cfg.llm_backend == "fake" else llm      # числа считает код в любом случае
        full = handler in ("design_pipeline", "llm_classify")
        r = run(text, llm=design_llm, retriever=retr, out_dir=out_dir if full else None, trace_id=res.trace_id)
        res.run, res.questions = r, r.questions
        if r.status != "done":
            res.status = r.status
            res.answer = r.error or ("Нужны данные: " + "; ".join(r.questions) if r.questions else r.status)
            return
        k = r.key_facts
        res.status = "done"
        if handler == "loads_agent":
            res.answer = (f"Основание: {', '.join(k['foundation_types'])} на глубине {k['foundation_depth_m']} м, "
                          f"max p/R = {k['max_utilization']} ({'все проверки OK' if k['all_checks_ok'] else 'ЕСТЬ НЕПРОШЕДШИЕ'}); "
                          f"Sg = {k['Sg_kpa']} кПа, w0 = {k['w0_kpa']} кПа, R0 = {k['R0_kpa']} кПа.")
        elif handler == "estimator_agent":
            res.answer = (f"Укрупнённая смета: {k['estimate_total_rub'] / 1e6:.1f} млн ₽ с НДС "
                          f"({r.package.estimate.price_level}, учебные расценки UN-08).")
        else:
            res.answer = (f"Пакет проекта: {k['levels']} эт., {k['structural_system']}, команд BIM {k['bim_commands']}, "
                          f"смета {k['estimate_total_rub'] / 1e6:.1f} млн ₽, требований {k['requirements']} "
                          f"(со ссылками {k['cited_requirements']}).")
        res.citations = sorted({f"{c.doc_id} п. {c.clause_id}" for q in r.package.spec.requirements
                                for c in q.citations})[:12]

    def _finish(self, res: CapstoneResult, t_all: float) -> CapstoneResult:
        res.trace.append({"stage": "total", "ms": round((time.perf_counter() - t_all) * 1000, 1),
                          "status": res.status})
        if self.cfg.mlflow_tracking_uri:
            log_mlflow(res, self.cfg.mlflow_tracking_uri)
        return res


def log_mlflow(res: CapstoneResult, uri: str, experiment: str = "normabim-capstone") -> None:
    """Необязательно: задержки этапов и маршрут — в MLflow (гл. 22). Ошибка логирования не ломает ответ."""
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=f"capstone-{res.trace_id}"):
            mlflow.log_params({"intent": res.intent, "handler": res.handler, "status": res.status,
                               **{f"runtime_{k}": v[:250] for k, v in res.runtimes().items()}})
            mlflow.log_metrics({f"ms_{t['stage']}": float(t["ms"]) for t in res.trace if "ms" in t})
    except Exception as e:                           # noqa: BLE001
        res.warnings.append(f"mlflow: {type(e).__name__}: {e}")


_DEFAULT: CapstoneSystem | None = None


def run_capstone(text: str, *, system: CapstoneSystem | None = None, out_dir: str | Path | None = None,
                 trace_id: str | None = None) -> CapstoneResult:
    """Точка входа расширенного Capstone. Система создаётся один раз (модели и индекс) и переиспользуется."""
    global _DEFAULT
    if system is None:
        _DEFAULT = _DEFAULT or CapstoneSystem()
        system = _DEFAULT
    return system.run(text, out_dir=out_dir, trace_id=trace_id)
