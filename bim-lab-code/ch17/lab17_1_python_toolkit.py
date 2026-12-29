# ch17/lab17_1_python_toolkit.py
"""Лаба 17.1. Инженерный Python на корпусе норм: генераторы, dataclass + typing, декораторы, контекстные
менеджеры, исключения, logging, процессы против потоков против asyncio, cProfile.

    python ch17/lab17_1_python_toolkit.py
"""
from __future__ import annotations

import asyncio
import contextlib
import cProfile
import functools
import io
import itertools
import logging
import os
import pstats
import re
import sys
import tempfile
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import ParamSpec, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai import NORMS_DIR  # noqa: E402

log = logging.getLogger("lab17_1")
P = ParamSpec("P")
R = TypeVar("R")


# ---------------------------------------------------------------- 1. dataclass + typing


@dataclass(frozen=True, slots=True)
class ClauseRecord:
    """Пункт нормы. frozen — неизменяемый (можно класть в set и dict), slots — меньше памяти."""

    doc_id: str
    clause_id: str
    section: str
    text: str
    tags: tuple[str, ...] = field(default=())

    @property
    def n_numbers(self) -> int:
        return len(re.findall(r"\d+(?:[.,]\d+)?", self.text))


class ClauseParseError(ValueError):
    """Своё исключение: вызывающий код ловит именно его, а не любой ValueError."""


# ---------------------------------------------------------------- 2. декораторы


def timed(fn: Callable[P, R]) -> Callable[P, R]:
    """Логирует время вызова. ParamSpec сохраняет сигнатуру для IDE и mypy, wraps — имя и docstring."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            log.info("%s: %.1f мс", fn.__name__, (time.perf_counter() - t0) * 1000)

    return wrapper


def retry(times: int = 3, exceptions: tuple[type[BaseException], ...] = (OSError,)):
    """Декоратор с параметрами: повтор при временных ошибках (сеть, диск)."""

    def deco(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:
                    log.warning("%s: попытка %d/%d не удалась: %s", fn.__name__, attempt, times, e)
                    if attempt == times:
                        raise
            raise AssertionError("недостижимо")

        return wrapper

    return deco


@functools.lru_cache(maxsize=4096)
def tokens(text: str) -> tuple[str, ...]:
    """Кэш по тексту: повторные пункты и запросы не токенизируются заново. Возвращаем tuple — он неизменяемый."""
    return tuple(re.findall(r"[а-яёa-z0-9]+", text.lower()))


# ---------------------------------------------------------------- 3. генераторы


def iter_lines(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as f:          # файл закроется, даже если потребитель бросит итерацию
        for line in f:
            yield line.rstrip("\n")


def iter_clauses(norms_dir: Path = NORMS_DIR) -> Iterator[ClauseRecord]:
    """Ленивый парсер: держит в памяти один пункт, а не весь корпус. Формат — data/norms/README.md."""
    for path in sorted(norms_dir.glob("UN-*.md")):
        doc_id = section = ""
        clause_id: str | None = None
        buf: list[str] = []
        in_front = False
        for i, line in enumerate(iter_lines(path), 1):
            if line == "---":
                in_front = not in_front
                continue
            if in_front:
                if line.startswith("doc_id:"):
                    doc_id = line.split(":", 1)[1].strip().strip('"')
                continue
            if line.startswith("# "):
                if clause_id:
                    yield ClauseRecord(doc_id, clause_id, section, "\n".join(buf).strip())
                clause_id, buf, section = None, [], line[2:].strip()
            elif m := re.fullmatch(r"## (\d+(?:\.\d+)+)\s*", line):
                if clause_id:
                    yield ClauseRecord(doc_id, clause_id, section, "\n".join(buf).strip())
                clause_id, buf = m.group(1), []
            elif line.startswith("## "):
                raise ClauseParseError(f"{path.name}:{i}: заголовок пункта без номера: {line!r}")
            elif clause_id:
                buf.append(line)
        if clause_id:
            yield ClauseRecord(doc_id, clause_id, section, "\n".join(buf).strip())


def with_tables(clauses: Iterable[ClauseRecord]) -> Iterator[ClauseRecord]:
    return (c for c in clauses if "|" in c.text)       # генераторное выражение: тоже лениво


# ---------------------------------------------------------------- 4. контекстные менеджеры


@contextlib.contextmanager
def timer(name: str) -> Iterator[dict]:
    box: dict = {}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["s"] = time.perf_counter() - t0
        log.info("[%s] %.3f с", name, box["s"])


class AtomicWrite:
    """Запись «всё или ничего»: пишем во временный файл, затем os.replace. Упали посередине — старый файл цел."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def __enter__(self) -> io.TextIOWrapper:
        fd, self.tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        self.f = os.fdopen(fd, "w", encoding="utf-8")
        return self.f

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.f.close()
        if exc_type is None:
            os.replace(self.tmp, self.path)
        else:
            os.unlink(self.tmp)
            log.error("запись %s отменена: %s", self.path.name, exc)
        return False                                     # исключение не глотаем


# ---------------------------------------------------------------- 5. CPU- и IO-нагрузка


def ngram_set(text: str, n: int = 3) -> frozenset[str]:
    t = " ".join(tokens(text))
    return frozenset(t[i:i + n] for i in range(len(t) - n + 1))


def near_dups_chunk(args: tuple[list[str], list[str], int]) -> int:
    """CPU-bound: попарный Жаккар на чистом Python (специально без NumPy — нагрузить интерпретатор)."""
    chunk, all_texts, reps = args
    sets_all = [ngram_set(t) for t in all_texts]
    hits = 0
    for _ in range(reps):
        for t in chunk:
            a = ngram_set(t)
            for b in sets_all:
                if a is not b and len(a & b) / max(1, len(a | b)) >= 0.5:
                    hits += 1
    return hits


LATENCY_S = 0.05     # «сетевой» вызов сервиса гл. 14 — имитация задержки, без настоящей сети


def call_service_sync(i: int) -> int:
    time.sleep(LATENCY_S)
    return i


async def call_service_async(i: int) -> int:
    await asyncio.sleep(LATENCY_S)
    return i


async def gather_calls(n: int, limit: int = 32) -> list[int]:
    sem = asyncio.Semaphore(limit)                     # ограничиваем одновременные запросы, как пул соединений

    async def one(i: int) -> int:
        async with sem:
            return await call_service_async(i)

    return await asyncio.gather(*(one(i) for i in range(n)))


def chunks(xs: list[str], k: int) -> list[list[str]]:
    return [xs[i::k] for i in range(k)]


# ---------------------------------------------------------------- main


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s", stream=sys.stdout)

    print("== 1-3. Генераторы, dataclass, кэш ==")
    tracemalloc.start()
    first = next(iter_clauses())                       # прочитан только первый пункт первого файла
    _, peak_lazy = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    clauses = list(iter_clauses())
    _, peak_list = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"первый пункт: {first.doc_id} п. {first.clause_id} «{first.section}», чисел {first.n_numbers}")
    print(f"пунктов {len(clauses)}; пик памяти: next() {peak_lazy / 1024:.0f} КБ, list() {peak_list / 1024:.0f} КБ")
    by_doc = Counter(c.doc_id for c in clauses)
    print("по документам:", dict(by_doc))
    tbl = list(itertools.islice(with_tables(clauses), 3))
    print("первые пункты с таблицами:", [f"{c.doc_id} п. {c.clause_id}" for c in tbl])
    print("frozen dataclass в set:", len(set(clauses)), "уникальных")
    try:
        first.text = "x"                                # type: ignore[misc]
    except AttributeError as e:                        # FrozenInstanceError — подкласс AttributeError
        print("изменить frozen нельзя:", type(e).__name__)

    for c in clauses * 3:
        tokens(c.text)
    print("lru_cache:", tokens.cache_info())

    print("\n== 4. Исключения и атомарная запись ==")
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "UN-99.md"
        bad.write_text('---\ndoc_id: "UN-99"\ntitle: "битый"\n---\n# 1 Раздел\n## Пункт без номера\nтекст\n',
                       encoding="utf-8")
        try:
            list(iter_clauses(Path(tmp)))
        except ClauseParseError as e:
            print("поймали ClauseParseError:", e)
        out = Path(tmp) / "clauses.tsv"
        out.write_text("старое содержимое\n", encoding="utf-8")
        try:
            with AtomicWrite(out) as f:
                for i, c in enumerate(clauses):
                    if i == 100:
                        raise RuntimeError("сбой на 100-м пункте")
                    f.write(f"{c.doc_id}\t{c.clause_id}\n")
        except RuntimeError:
            pass
        print("после сбоя файл не испорчен:", out.read_text(encoding="utf-8").strip())
        with AtomicWrite(out) as f:
            f.writelines(f"{c.doc_id}\t{c.clause_id}\n" for c in clauses)
        print("после успешной записи строк:", len(out.read_text(encoding="utf-8").splitlines()))

    calls = {"n": 0}

    @retry(times=3)
    def flaky_read() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("диск занят")
        return "ok"

    print("retry:", flaky_read(), "с попытки", calls["n"])

    print("\n== 5a. CPU-bound: попарный Жаккар на чистом Python ==")
    texts = [c.text for c in clauses]
    reps, workers = 4, 4
    with timer("последовательно") as t_seq:
        base = near_dups_chunk((texts, texts, reps))
    with timer("потоки ×4") as t_thr, ThreadPoolExecutor(workers) as ex:
        thr = sum(ex.map(near_dups_chunk, [(ch, texts, reps) for ch in chunks(texts, workers)]))
    with timer("процессы ×4") as t_proc, ProcessPoolExecutor(workers) as ex:
        proc = sum(ex.map(near_dups_chunk, [(ch, texts, reps) for ch in chunks(texts, workers)]))
    assert base == thr == proc
    print(f"пар ≥ 0.5: {base // reps}; ускорение: потоки ×{t_seq['s'] / t_thr['s']:.2f}, "
          f"процессы ×{t_seq['s'] / t_proc['s']:.2f}")

    print("\n== 5b. IO-bound: 64 вызова сервиса по 50 мс ==")
    n = 64
    with timer("последовательно") as s_seq:
        [call_service_sync(i) for i in range(n)]
    with timer("потоки ×16") as s_thr, ThreadPoolExecutor(16) as ex:
        list(ex.map(call_service_sync, range(n)))
    with timer("asyncio.gather (≤32)") as s_async:
        asyncio.run(gather_calls(n))
    with timer("процессы ×4") as s_proc, ProcessPoolExecutor(4) as ex:
        list(ex.map(call_service_sync, range(n)))
    print(f"ускорение: потоки ×{s_seq['s'] / s_thr['s']:.1f}, asyncio ×{s_seq['s'] / s_async['s']:.1f}, "
          f"процессы ×{s_seq['s'] / s_proc['s']:.1f}")

    print("\n== 6. cProfile: где тратится время сборки датасета намерений ==")
    from bimai.ds.build import build_intents
    prof = cProfile.Profile()
    prof.enable()
    rows = build_intents()
    prof.disable()
    s = io.StringIO()
    st = pstats.Stats(prof, stream=s).strip_dirs().sort_stats("cumulative")
    st.print_stats(12)
    print(f"строк {len(rows)}")
    lines = [ln for ln in s.getvalue().splitlines() if ln.strip()]
    start = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("ncalls"))
    print("\n".join(lines[start:start + 13]))


if __name__ == "__main__":
    main()
