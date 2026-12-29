# ch17/lab17_2_numpy.py
"""Лаба 17.2. NumPy на эмбеддингах норм: ndarray, broadcasting, индексация, векторизация косинусного поиска,
раскладка памяти (C/F, strides, view/copy), float32 против float64, линейная алгебра (SVD/PCA, lstsq), Generator.

Эмбеддинги — intfloat/multilingual-e5-small (гл. 04) через bimai.embed.E5Embedder с кэшем в runs/cache:
первый запуск ~15 с на CPU, повторный — из .npy.

    python ch17/lab17_2_numpy.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.corpus import load_clauses  # noqa: E402
from bimai.embed import CachedEmbedder, E5Embedder, load_golden  # noqa: E402


def bench(fn, repeat: int = 5) -> float:
    """Лучшее из repeat запусков, мс. Лучшее, а не среднее: меньше шума от фоновых процессов."""
    best = math.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000


def main() -> None:
    clauses = load_clauses()
    golden = load_golden()
    emb = CachedEmbedder(E5Embedder(device="cpu"), "runs/cache", kinds=("passage", "query"))
    P = emb.encode([c.text for c in clauses], "passage")      # (245, 384)
    Q = emb.encode([g["question"] for g in golden], "query")   # (80, 384)

    print("== 1. ndarray: форма, тип, память ==")
    for name, a in (("P", P), ("Q", Q)):
        print(f"{name}: shape={a.shape} dtype={a.dtype} nbytes={a.nbytes / 1024:.0f} КБ "
              f"strides={a.strides} C={a.flags.c_contiguous} F={a.flags.f_contiguous}")
    print(f"нормы строк P: min={np.linalg.norm(P, axis=1).min():.4f} max={np.linalg.norm(P, axis=1).max():.4f}")

    print("\n== 2. Косинусный поиск: циклы против векторизации (80 вопросов × 245 пунктов) ==")
    Pl, Ql = P.tolist(), Q.tolist()

    def pure_python():
        out = []
        for q in Ql:
            scores = [sum(a * b for a, b in zip(q, p)) for p in Pl]
            out.append(max(range(len(scores)), key=scores.__getitem__))
        return out

    def numpy_rows():
        return [int(np.argmax([q @ p for p in P])) for q in Q]

    def numpy_matmul():
        return (Q @ P.T).argmax(axis=1)

    t_py, t_rows, t_mm = bench(pure_python, 1), bench(numpy_rows, 3), bench(numpy_matmul, 20)
    assert pure_python() == numpy_rows() == numpy_matmul().tolist()
    print(f"чистый Python {t_py:8.1f} мс\nNumPy по строкам {t_rows:6.1f} мс\nQ @ P.T {t_mm:14.3f} мс  "
          f"→ ×{t_py / t_mm:,.0f} быстрее Python".replace(",", " "))

    # качество поиска (метрики — как в гл. 04): совпадает ли top-1 / top-5 с эталонным пунктом
    keys = [(c.doc_id, c.clause_id) for c in clauses]
    S = Q @ P.T
    top5 = np.argpartition(-S, 5, axis=1)[:, :5]                # O(n) вместо полной сортировки
    top5 = np.take_along_axis(top5, np.argsort(-np.take_along_axis(S, top5, 1), axis=1), 1)
    gold = [{(g["doc_id"], g["clause_id"]) for g in q["gold"]} for q in golden]
    hit = np.array([[keys[j] in gs for j in row] for row, gs in zip(top5, gold)])
    print(f"recall@1 = {hit[:, 0].mean():.3f}, recall@5 = {hit.any(axis=1).mean():.3f} (e5-small, пункт целиком)")

    print("\n== 3. Масштаб: 100 000 векторов, Generator с seed ==")
    rng = np.random.default_rng(17)
    X = rng.standard_normal((100_000, 384), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)              # broadcasting: (N,384) / (N,1)
    t_loop = bench(lambda: [float(X[i] @ Q[0]) for i in range(20_000)], 1) * 5   # 20k → оценка на 100k
    t_vec = bench(lambda: X @ Q[0], 10)
    t_batch = bench(lambda: X @ Q.T, 5)
    print(f"цикл по строкам (оценка на 100k): {t_loop:7.1f} мс; X @ q: {t_vec:5.2f} мс; "
          f"X @ Q.T (80 запросов): {t_batch:6.1f} мс = {t_batch / 80:.2f} мс/запрос")
    s = X @ Q[0]
    t_sort = bench(lambda: np.argsort(-s)[:10], 10)
    t_part = bench(lambda: np.argpartition(-s, 10)[:10], 10)
    print(f"top-10: argsort {t_sort:.2f} мс, argpartition {t_part:.2f} мс")
    r1 = np.random.default_rng(17).standard_normal(3)
    r2 = np.random.default_rng(17).standard_normal(3)
    child = np.random.default_rng(17).spawn(2)                  # независимые потоки для процессов
    print(f"тот же seed → те же числа: {np.array_equal(r1, r2)}; spawn: {[round(float(c.random()), 4) for c in child]}")

    print("\n== 4. Broadcasting и его цена по памяти ==")
    A, B = Q[:80], P[:245]
    d_naive = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)    # промежуточный тензор (80, 245, 384)
    d_fast = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    print(f"промежуточный тензор: {(80 * 245 * 384 * 4) / 2**20:.1f} МиБ против {(80 * 245 * 4) / 1024:.0f} КиБ; "
          f"max |разница| = {np.abs(d_naive - d_fast).max():.2e}")
    print(f"время: наивно {bench(lambda: ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 5):.1f} мс, "
          f"через A·Bᵀ {bench(lambda: (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 5):.2f} мс")

    print("\n== 5. Индексация: срез — view, маска и fancy — copy ==")
    view = P[10:20]
    mask = np.array(["|" in c.text for c in clauses])
    fancy = P[[0, 5, 7]]
    print(f"срез: shares_memory={np.shares_memory(view, P)}, есть base (это view): {view.base is not None}")
    print(f"маска (пункты с таблицами, {mask.sum()} шт.): shares_memory={np.shares_memory(P[mask], P)}")
    print(f"fancy P[[0,5,7]]: shares_memory={np.shares_memory(fancy, P)}")
    v = P[:, :4]
    print(f"P[:, :4]: view, но не непрерывный: C={v.flags.c_contiguous}, strides={v.strides}")
    T = P.T
    print(f"P.T: view со strides {T.strides} (поменялись местами), C={T.flags.c_contiguous} F={T.flags.f_contiguous}")

    print("\n== 6. Раскладка памяти: C-order против F-order ==")
    M = rng.standard_normal((4000, 4000))                       # float64, C-order
    MF = np.asfortranarray(M)
    print(f"C: strides={M.strides}; F: strides={MF.strides}")
    print(f"сумма по строкам: C {bench(lambda: M.sum(axis=1), 5):.1f} мс, F {bench(lambda: MF.sum(axis=1), 5):.1f} мс")
    print(f"копия строки 0: C {bench(lambda: M[0].copy(), 50) * 1000:.1f} мкс, "
          f"F {bench(lambda: MF[0].copy(), 50) * 1000:.1f} мкс")
    print(f"цикл по 4000 столбцам M[:, j].sum(): C {bench(lambda: [M[:, j].sum() for j in range(4000)], 3):.1f} мс, "
          f"F {bench(lambda: [MF[:, j].sum() for j in range(4000)], 3):.1f} мс")

    print("\n== 7. float32 против float64 ==")
    X64 = X.astype(np.float64)
    Q64 = Q.astype(np.float64)
    s32, s64 = X @ Q.T, X64 @ Q64.T
    same_top = (np.argsort(-s32, axis=0)[:10] == np.argsort(-s64, axis=0)[:10]).mean()
    print(f"память X: float32 {X.nbytes / 2**20:.0f} МиБ, float64 {X64.nbytes / 2**20:.0f} МиБ")
    print(f"X @ Q.T: float32 {bench(lambda: X @ Q.T, 5):.1f} мс, float64 {bench(lambda: X64 @ Q64.T, 5):.1f} мс")
    print(f"max |s32 − s64| = {np.abs(s32 - s64).max():.2e}; совпадение top-10: {same_top:.3f}")
    print(f"float16: {np.float16(2049)} (целые > 2048 не представимы), eps float32={np.finfo(np.float32).eps:.1e}")

    print("\n== 8. Линейная алгебра: SVD/PCA и наименьшие квадраты ==")
    Pc = P - P.mean(axis=0)
    U, sv, Vt = np.linalg.svd(Pc, full_matrices=False)
    ev = sv ** 2 / (sv ** 2).sum()
    k90 = int(np.searchsorted(np.cumsum(ev), 0.9) + 1)
    print(f"SVD: первые 3 компоненты объясняют {ev[:3].sum():.1%} дисперсии; для 90 % нужно {k90} из 384")
    Z = Pc @ Vt[:k90].T
    S_red = (Q - P.mean(0)) @ Vt[:k90].T @ Z.T
    print(f"поиск в {k90}-мерном PCA: recall@1 = "
          f"{np.mean([keys[j] in gs for j, gs in zip(S_red.argmax(1), gold)]):.3f}")
    n_words = np.array([len(c.text.split()) for c in clauses], dtype=float)
    n_chars = np.array([len(c.text) for c in clauses], dtype=float)
    Xd = np.column_stack([np.ones_like(n_words), n_words])      # [1, x] — свободный член
    (b0, b1), *_ = np.linalg.lstsq(Xd, n_chars, rcond=None)
    r2 = 1 - ((n_chars - Xd @ [b0, b1]) ** 2).sum() / ((n_chars - n_chars.mean()) ** 2).sum()
    print(f"lstsq: символов ≈ {b0:.1f} + {b1:.2f}·слов, R² = {r2:.3f}")

    Path("runs/ch17").mkdir(parents=True, exist_ok=True)
    np.save("runs/ch17/clause_e5.npy", P)
    print("\nэмбеддинги пунктов сохранены: runs/ch17/clause_e5.npy (для кластеризации в лабе 17.4)")


if __name__ == "__main__":
    main()
