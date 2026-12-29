# ch18/lab18_1_tensors_autograd.py
"""Лаба 18.1. Тензоры и autograd с первых принципов на данных NormaBIM.

1) тензоры: dtype, shape, view/reshape, broadcasting (маска паддинга × эмбеддинги), устройства CPU/MPS/CUDA;
2) логистическая регрессия (softmax, 6 намерений) на TF-IDF признаках гл. 17:
   градиент вручную по формуле против autograd — совпадение до 1e-7; обучение обоими способами;
3) gradcheck: численная проверка градиента своей функции (float64);
4) вычислительный граф: grad_fn, next_functions, листья и промежуточные тензоры, detach, no_grad;
5) воспроизводимость: одинаковый seed → одинаковые числа.

    python ch18/lab18_1_tensors_autograd.py        # ~20 с на CPU
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.dl.data import label_names, load_prepared  # noqa: E402
from bimai.dl.models import masked_mean  # noqa: E402
from bimai.dl.train import macro_f1, resolve_device  # noqa: E402

torch.manual_seed(18)
warnings.filterwarnings("ignore", message="Input #")       # gradcheck в float32 предупреждает — мы так и задумали


def part1_tensors() -> None:
    print("== 1. Тензоры, формы, broadcasting, устройства ==")
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print(f"x: shape={tuple(x.shape)} dtype={x.dtype} device={x.device} stride={x.stride()} contiguous={x.is_contiguous()}")
    xt = x.T
    print(f"x.T: stride={xt.stride()} contiguous={xt.is_contiguous()} — та же память (data_ptr равны: "
          f"{xt.data_ptr() == x.data_ptr()})")
    try:
        xt.view(6)
    except RuntimeError as e:
        print(f"x.T.view(6) → RuntimeError: {str(e)[:60]}…  → нужен reshape (копия) или .contiguous()")
    print(f"x.T.reshape(6) = {xt.reshape(6).tolist()}")

    # батч из 2 «предложений» по 4 токена, эмбеддинги размера 3; второе предложение короче (2 токена + 2 паддинга)
    emb = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    print(f"emb {tuple(emb.shape)} × mask[..., None] {tuple(mask[..., None].shape)} → broadcasting по последней оси")
    naive = emb.mean(1)
    right = masked_mean(emb, mask)
    print(f"среднее с паддингом   (неверно): {naive[1].tolist()}")
    print(f"среднее только по токенам (верно): {right[1].tolist()}")
    a, b = torch.ones(3, 1), torch.ones(1, 4)
    print(f"(3,1) + (1,4) → {tuple((a + b).shape)};  (3,) + (4,) → ", end="")
    try:
        torch.ones(3) + torch.ones(4)
    except RuntimeError as e:
        print(f"ошибка: {str(e)[:70]}…")

    dev = resolve_device()
    print(f"доступные устройства: cpu, cuda={torch.cuda.is_available()}, mps={torch.backends.mps.is_available()}; "
          f"auto → {dev}")
    for d in ["cpu"] + ([str(dev)] if dev.type != "cpu" else []):
        m = torch.randn(2048, 2048, device=d)
        _ = m @ m
        if d == "mps":
            torch.mps.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            _ = m @ m
        if d == "mps":
            torch.mps.synchronize()
        if d.startswith("cuda"):
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / 10
        print(f"  matmul 2048×2048 fp32 на {d:<4}: {dt * 1e3:6.2f} мс  ({2 * 2048 ** 3 / dt / 1e9:6.0f} GFLOPS)")
    try:
        torch.ones(2, device=dev) + torch.ones(2)   # CPU-тензор с GPU-тензором
        if dev.type != "cpu":
            print("  (сложение скаляроподобных тензоров разрешено не всегда — не полагайтесь)")
    except RuntimeError as e:
        print(f"  смешали устройства: {str(e)[:80]}…")


def softmax_ce_manual(W, b, X, Y, lam):
    """Прямой проход и градиент вручную. Z = XW + b; P = softmax(Z); L = −mean(log P[y]) + λ/2·||W||²."""
    Z = X @ W + b
    Z = Z - Z.max(1, keepdim=True).values             # численная устойчивость: exp не переполнится
    P = Z.exp() / Z.exp().sum(1, keepdim=True)
    N = X.shape[0]
    loss = -(P[torch.arange(N), Y]).log().mean() + lam / 2 * (W ** 2).sum()
    G = P.clone()
    G[torch.arange(N), Y] -= 1.0                       # dL/dZ = (P − onehot(Y)) / N
    G /= N
    dW = X.T @ G + lam * W
    db = G.sum(0)
    return loss, dW, db


def part2_logreg() -> None:
    print("\n== 2. Логистическая регрессия на TF-IDF: градиент вручную vs autograd ==")
    xtr, ytr = load_prepared("train")
    xte, yte = load_prepared("test")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=3000)
    Xtr = torch.tensor(vec.fit_transform(xtr).toarray(), dtype=torch.float32)
    Xte = torch.tensor(vec.transform(xte).toarray(), dtype=torch.float32)
    Ytr, Yte = torch.tensor(ytr), torch.tensor(yte)
    C, D, lam = len(label_names()), Xtr.shape[1], 1e-4
    print(f"X_train {tuple(Xtr.shape)}, классов {C}")

    W = (torch.randn(D, C) * 0.01).requires_grad_()
    b = torch.zeros(C, requires_grad=True)
    loss_m, dW_m, db_m = softmax_ce_manual(W.detach(), b.detach(), Xtr, Ytr, lam)
    loss_a = torch.nn.functional.cross_entropy(Xtr @ W + b, Ytr) + lam / 2 * (W ** 2).sum()
    loss_a.backward()
    print(f"loss вручную {loss_m.item():.6f} | autograd {loss_a.item():.6f}")
    print(f"max |dW_вручную − dW_autograd| = {(dW_m - W.grad).abs().max().item():.2e};  "
          f"max |db − db| = {(db_m - b.grad).abs().max().item():.2e}")

    def train(manual: bool, steps: int = 300, lr: float = 2.0):
        torch.manual_seed(18)
        W = (torch.randn(D, C) * 0.01).requires_grad_(not manual)
        b = torch.zeros(C, requires_grad=not manual)
        opt = None if manual else torch.optim.SGD([W, b], lr=lr)
        hist = []
        for s in range(steps):
            if manual:
                loss, dW, db = softmax_ce_manual(W, b, Xtr, Ytr, lam)
                W -= lr * dW                                  # шаг градиентного спуска руками
                b -= lr * db
            else:
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(Xtr @ W + b, Ytr) + lam / 2 * (W ** 2).sum()
                loss.backward()
                opt.step()
            if s in (0, 99, 299):
                hist.append(round(loss.item(), 4))
        with torch.no_grad():
            pred = (Xte @ W + b).argmax(1)
        return hist, macro_f1(Yte.numpy(), pred.numpy(), C)

    for manual in (True, False):
        hist, f1 = train(manual)
        print(f"{'вручную ' if manual else 'autograd'}: loss на шагах 1/100/300 = {hist}, test macro-F1 = {f1:.3f}")
    print("(это та же модель, что LogisticRegression в гл. 17, но без word-n-грамм и с простым SGD — "
          "поэтому F1 ниже 0.867)")


def part3_gradcheck() -> None:
    print("\n== 3. gradcheck: численная проверка градиента ==")

    def masked_mean_ce(emb, W, mask, y):
        return torch.nn.functional.cross_entropy(masked_mean(emb, mask) @ W, y)

    emb = torch.randn(4, 5, 8, dtype=torch.float64, requires_grad=True)
    W = torch.randn(8, 6, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    y = torch.tensor([0, 2, 5, 1])
    ok = torch.autograd.gradcheck(lambda e, w: masked_mean_ce(e, w, mask, y), (emb, W), eps=1e-6, atol=1e-5)
    print(f"gradcheck(masked_mean → linear → CE), float64: {ok}")
    try:
        torch.autograd.gradcheck(lambda e, w: masked_mean_ce(e, w, mask, y), (emb.float().detach().requires_grad_(),
                                                                              W.float().detach().requires_grad_()),
                                 eps=1e-6, atol=1e-5)
    except Exception as e:  # noqa: BLE001
        print(f"то же в float32: {type(e).__name__} — {str(e).splitlines()[0][:90]}")

    class BadSquare(torch.autograd.Function):
        """Своя функция с ошибкой в backward: d(x²)/dx записали как x вместо 2x."""
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * x

        @staticmethod
        def backward(ctx, g):
            (x,) = ctx.saved_tensors
            return g * x

    x = torch.randn(5, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(BadSquare.apply, (x,), raise_exception=False)
    print(f"gradcheck своей функции с ошибкой в backward: {ok} — ошибка поймана")


def part4_graph() -> None:
    print("\n== 4. Вычислительный граф ==")
    w = torch.randn(3, 2, requires_grad=True)        # лист (leaf): создан пользователем, requires_grad=True
    x = torch.randn(4, 3)                            # данные: градиент не нужен
    h = x @ w                                        # промежуточный тензор: есть grad_fn
    h.retain_grad()                                  # без этого .grad у не-листа не сохраняется
    loss = torch.relu(h).sum()
    print(f"w.is_leaf={w.is_leaf}, h.is_leaf={h.is_leaf}, h.grad_fn={type(h.grad_fn).__name__}")

    def walk(fn, depth=0):
        if fn is None:
            return
        print("   " * depth + f"└ {type(fn).__name__}")
        for nxt, _ in fn.next_functions:
            walk(nxt, depth + 1)

    print("граф от loss к листьям:")
    walk(loss.grad_fn)
    loss.backward()
    print(f"w.grad.shape={tuple(w.grad.shape)}, h.grad (retain_grad) = 1 там, где h>0: "
          f"{h.grad.flatten()[:4].tolist()}")
    try:
        loss.backward()
    except RuntimeError as e:
        print(f"повторный backward: {str(e)[:75]}…  (граф освобождается после backward; retain_graph=True — если нужно)")
    with torch.no_grad():
        y = x @ w
    print(f"под no_grad: y.requires_grad={y.requires_grad}; detach(): {(x @ w).detach().requires_grad}")
    with torch.inference_mode():
        z = x @ w
    print(f"под inference_mode: z.is_inference()={z.is_inference()} — ещё дешевле no_grad, но z нельзя потом "
          f"использовать в обучении")
    w.grad = None
    for _ in range(2):
        (x @ w).sum().backward()
    print(f"градиенты накапливаются: после 2 backward w.grad = 2 × градиент одного: "
          f"{torch.allclose(w.grad, 2 * x.sum(0, keepdim=True).T.expand(3, 2))} → zero_grad() перед шагом")


def part5_repro() -> None:
    print("\n== 5. Воспроизводимость ==")
    torch.manual_seed(18)
    a = torch.randn(3)
    torch.manual_seed(18)
    b = torch.randn(3)
    torch.manual_seed(19)
    c = torch.randn(3)
    print(f"seed 18: {a.tolist()}\nseed 18: {b.tolist()} (равны: {torch.equal(a, b)})\nseed 19: {c.tolist()}")
    g = torch.Generator().manual_seed(18)
    print(f"свой Generator не зависит от глобального состояния: {torch.randperm(8, generator=g).tolist()}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    part1_tensors()
    part2_logreg()
    part3_gradcheck()
    part4_graph()
    part5_repro()
    print(f"\nвремя лабы: {time.perf_counter() - t0:.1f} с")
