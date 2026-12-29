# ch02/lab02_1_tokenizers.py
"""Лаба 02.1. Токенизаторы на текстах норм.

1. Учим свой маленький BPE на корпусе (300 слияний) — видно, как из букв вырастают «кусочки слов».
2. Сравниваем готовые токенизаторы: Qwen3 (byte-level BPE), multilingual-e5 (SentencePiece/Unigram, XLM-R),
   bert-base-multilingual (WordPiece), GPT-2 (byte-level BPE, обучен почти только на английском).
   Метрика — токенов на пункт и символов на токен.
3. Одно и то же предложение по-русски и по-английски; как режутся числа и единицы.

    python ch02/lab02_1_tokenizers.py
"""
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from transformers import AutoTokenizer  # noqa: E402

from bimai.corpus import load_clauses  # noqa: E402

TOKENIZERS = {
    "Qwen3 (BPE)": "Qwen/Qwen3-0.6B",
    "e5 (Unigram)": "intfloat/multilingual-e5-small",
    "mBERT (WordPiece)": "google-bert/bert-base-multilingual-cased",
    "GPT-2 (BPE, EN)": "openai-community/gpt2",
}
PAIR = (
    "Нормативный вес снегового покрова для IV снегового района принимается равным 2.0 кПа.",
    "The normative ground snow load for snow region IV is taken equal to 2.0 kPa.",
)
SNIPPETS = ["1.5 кПа", "24 000 руб.", "R0тр = 3.35 м²·°С/Вт", "B25", "УР-03-002", "0.4×0.4 м", "γf = 1.4"]


# ---------------------------------------------------------------- 1. свой BPE за 30 строк

def train_bpe(texts: list[str], n_merges: int) -> list[tuple[str, str]]:
    """Классический BPE (Sennrich et al., 2016): слово = последовательность символов + '</w>';
    на каждом шаге сливаем самую частую пару соседних символов."""
    words = Counter(w for t in texts for w in re.findall(r"\w+|[^\w\s]", t.lower()))
    vocab = {tuple(w) + ("</w>",): c for w, c in words.items()}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for sym, c in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pairs[a, b] += c
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        merges.append(best)
        new_vocab = {}
        for sym, c in vocab.items():
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1]); i += 2
                else:
                    out.append(sym[i]); i += 1
            new_vocab[tuple(out)] = c
        vocab = new_vocab
    return merges


def apply_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    sym = list(word.lower()) + ["</w>"]
    for a, b in merges:                   # слияния применяются в порядке обучения
        i = 0
        while i < len(sym) - 1:
            if sym[i] == a and sym[i + 1] == b:
                sym[i:i + 2] = [a + b]
            else:
                i += 1
    return sym


def main() -> None:
    clauses = load_clauses()
    texts = [c.text for c in clauses]
    print(f"корпус: {len(clauses)} пунктов, {sum(map(len, texts)):,} символов\n".replace(",", " "))

    merges = train_bpe(texts, 300)
    print("=== Свой BPE: первые 12 слияний ===")
    print(", ".join(f"{a}+{b}" for a, b in merges[:12]))
    for w in ("нагрузка", "снеговой", "фундамента", "железобетон"):
        print(f"  {w:12s} → {apply_bpe(w, merges)}")

    print("\n=== Готовые токенизаторы на корпусе ===")
    print(f"{'токенизатор':20s} {'словарь':>8s} {'ток/пункт':>10s} {'симв/ток':>9s} {'макс':>6s}")
    toks = {}
    for name, repo in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        toks[name] = tok
        lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        print(f"{name:20s} {len(tok):8d} {sum(lens) / len(lens):10.1f} "
              f"{sum(map(len, texts)) / sum(lens):9.2f} {max(lens):6d}")

    print("\n=== Русский и английский: одно и то же предложение ===")
    for name, tok in toks.items():
        ru, en = (len(tok(s, add_special_tokens=False)["input_ids"]) for s in PAIR)
        print(f"{name:20s} RU {ru:3d}  EN {en:3d}  RU/EN = {ru / en:.2f}")

    print("\n=== Числа и единицы ===")
    for name in ("Qwen3 (BPE)", "e5 (Unigram)", "mBERT (WordPiece)"):
        tok = toks[name]
        print(f"-- {name}")
        for s in SNIPPETS:
            if name.startswith("Qwen"):   # byte-level BPE: показываем декодированные куски, а не байтовые символы
                pieces = [tok.decode([i]) for i in tok(s, add_special_tokens=False)["input_ids"]]
            else:
                pieces = tok.tokenize(s)
            print(f"   {s:22s} → {pieces}")


if __name__ == "__main__":
    main()
