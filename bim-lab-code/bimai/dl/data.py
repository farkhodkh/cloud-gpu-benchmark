"""Данные для PyTorch (гл. 18): токенизатор, Dataset, collate, сэмплер.

Почему свой словарь, а не токенизатор rubert-tiny2. Цель главы — увидеть весь путь «текст → индексы → батч»
своими руками, без скрытой магии и без скачивания модели. Готовые субсловные токенизаторы (WordPiece, BPE)
разбираются в гл. 02 и используются в гл. 19. Здесь — простая и прозрачная схема в духе fastText:

    слово                      → его индекс (если слово есть в словаре) + индексы его символьных триграмм
                                 («фундамент» → фундамент #<фу #фун #унд … #нт>);
    незнакомое слово           → только триграммы («фундаменнт» → #<фу #фун #унд …);
    число                      → <num> (для намерения важно, ЧТО число есть, а не какое);
    ничего не нашлось          → <unk>.

Режим mode="oov" (триграммы только для незнакомых слов) короче, но заметно хуже на ручном тесте — лаба 18.2
меряет разницу. Триграммы делают модель устойчивой к опечаткам и словоформам в ручном тесте (гл. 17): «котлована», «котлован»
и «катлован» делят большую часть триграмм.

    vocab = Vocab.build(train_texts)                      # словарь только по train — никакой утечки из test
    ds = IntentDataset(texts, labels, vocab, max_len=128)  # токенизация один раз в __init__
    dl = DataLoader(ds, batch_size=32, sampler=EpochShuffleSampler(len(ds), seed=18), collate_fn=PadCollator())
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch.utils.data import Dataset, Sampler

PREPARED_DIR = Path("runs/ch17/prepared")
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
NUM_RE = re.compile(r"^\d+$")                     # «2.5» токенизатор режет на 2 . 5 → <num> . <num>
PAD, UNK, NUM = "<pad>", "<unk>", "<num>"


def normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def words(text: str) -> list[str]:
    return [NUM if NUM_RE.match(t) else t for t in TOKEN_RE.findall(normalize(text))]


def char_ngrams(word: str, n: int = 3) -> list[str]:
    w = f"<{word}>"
    return [f"#{w[i:i + n]}" for i in range(len(w) - n + 1)]


@dataclass
class Vocab:
    """Словарь: служебные токены, слова и символьные триграммы (#xyz). Индекс 0 — паддинг."""

    itos: list[str] = field(default_factory=lambda: [PAD, UNK, NUM])
    ngram: int = 3
    mode: str = "always"     # always — слово + все его триграммы; oov — триграммы только для незнакомых слов

    def __post_init__(self):
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    @property
    def pad_id(self) -> int:
        return 0

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts: Sequence[str], min_freq: int = 2, max_words: int = 20000, max_ngrams: int = 20000,
              ngram: int = 3, mode: str = "always") -> Vocab:
        wc: Counter[str] = Counter()
        for t in texts:
            wc.update(words(t))
        gc: Counter[str] = Counter()
        for w, c in wc.items():
            if w not in (NUM,) and w.isalnum():
                for g in char_ngrams(w, ngram):
                    gc[g] += c
        # сортировка (−частота, строка) — словарь детерминирован и не зависит от порядка строк
        ws = [w for w, c in sorted(wc.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_freq and w != NUM]
        gs = [g for g, c in sorted(gc.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_freq]
        return cls([PAD, UNK, NUM] + ws[:max_words] + gs[:max_ngrams], ngram, mode)

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        ids: list[int] = []
        for w in words(text):
            i = self.stoi.get(w)
            if i is not None:
                ids.append(i)
                if self.mode == "oov":
                    continue
            sub = [self.stoi[g] for g in char_ngrams(w, self.ngram) if g in self.stoi]
            if i is None and not sub:
                sub = [self.stoi[UNK]]
            ids.extend(sub)
        if not ids:
            ids = [self.stoi[UNK]]
        return ids[:max_len] if max_len else ids

    def coverage(self, texts: Sequence[str]) -> dict[str, float]:
        """Доля слов: известных целиком / разобранных на триграммы / неизвестных (<unk>)."""
        known = sub = unk = 0
        for t in texts:
            for w in words(t):
                if w in self.stoi:
                    known += 1
                elif any(g in self.stoi for g in char_ngrams(w, self.ngram)):
                    sub += 1
                else:
                    unk += 1
        n = max(known + sub + unk, 1)
        return {"word": known / n, "ngrams": sub / n, "unk": unk / n}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"ngram": self.ngram, "mode": self.mode, "itos": self.itos},
                                         ensure_ascii=False),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["itos"], d["ngram"], d.get("mode", "always"))


# ---------------------------------------------------------------- выгрузки гл. 17


def ensure_prepared(prepared: Path = PREPARED_DIR) -> Path:
    """Если выгрузки гл. 17 нет — собрать её той же командой, что в лабе 17.5 (детерминированно, ~1 с)."""
    if not (prepared / "pytorch" / "train.jsonl").exists():
        subprocess.run([sys.executable, "-m", "bimai.ds.prepare", "--out", str(prepared)], check=True,
                       stdout=subprocess.DEVNULL)
    return prepared


def load_prepared(split: str, prepared: Path = PREPARED_DIR) -> tuple[list[str], list[int]]:
    """Читает runs/ch17/prepared/pytorch/{split}.jsonl → (тексты, метки). Метки — индексы INTENTS."""
    p = ensure_prepared(prepared) / "pytorch" / f"{split}.jsonl"
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
    return [r["text"] for r in rows], [int(r["label"]) for r in rows]


def label_names(prepared: Path = PREPARED_DIR) -> list[str]:
    m = json.loads((ensure_prepared(prepared) / "pytorch" / "label_map.json").read_text(encoding="utf-8"))
    return [m["id2label"][str(i)] for i in range(len(m["id2label"]))]


# ---------------------------------------------------------------- Dataset и collate


class IntentDataset(Dataset):
    """Тексты намерений → индексы токенов.

    pretokenize=True  — токенизация один раз в __init__ (правильно);
    pretokenize=False — токенизация в каждом __getitem__, каждую эпоху заново (антипаттерн; лаба 18.5 его меряет).
    """

    def __init__(self, texts: Sequence[str], labels: Sequence[int], vocab: Vocab, max_len: int = 128,
                 pretokenize: bool = True):
        self.texts, self.labels, self.vocab, self.max_len = list(texts), list(labels), vocab, max_len
        self.pretokenize = pretokenize
        self.ids = [vocab.encode(t, max_len) for t in self.texts] if pretokenize else None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> dict:
        ids = self.ids[i] if self.ids is not None else self.vocab.encode(self.texts[i], self.max_len)
        return {"input_ids": ids, "labels": self.labels[i]}


class PadCollator:
    """Собирает батч из примеров разной длины.

    pad_to=None — динамический паддинг: до самого длинного примера в батче (обычно 10–30 токенов);
    pad_to=N    — статический паддинг до N (так делают по незнанию; лаба 18.5 показывает цену).
    Класс, а не lambda: при num_workers > 0 на macOS (spawn) collate_fn должна сериализоваться pickle.
    """

    def __init__(self, pad_id: int = 0, pad_to: int | None = None):
        self.pad_id, self.pad_to = pad_id, pad_to

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        T = self.pad_to or max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), T), self.pad_id, dtype=torch.long)
        for k, b in enumerate(batch):
            x = b["input_ids"][:T]
            ids[k, :len(x)] = torch.tensor(x, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": ids != self.pad_id,
                "labels": torch.tensor([b["labels"] for b in batch], dtype=torch.long)}


class EmbeddingDataset(Dataset):
    """Готовые векторы (например, замороженные e5) + метки → {"embeddings", "labels"}."""

    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict:
        return {"embeddings": self.X[i], "labels": self.y[i]}


class EpochShuffleSampler(Sampler[int]):
    """Перемешивание, которое зависит только от (seed, epoch).

    Порядок примеров в эпохе e всегда один и тот же — после восстановления из checkpoint данные идут в том же
    порядке, что и без остановки. Тот же приём (set_epoch) использует DistributedSampler в DDP.
    """

    def __init__(self, n: int, seed: int = 0, shuffle: bool = True):
        self.n, self.seed, self.shuffle, self.epoch = n, seed, shuffle, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            return iter(range(self.n))
        g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g).tolist())

    def __len__(self) -> int:
        return self.n


def make_intent_loaders(batch_size: int = 32, max_len: int = 128, seed: int = 18, num_workers: int = 0,
                        prepared: Path = PREPARED_DIR, min_freq: int = 2, pad_to: int | None = None,
                        pretokenize: bool = True, mode: str = "always"):
    """Словарь по train + DataLoader'ы train/val/test. Возвращает (vocab, {"train": dl, "val": dl, "test": dl})."""
    from torch.utils.data import DataLoader

    data = {s: load_prepared(s, prepared) for s in ("train", "val", "test")}
    vocab = Vocab.build(data["train"][0], min_freq=min_freq, mode=mode)
    coll = PadCollator(vocab.pad_id, pad_to)
    loaders = {}
    for s, (x, y) in data.items():
        ds = IntentDataset(x, y, vocab, max_len, pretokenize)
        sampler = EpochShuffleSampler(len(ds), seed, shuffle=(s == "train"))
        loaders[s] = DataLoader(ds, batch_size=batch_size if s == "train" else 128, sampler=sampler,
                                collate_fn=coll, num_workers=num_workers,
                                persistent_workers=num_workers > 0)
    return vocab, loaders


_E5 = {}


def e5_features(texts: Sequence[str], cache_dir: str = "runs/cache", device: str = "cpu"):
    """Замороженные эмбеддинги intfloat/multilingual-e5-small (гл. 04) с префиксом 'query: ', кэш на диске.
    Первый вызов ~10–30 с на CPU, повторный — чтение .npy. Модель загружается один раз на процесс."""
    import logging
    import os

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for name in ("sentence_transformers", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    from bimai.embed import CachedEmbedder, E5Embedder

    if (cache_dir, device) not in _E5:
        _E5[(cache_dir, device)] = CachedEmbedder(E5Embedder(device=device), cache_dir, kinds=("query",))
    return _E5[(cache_dir, device)].encode(list(texts), "query")
