"""Свой токенизатор на корпусе норм (библиотека `tokenizers`) и метрики фертильности.

    tk = train_tokenizer("bpe", texts, vocab_size=8000)       # bpe | wordpiece | unigram
    fast = to_transformers(tk, "bpe")                          # PreTrainedTokenizerFast: save_pretrained, __call__
    fertility(fast, held_out_texts)                            # токенов на слово, символов на токен, UNK, …

Фертильность (fertility) — среднее число токенов на слово. 1.0 — каждое слово один токен; 3.0 — слово режется на
три куска. Больше токенов → длиннее последовательность → дороже внимание (O(n²)) и меньше текста в контексте.
"""
from __future__ import annotations

import re
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
WORD = re.compile(r"\w+", re.U)


def train_tokenizer(kind: str, texts: Iterable[str], vocab_size: int = 8000, min_frequency: int = 2) -> Tokenizer:
    """Три алгоритма — одинаковая обвязка: нормализация NFKC, разбиение по пробелам/пунктуации/цифрам,
    обучение на итераторе строк, пост-процессор [CLS] … [SEP] (как у BERT, чтобы подать в энкодер)."""
    if kind == "bpe":
        tk = Tokenizer(models.BPE(unk_token="[UNK]"))
        tr = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIAL,
                                 continuing_subword_prefix="##", show_progress=False)
        tk.decoder = decoders.BPEDecoder()
    elif kind == "wordpiece":
        tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tr = trainers.WordPieceTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIAL,
                                      show_progress=False)
        tk.decoder = decoders.WordPiece()
    elif kind == "unigram":
        tk = Tokenizer(models.Unigram())
        tr = trainers.UnigramTrainer(vocab_size=vocab_size, special_tokens=SPECIAL, unk_token="[UNK]",
                                    show_progress=False)
        tk.decoder = decoders.Metaspace()
    else:
        raise ValueError(kind)
    tk.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    if kind == "unigram":   # SentencePiece-стиль: пробел — часть токена (▁), текст не режется на слова заранее
        tk.pre_tokenizer = pre_tokenizers.Metaspace()
    else:
        tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(),
                                                    pre_tokenizers.Digits(individual_digits=False)])
    tk.train_from_iterator(texts, trainer=tr)
    if kind == "bpe":       # ## у продолжений слов: декодер склеит их обратно
        tk.decoder = decoders.WordPiece(prefix="##")
    cls, sep = tk.token_to_id("[CLS]"), tk.token_to_id("[SEP]")
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                                      special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    return tk


def to_transformers(tk: Tokenizer, model_max_length: int = 128):
    """Обёртка для transformers: AutoTokenizer.from_pretrained(папка) после save_pretrained."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]", model_max_length=model_max_length)


def fertility(tok, texts: list[str]) -> dict[str, float]:
    """tok — любой токенизатор transformers. Считаем без служебных токенов."""
    n_tok = n_words = n_chars = n_unk = 0
    single = total_w = 0
    unk_id = getattr(tok, "unk_token_id", None)
    lens = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        lens.append(len(ids))
        n_tok += len(ids)
        n_words += len(WORD.findall(t))
        n_chars += len(t)
        n_unk += sum(1 for i in ids if unk_id is not None and i == unk_id)
    words = sorted({w for t in texts for w in WORD.findall(t.lower()) if not w.isdigit()})
    for w in words:   # доля слов, которые токенизатор кодирует ОДНИМ токеном (с пробелом впереди — как в тексте)
        ids = tok(" " + w, add_special_tokens=False)["input_ids"]
        ids = [i for i in ids if tok.convert_ids_to_tokens(i) not in ("▁", "Ġ")]
        single += len(ids) == 1
        total_w += 1
    lens.sort()
    return {"fertility": n_tok / max(n_words, 1), "chars_per_token": n_chars / max(n_tok, 1),
            "unk_rate": n_unk / max(n_tok, 1), "single_token_words": single / max(total_w, 1),
            "p95_len": float(lens[int(0.95 * (len(lens) - 1))]) if lens else 0.0,
            "vocab": len(tok)}
