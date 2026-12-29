"""Классификаторы намерений с нуля (гл. 18).

Все модели принимают батч как именованные аргументы и возвращают логиты [B, C] — так их обучает один Trainer:

    BiGRUClassifier(input_ids, attention_mask)       эмбеддинг → двунаправленный GRU → mean+max пулинг → Linear
    TransformerClassifier(input_ids, attention_mask) эмбеддинг + позиции → N слоёв энкодера (pre-LN) → mean → Linear
    MLPHead(embeddings)                              замороженные векторы e5 (384) → Linear-GELU-Dropout-Linear

Логиты, а не вероятности: CrossEntropyLoss сама делает log_softmax численно устойчиво.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def token_dropout(input_ids: torch.Tensor, attention_mask: torch.Tensor, p: float, unk_id: int = 1) -> torch.Tensor:
    """Регуляризация для текста: при обучении случайные токены заменяются на <unk> с вероятностью p.
    Модель не может опереться на одно «ключевое» слово шаблона и учится на контексте."""
    drop = (torch.rand(input_ids.shape, device=input_ids.device) < p) & attention_mask
    return input_ids.masked_fill(drop, unk_id)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Среднее по времени только по настоящим токенам. x: [B, T, D], mask: [B, T] (True = токен)."""
    m = mask.unsqueeze(-1).to(x.dtype)                      # [B, T, 1] — broadcasting по D
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class BagOfNgramsClassifier(nn.Module):
    """fastText-подобная модель: среднее эмбеддингов слов и триграмм → Linear. Порядок слов не учитывается.
    Самая простая нейросеть для текста и сильная базовая линия: по сути — обучаемый аналог TF-IDF + LogReg."""

    def __init__(self, vocab_size: int, n_classes: int = 6, emb_dim: int = 64, dropout: float = 0.3,
                 pad_id: int = 0, token_dropout: float = 0.0):
        super().__init__()
        self.token_dropout = token_dropout
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(emb_dim, n_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.training and self.token_dropout > 0:
            input_ids = token_dropout(input_ids, attention_mask, self.token_dropout)
        return self.out(self.drop(masked_mean(self.emb(input_ids), attention_mask)))


class BiGRUClassifier(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int = 6, emb_dim: int = 128, hidden: int = 128,
                 dropout: float = 0.3, pad_id: int = 0, token_dropout: float = 0.0):
        super().__init__()
        self.token_dropout = token_dropout
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(4 * hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, n_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.training and self.token_dropout > 0:
            input_ids = token_dropout(input_ids, attention_mask, self.token_dropout)
        x = self.drop(self.emb(input_ids))                                      # [B, T, E]
        lengths = attention_mask.sum(1).clamp(min=1).cpu()                      # pack требует длины на CPU
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=input_ids.size(1))   # [B, T, 2H]
        mask = attention_mask.unsqueeze(-1)
        mean = masked_mean(h, attention_mask)
        mx = h.masked_fill(~mask, torch.finfo(h.dtype).min).amax(1)            # max только по токенам
        return self.out(self.drop(self.norm(torch.cat([mean, mx], -1))))


class TransformerClassifier(nn.Module):
    """Маленький энкодер: 2 слоя, d_model 128, 4 головы. Pre-LN (norm_first) устойчивее учится без долгого warmup."""

    def __init__(self, vocab_size: int, n_classes: int = 6, d_model: int = 128, nhead: int = 4, layers: int = 2,
                 ff: int = 256, dropout: float = 0.1, max_len: int = 128, pad_id: int = 0,
                 token_dropout: float = 0.0):
        super().__init__()
        self.token_dropout = token_dropout
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.training and self.token_dropout > 0:
            input_ids = token_dropout(input_ids, attention_mask, self.token_dropout)
        T = input_ids.size(1)
        pos = torch.arange(T, device=input_ids.device)
        x = self.drop(self.tok(input_ids) + self.pos(pos))                     # [B, T, D] + [T, D] → broadcasting
        x = self.encoder(x, src_key_padding_mask=~attention_mask)              # True в маске = «игнорировать»
        return self.out(self.drop(masked_mean(self.norm(x), attention_mask)))


class MLPHead(nn.Module):
    """Голова над замороженными эмбеддингами (e5-small: 384). Обучается за секунды: энкодер не трогаем."""

    def __init__(self, in_dim: int = 384, n_classes: int = 6, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.net(embeddings)


def build_model(name: str, vocab_size: int, n_classes: int = 6, **kw) -> nn.Module:
    if name == "bag":
        return BagOfNgramsClassifier(vocab_size, n_classes, **kw)
    if name == "bigru":
        return BiGRUClassifier(vocab_size, n_classes, **kw)
    if name == "transformer":
        return TransformerClassifier(vocab_size, n_classes, **kw)
    raise ValueError(f"неизвестная модель {name!r}: bag | bigru | transformer")
