"""Своя модель в экосистеме transformers: PretrainedConfig + PreTrainedModel + регистрация в Auto-классах.

NormaBag — «мешок токенов»: эмбеддинги → среднее по маске → dropout → линейный слой. Это не замена BERT,
а минимальный пример того, как любая своя архитектура получает save_pretrained/from_pretrained, safetensors,
AutoModelForSequenceClassification, Trainer и pipeline() — без единой строки «своей» сериализации.
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import (AutoConfig, AutoModelForSequenceClassification, PretrainedConfig, PreTrainedModel)
from transformers.modeling_outputs import SequenceClassifierOutput


class NormaBagConfig(PretrainedConfig):
    model_type = "normabag"          # ключ в config.json → по нему AutoConfig найдёт класс

    def __init__(self, vocab_size: int = 8000, hidden_size: int = 128, dropout: float = 0.1,
                 pad_token_id: int = 0, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        super().__init__(pad_token_id=pad_token_id, **kwargs)   # num_labels, id2label, label2id — в базовом классе


class NormaBagForSequenceClassification(PreTrainedModel):
    config_class = NormaBagConfig
    base_model_prefix = "normabag"
    main_input_name = "input_ids"

    def __init__(self, config: NormaBagConfig):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.drop = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()                 # инициализация весов (_init_weights) и прочая обвязка HF

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, input_ids=None, attention_mask=None, labels=None, token_type_ids=None, **kwargs):
        h = self.embed(input_ids)
        mask = (attention_mask if attention_mask is not None else (input_ids != self.config.pad_token_id))
        mask = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        logits = self.classifier(self.drop(pooled))
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


def register() -> None:
    """После регистрации AutoConfig/AutoModel* узнают model_type='normabag' в этом процессе.
    register_for_auto_class — чтобы при push_to_hub код модели уехал вместе с весами (trust_remote_code)."""
    try:
        AutoConfig.register("normabag", NormaBagConfig)
        AutoModelForSequenceClassification.register(NormaBagConfig, NormaBagForSequenceClassification)
    except ValueError:      # уже зарегистрировано (повторный импорт в тестах)
        pass
    NormaBagConfig.register_for_auto_class()
    NormaBagForSequenceClassification.register_for_auto_class("AutoModelForSequenceClassification")


@torch.no_grad()
def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
