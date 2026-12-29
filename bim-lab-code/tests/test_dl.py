"""PyTorch-основы (гл. 18): данные, модели, Trainer, checkpoint, инференс. Всё на CPU, ~15 с."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.dl.data import (EpochShuffleSampler, IntentDataset, PadCollator, Vocab, char_ngrams,  # noqa: E402
                           words)
from bimai.dl.models import (BagOfNgramsClassifier, BiGRUClassifier, MLPHead, TransformerClassifier,  # noqa: E402
                             masked_mean, token_dropout)
from bimai.dl.train import Trainer, TrainConfig, macro_f1, seed_everything, warmup_cosine  # noqa: E402

TEXTS = ["Какая снеговая нагрузка в Казани?", "Спроектируй школу на 600 мест", "Посчитай фундамент под стену 510 мм",
         "Сколько стоит склад 2000 м2?", "Состав раздела АР", "Посоветуй сериал", "Ширина эвакуационного выхода",
         "Жилой дом 9 этажей в Перми", "Нагрузка на сваю 40 тонн", "Смета на кровлю 500 м2", "Что входит в раздел КР",
         "Какая погода завтра"] * 4
LABELS = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5] * 4


@pytest.fixture(scope="module")
def vocab():
    return Vocab.build(TEXTS, min_freq=1)


def loaders(vocab, bs=8, seed=0):
    ds = IntentDataset(TEXTS, LABELS, vocab, 32)
    coll = PadCollator(vocab.pad_id)
    tr = DataLoader(ds, batch_size=bs, sampler=EpochShuffleSampler(len(ds), seed), collate_fn=coll)
    va = DataLoader(ds, batch_size=16, sampler=EpochShuffleSampler(len(ds), seed, shuffle=False), collate_fn=coll)
    return tr, va


# ---------------------------------------------------------------- данные


def test_tokenizer_numbers_and_ngrams():
    # дробь режется на «число . число» — для намерения это неважно, важен факт наличия числа
    assert words("Стена 510 мм, ёмкость 2.5") == ["стена", "<num>", "мм", ",", "емкость", "<num>", ".", "<num>"]
    assert char_ngrams("дом") == ["#<до", "#дом", "#ом>"]


def test_vocab_deterministic_and_typo_robust(vocab):
    v2 = Vocab.build(list(reversed(TEXTS)), min_freq=1)
    assert v2.itos == vocab.itos                         # не зависит от порядка строк
    ids = vocab.encode("фундамнет")                      # опечатка: слова нет, но триграммы есть
    assert vocab.stoi["<unk>"] not in ids and len(ids) > 1
    assert vocab.encode("ъъъъ") == [vocab.stoi["<unk>"]]
    oov = Vocab(vocab.itos, vocab.ngram, mode="oov")
    assert len(oov.encode("фундамент")) == 1 < len(vocab.encode("фундамент"))


def test_vocab_save_load(tmp_path, vocab):
    vocab.save(tmp_path / "v.json")
    v = Vocab.load(tmp_path / "v.json")
    assert v.itos == vocab.itos and v.encode(TEXTS[0]) == vocab.encode(TEXTS[0])


def test_collator_dynamic_and_static_padding(vocab):
    ds = IntentDataset(TEXTS[:3], LABELS[:3], vocab, 32)
    b = PadCollator(0)([ds[i] for i in range(3)])
    lens = [len(ds[i]["input_ids"]) for i in range(3)]
    assert b["input_ids"].shape == (3, max(lens)) and b["attention_mask"].sum(1).tolist() == lens
    assert PadCollator(0, pad_to=40)([ds[0]])["input_ids"].shape == (1, 40)


def test_epoch_sampler_depends_only_on_epoch():
    s = EpochShuffleSampler(20, seed=3)
    s.set_epoch(1)
    a = list(s)
    s.set_epoch(2)
    b = list(s)
    s.set_epoch(1)
    assert list(s) == a != b and sorted(a) == list(range(20))


# ---------------------------------------------------------------- модели


def test_masked_mean_ignores_padding():
    x = torch.tensor([[[1.0], [3.0], [100.0]]])
    assert masked_mean(x, torch.tensor([[True, True, False]])).item() == 2.0


@pytest.mark.parametrize("cls", [BagOfNgramsClassifier, BiGRUClassifier, TransformerClassifier])
def test_models_shapes_and_padding_invariance(cls, vocab):
    torch.manual_seed(0)
    m = cls(len(vocab), 6).eval()
    ids = torch.tensor([vocab.encode(TEXTS[0])])
    mask = torch.ones_like(ids, dtype=torch.bool)
    pad_ids = torch.cat([ids, torch.zeros(1, 5, dtype=torch.long)], 1)
    pad_mask = torch.cat([mask, torch.zeros(1, 5, dtype=torch.bool)], 1)
    a, b = m(ids, mask), m(pad_ids, pad_mask)
    assert a.shape == (1, 6)
    assert torch.allclose(a, b, atol=1e-5)               # паддинг не меняет ответ


def test_token_dropout_only_masks_real_tokens():
    torch.manual_seed(0)
    ids = torch.tensor([[5, 6, 7, 0, 0]])
    mask = ids != 0
    out = token_dropout(ids, mask, p=1.0)
    assert out.tolist() == [[1, 1, 1, 0, 0]]


def test_mlp_head():
    assert MLPHead(384, 6)(torch.randn(4, 384)).shape == (4, 6)


# ---------------------------------------------------------------- Trainer


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 6, 200), rng.integers(0, 6, 200)
    assert macro_f1(y, p, 6) == pytest.approx(f1_score(y, p, average="macro"))


def test_warmup_cosine_shape():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    s = warmup_cosine(opt, 10, 100, 0.1)
    lrs = []
    for _ in range(100):
        lrs.append(s.get_last_lr()[0])
        opt.step()
        s.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(0.1, abs=1e-3) and all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


def test_trainer_learns_tiny_dataset(vocab):
    seed_everything(0)
    tr, va = loaders(vocab)
    t = Trainer(BagOfNgramsClassifier(len(vocab), 6, dropout=0.0), TrainConfig(epochs=15, lr=2e-2, device="cpu",
                                                                              verbose=False), tr, va)
    h = t.fit()
    assert h[-1]["train_loss"] < h[0]["train_loss"] and h[-1]["val_accuracy"] == 1.0


def test_grad_accumulation_equals_big_batch(vocab):
    """batch 16 × accum 1 и batch 4 × accum 4 при SGD и одинаковом порядке дают те же веса."""
    ws = []
    for bs, acc in ((16, 1), (4, 4)):
        seed_everything(0)
        tr, va = loaders(vocab, bs=bs)
        m = BagOfNgramsClassifier(len(vocab), 6, dropout=0.0)
        opt = torch.optim.SGD(m.parameters(), lr=0.5)
        Trainer(m, TrainConfig(epochs=2, grad_accum=acc, clip_norm=None, warmup_ratio=0.0, device="cpu",
                               verbose=False), tr, va, optimizer=opt).fit()
        ws.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
    assert torch.allclose(ws[0], ws[1], atol=1e-6)


def test_checkpoint_resume_is_exact(tmp_path, vocab):
    def make(seed):
        seed_everything(seed)
        tr, va = loaders(vocab)
        m = TransformerClassifier(len(vocab), 6, d_model=32, nhead=2, layers=1, ff=64, token_dropout=0.1)
        return m, tr, va

    cfg = dict(epochs=4, lr=1e-2, device="cpu", verbose=False)
    m, tr, va = make(0)
    a = Trainer(m, TrainConfig(**cfg, ckpt_dir=str(tmp_path / "a")), tr, va)
    ha = a.fit()
    m, tr, va = make(0)
    b = Trainer(m, TrainConfig(**cfg, ckpt_dir=str(tmp_path / "b")), tr, va)
    b.fit(max_epochs=2)
    m, tr, va = make(123)
    b2 = Trainer(m, TrainConfig(**cfg, ckpt_dir=str(tmp_path / "b")), tr, va, resume=tmp_path / "b" / "last.pt")
    assert b2.epoch == 2
    hb = b2.fit()
    assert [r["train_loss"] for r in ha] == [r["train_loss"] for r in hb]
    for p, q in zip(a.raw_model.parameters(), b2.raw_model.parameters()):
        assert torch.equal(p, q)


def test_bf16_autocast_on_cpu(vocab):
    seed_everything(0)
    tr, va = loaders(vocab)
    t = Trainer(BagOfNgramsClassifier(len(vocab), 6), TrainConfig(epochs=1, precision="bf16", device="cpu",
                                                                  verbose=False), tr, va)
    h = t.fit()
    assert np.isfinite(h[0]["train_loss"]) and not t.scaler.is_enabled()


def test_early_stopping_and_tensorboard(tmp_path, vocab):
    seed_everything(0)
    tr, va = loaders(vocab)
    cfg = TrainConfig(epochs=30, lr=0.0, warmup_ratio=0.0, device="cpu", verbose=False, early_stop_patience=2,
                      log_dir=str(tmp_path / "tb"), ckpt_dir=str(tmp_path / "ck"))
    t = Trainer(BagOfNgramsClassifier(len(vocab), 6), cfg, tr, va)
    assert len(t.fit()) == 3                            # lr=0: метрика не растёт → стоп после 1 + 2 эпох
    assert (tmp_path / "ck" / "best.pt").exists() and any((tmp_path / "tb").iterdir())


# ---------------------------------------------------------------- инференс


def test_torch_router_roundtrip(tmp_path, vocab):
    from bimai.dl.infer import TorchIntentRouter, save_model_dir
    from bimai.ds.schema import INTENTS

    torch.manual_seed(0)
    m = TransformerClassifier(len(vocab), 6, d_model=32, nhead=2, layers=1, ff=64)
    save_model_dir(tmp_path / "m", m, vocab, "transformer", dict(d_model=32, nhead=2, layers=1, ff=64),
                   list(INTENTS), 32)
    r = TorchIntentRouter.load(tmp_path / "m", threshold=0.0)
    m.eval()
    ids = torch.tensor([vocab.encode(TEXTS[1], 32)])
    with torch.no_grad():
        ref = m(ids, ids != 0).softmax(-1)[0]
    d = r.route(TEXTS[1])
    assert d.intent == INTENTS[int(ref.argmax())] and d.confidence == pytest.approx(float(ref.max()), abs=1e-4)
    assert len(r.route_many(TEXTS[:5])) == 5
