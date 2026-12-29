"""Экосистема Hugging Face (гл. 19). Тесты офлайн: модели строятся из конфигов, токенизатор обучается на месте."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")

from bimai.ds.schema import ID2LABEL, INTENTS, LABEL2ID  # noqa: E402
from bimai.hf import CLASSIFIER_DIR  # noqa: E402
from bimai.hf.hub import read_safetensors_header, safetensors_summary  # noqa: E402
from bimai.hf.tok import fertility, to_transformers, train_tokenizer  # noqa: E402

TEXTS = ["Расчётная снеговая нагрузка для Казани 2,0 кПа", "Спроектируй жилой дом 9 этажей 36 на 14 м",
         "Сколько стоит фундамент под дом 10 на 10", "Что входит в раздел АР проектной документации",
         "Проверь ширину подошвы ленточного фундамента", "Какая погода в Казани"] * 20


@pytest.fixture(scope="module")
def wp_tok(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    fast = to_transformers(train_tokenizer("wordpiece", TEXTS, vocab_size=500, min_frequency=1))
    fast.save_pretrained(d)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(d), d


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory, wp_tok):
    """Маленький BERT со случайными весами + наш токенизатор: офлайн-заменитель классификатора."""
    from transformers import BertConfig, BertForSequenceClassification

    tok, _ = wp_tok
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=128, num_labels=len(INTENTS),
                     id2label=ID2LABEL, label2id=LABEL2ID, pad_token_id=tok.pad_token_id)
    d = tmp_path_factory.mktemp("bert")
    BertForSequenceClassification(cfg).eval().save_pretrained(d)
    tok.save_pretrained(d)
    return d


# ---------------------------------------------------------------- safetensors


def test_safetensors_header_without_loading(tmp_path):
    from safetensors.torch import save_file

    p = tmp_path / "w.safetensors"
    save_file({"a": torch.zeros(3, 4), "b": torch.ones(5, dtype=torch.bfloat16)}, str(p), metadata={"format": "pt"})
    h = read_safetensors_header(p)
    assert h["a"]["shape"] == [3, 4] and h["b"]["dtype"] == "BF16" and h["__metadata__"] == {"format": "pt"}
    s = safetensors_summary(p)
    assert s["params"] == 17 and s["dtypes"] == {"F32": 12, "BF16": 5} and s["tensors"] == 2


# ---------------------------------------------------------------- tokenizers


@pytest.mark.parametrize("kind", ["bpe", "wordpiece", "unigram"])
def test_train_tokenizer_roundtrip(kind, tmp_path):
    from transformers import AutoTokenizer

    fast = to_transformers(train_tokenizer(kind, TEXTS, vocab_size=300, min_frequency=1))
    fast.save_pretrained(tmp_path)
    tok = AutoTokenizer.from_pretrained(tmp_path)
    ids = tok("снеговая нагрузка")["input_ids"]
    assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
    assert "снеговая" in tok.decode(ids, skip_special_tokens=True).replace(" ", "")
    f = fertility(tok, TEXTS[:6])
    assert 1.0 <= f["fertility"] < 4 and 0 <= f["unk_rate"] < 0.05 and f["vocab"] == len(tok)


def test_small_corpus_caps_vocab():
    """На маленьком корпусе BPE не набирает запрошенный словарь: пар с частотой >= min_frequency не осталось."""
    tk = train_tokenizer("bpe", TEXTS, vocab_size=50_000, min_frequency=2)
    assert tk.get_vocab_size() < 1000


# ---------------------------------------------------------------- своя модель и Auto


def test_custom_model_auto_roundtrip(tmp_path, wp_tok):
    from transformers import AutoConfig, AutoModelForSequenceClassification

    from bimai.hf.custom import NormaBagConfig, NormaBagForSequenceClassification, register

    tok, _ = wp_tok
    register()
    m = NormaBagForSequenceClassification(NormaBagConfig(vocab_size=len(tok), hidden_size=16, num_labels=6,
                                                         pad_token_id=tok.pad_token_id)).eval()
    m.save_pretrained(tmp_path)
    assert (tmp_path / "model.safetensors").exists() and (tmp_path / "custom.py").exists()
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["model_type"] == "normabag" and "AutoModelForSequenceClassification" in cfg["auto_map"]
    back = AutoModelForSequenceClassification.from_pretrained(tmp_path)
    assert isinstance(back, NormaBagForSequenceClassification)
    assert AutoConfig.from_pretrained(tmp_path).hidden_size == 16
    x = tok(["проверь фундамент", "дом"], padding=True, return_tensors="pt")
    with torch.no_grad():
        assert torch.equal(back(**x).logits, m(**x).logits)
        out = m(**x, labels=torch.tensor([0, 1]))
    assert out.loss is not None and out.logits.shape == (2, 6)


def test_trainer_same_seed_same_weights(tmp_path, wp_tok):
    """set_seed + одинаковые аргументы → побитово одинаковые веса после обучения (CPU)."""
    from datasets import Dataset
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

    from bimai.hf.custom import NormaBagConfig, NormaBagForSequenceClassification

    tok, _ = wp_tok
    ds = Dataset.from_dict({"text": TEXTS, "labels": [i % 6 for i in range(len(TEXTS))]})
    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=32), batched=True, remove_columns=["text"])

    def run():
        set_seed(7)
        m = NormaBagForSequenceClassification(NormaBagConfig(vocab_size=len(tok), hidden_size=16, num_labels=6,
                                                             pad_token_id=tok.pad_token_id))
        args = TrainingArguments(output_dir=str(tmp_path / "o"), max_steps=6, per_device_train_batch_size=8,
                                 learning_rate=1e-2, use_cpu=True, report_to="none", save_strategy="no",
                                 disable_tqdm=True, seed=7, logging_strategy="no")
        Trainer(model=m, args=args, train_dataset=ds, data_collator=DataCollatorWithPadding(tok)).train()
        return m.classifier.weight.detach().clone()

    assert torch.equal(run(), run())


# ---------------------------------------------------------------- datasets


def test_intents_datasetdict_contract(wp_tok):
    from bimai.hf.data import load_intents, tokenize

    dsd = load_intents()
    assert set(dsd) == {"train", "validation", "test"}
    assert dsd["train"].features["label"].names == list(INTENTS)
    assert dsd["test"].num_rows >= 150 and set(dsd["test"]["source"]) <= {"hand", "corpus"}
    tok, _ = wp_tok
    tds = tokenize(dsd, tok, max_length=16)
    assert {"labels", "input_ids", "attention_mask"} <= set(tds["train"].column_names)
    assert "text" not in tds["train"].column_names and max(len(x) for x in tds["train"]["input_ids"]) <= 16
    again = tokenize(dsd, tok, max_length=16)
    assert again["train"]._fingerprint == tds["train"]._fingerprint       # тот же вход и функция → тот же отпечаток


def test_dataset_card(tmp_path):
    from huggingface_hub import DatasetCard

    from bimai.hf.data import dataset_card, load_intents

    p = dataset_card(load_intents(), tmp_path)
    card = DatasetCard.load(p)
    assert card.data.language == "ru" and "text-classification" in card.data.task_categories
    assert "Ограничения" in card.text


# ---------------------------------------------------------------- карточка и публикация


def _fake_classifier(d: Path, tiny_bert: Path) -> Path:
    import shutil

    from bimai.hf.card import write_model_card
    from bimai.hf.train import TrainConfig

    shutil.copytree(tiny_bert, d, dirs_exist_ok=True)
    metrics = {"test_macro_f1": 0.9, "test_accuracy": 0.91, "best_val_macro_f1": 0.99, "test_hand_accuracy": 0.9,
               "test_hand_n": 199}
    write_model_card(d, TrainConfig(), metrics)
    (d / "metrics.json").write_text(json.dumps({"metrics": metrics}))
    return d


def test_model_card_model_index(tmp_path, tiny_bert):
    from huggingface_hub import ModelCard

    d = _fake_classifier(tmp_path / "clf", tiny_bert)
    card = ModelCard.load(d / "README.md")
    vals = {(r.metric_type, r.dataset_split): r.metric_value for r in card.data.eval_results}
    assert vals[("f1", "test")] == 0.9 and vals[("accuracy", "test")] == 0.91 and vals[("f1", "validation")] == 0.99
    assert card.data.base_model == "cointegrated/rubert-tiny2" and card.data.pipeline_tag == "text-classification"
    for section in ("Назначение", "Ограничения", "Как загрузить"):
        assert section in card.text


def test_publish_dry_run_checks(tmp_path, tiny_bert, capsys):
    from bimai.hf.publish import check_folder, main, plan

    d = _fake_classifier(tmp_path / "clf", tiny_bert)
    assert check_folder(d) == []
    p = plan(d, "org/x", "v1.0.0")
    assert p["private"] is True and "*.bin" in p["ignore_patterns"] and "0.9000" in p["commit_message"]
    assert main([str(d), "--repo", "org/x"]) == 0
    assert "сухой прогон" in capsys.readouterr().out
    (d / "pytorch_model.bin").write_bytes(b"x")
    assert any("pickle" in s for s in check_folder(d))
    assert main([str(d), "--repo", "org/x"]) == 1


# ---------------------------------------------------------------- инференс и ONNX


def test_onnx_export_parity(tmp_path, tiny_bert):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from bimai.hf.infer import IntentClassifierHF, IntentClassifierORT, export_onnx

    path = export_onnx(tiny_bert, tmp_path / "onnx")
    texts = ["снеговая нагрузка", "спроектируй жилой дом 9 этажей 36 на 14 м", "погода"]
    a = IntentClassifierHF(tiny_bert).logits(texts)
    b = IntentClassifierORT(path).logits(texts)
    assert a.shape == (3, 6) and np.abs(a - b).max() < 1e-4
    preds = IntentClassifierORT(path).predict(texts)
    assert all(p.intent in INTENTS and 0 < p.confidence <= 1 for p in preds)
    from bimai.hf.infer import IntentRouterHF
    d = IntentRouterHF(IntentClassifierORT(path), threshold=1.01).route("погода")   # порог выше 1 → всегда LLM
    assert d.use_llm_fallback and d.handler == "llm_classify"


def test_trained_classifier_contract():
    """Артефакт лабы 19.4 (если уже обучен): контракт для гл. 20–22 и Capstone."""
    if not (CLASSIFIER_DIR / "model.safetensors").exists():
        pytest.skip("нет runs/ch19/intent-classifier: python ch19/lab19_4_finetune.py")
    for f in ("config.json", "model.safetensors", "tokenizer.json", "label_map.json", "metrics.json", "README.md"):
        assert (CLASSIFIER_DIR / f).exists(), f
    assert not list(CLASSIFIER_DIR.glob("*.bin"))
    cfg = json.loads((CLASSIFIER_DIR / "config.json").read_text())
    assert [cfg["id2label"][str(i)] for i in range(6)] == list(INTENTS)
    m = json.loads((CLASSIFIER_DIR / "metrics.json").read_text())["metrics"]
    assert m["test_macro_f1"] > 0.867                                   # лучше базовой линии гл. 17
