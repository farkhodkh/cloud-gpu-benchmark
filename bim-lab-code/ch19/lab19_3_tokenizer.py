"""Лаб 19.3. Свой токенизатор на корпусе норм: BPE / WordPiece / Unigram, фертильность на отложенных текстах,
своя модель (PreTrainedModel + регистрация в Auto) и честный ответ «когда свой токенизатор окупается».

    python ch19/lab19_3_tokenizer.py
"""
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.corpus import load_clauses  # noqa: E402
from bimai.hf import BASE_REVISION, RUNS, SEED, quiet  # noqa: E402
from bimai.hf.custom import NormaBagConfig, NormaBagForSequenceClassification, n_params, register  # noqa: E402
from bimai.hf.data import load_intents, tokenize  # noqa: E402
from bimai.hf.hub import fetch  # noqa: E402
from bimai.hf.tok import fertility, to_transformers, train_tokenizer  # noqa: E402

OUT = RUNS / "tokenizers"
HELD_OUT_DOC = "UN-09"            # документ, который токенизатор не видит при обучении


def main() -> None:
    quiet()
    from transformers import AutoTokenizer

    clauses = load_clauses()
    dsd = load_intents()
    train_texts = [c.text for c in clauses if c.doc_id != HELD_OUT_DOC] + list(dsd["train"]["text"])
    held_norms = [c.text for c in clauses if c.doc_id == HELD_OUT_DOC]
    held_req = list(dsd["test"]["text"])
    n_chars = sum(len(t) for t in train_texts)
    print(f"обучающий текст: {len(train_texts)} строк, {n_chars / 1e3:.0f} тыс. символов "
          f"(пункты норм без {HELD_OUT_DOC} + train намерений)")
    print(f"отложено: {len(held_norms)} пунктов {HELD_OUT_DOC} ({clauses[[c.doc_id for c in clauses].index(HELD_OUT_DOC)].doc_title[:40]}…), "
          f"{len(held_req)} запросов test")

    print("\n== 1. Обучаем три алгоритма (словарь 8000) ==")
    shutil.rmtree(OUT, ignore_errors=True)
    ours = {}
    for kind in ("bpe", "wordpiece", "unigram"):
        t0 = time.perf_counter()
        tk = train_tokenizer(kind, train_texts, vocab_size=8000)
        fast = to_transformers(tk)
        fast.save_pretrained(OUT / kind)
        ours[f"свой {kind}"] = AutoTokenizer.from_pretrained(OUT / kind)   # проверяем, что грузится через Auto
        print(f"  {kind:<9} {time.perf_counter() - t0:5.2f} с, словарь {tk.get_vocab_size():>5}, файлы "
              f"{sorted(p.name for p in (OUT / kind).iterdir())}")
    sample = "Расчётная снеговая нагрузка для г. Казань — 2,0 кПа; фундамент ФЛ 12.24"
    for name, t in ours.items():
        print(f"  {name:<14} {t.convert_ids_to_tokens(t(sample)['input_ids'])}")

    print("\n== 2. Фертильность на отложенных текстах ==")
    base = {
        "rubert-tiny2 (WordPiece 84k)": AutoTokenizer.from_pretrained(fetch(), revision=BASE_REVISION),
        "e5-small (Unigram 250k)": AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small"),
        "Qwen3 (byte BPE 151k)": AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"),
    }
    print(f"{'токенизатор':<30}{'словарь':>8} | {'нормы ' + HELD_OUT_DOC:^26} | {'запросы test':^26}")
    print(f"{'':<30}{'':>8} | {'ток/слово':>9}{'1 ток.':>8}{'UNK':>7}  | {'ток/слово':>9}{'1 ток.':>8}{'p95':>6}")
    rows = {}
    for name, t in {**base, **ours}.items():
        a, b = fertility(t, held_norms), fertility(t, held_req)
        rows[name] = (a, b)
        print(f"{name:<30}{a['vocab']:>8} | {a['fertility']:>9.2f}{a['single_token_words']:>8.0%}{a['unk_rate']:>7.1%}  | "
              f"{b['fertility']:>9.2f}{b['single_token_words']:>8.0%}{b['p95_len']:>6.0f}")
    seen = fertility(ours["свой bpe"], train_texts[:300])
    print(f"для сравнения: свой bpe на ОБУЧАЮЩИХ пунктах — {seen['fertility']:.2f} ток/слово "
          f"(на отложенном {HELD_OUT_DOC}: {rows['свой bpe'][0]['fertility']:.2f})")

    print("\n== 3. Размер словаря против фертильности (BPE) ==")
    for vs in (1000, 2000, 4000, 8000, 16000, 32000):
        tk = train_tokenizer("bpe", train_texts, vocab_size=vs)
        f = fertility(to_transformers(tk), held_norms)
        print(f"  vocab_size={vs:>6} → фактически {tk.get_vocab_size():>6}, ток/слово на {HELD_OUT_DOC} {f['fertility']:.2f}")

    print("\n== 4. Своя модель: NormaBag (PreTrainedModel) + регистрация в Auto-классах ==")
    import torch
    from transformers import (AutoConfig, AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer,
                              TrainingArguments, set_seed)

    from bimai.ds.schema import ID2LABEL, LABEL2ID
    from bimai.hf.train import compute_metrics, evaluate_split

    register()
    results = {}
    wp = ours["свой wordpiece"]
    for name, t in ((f"свой wordpiece {len(wp) / 1000:.1f}k", wp), ("rubert-tiny2 84k", base["rubert-tiny2 (WordPiece 84k)"])):
        set_seed(SEED)
        cfg = NormaBagConfig(vocab_size=len(t), hidden_size=128, pad_token_id=t.pad_token_id,
                             num_labels=6, id2label=ID2LABEL, label2id=LABEL2ID)
        model = NormaBagForSequenceClassification(cfg)
        tds = tokenize(dsd, t, max_length=64)
        args = TrainingArguments(output_dir=str(OUT / "bag-checkpoints"), num_train_epochs=30, learning_rate=3e-3,
                                 per_device_train_batch_size=32, eval_strategy="epoch", save_strategy="epoch",
                                 load_best_model_at_end=True, metric_for_best_model="macro_f1", save_total_limit=1,
                                 use_cpu=True, report_to="none", disable_tqdm=True, seed=SEED, logging_strategy="no")
        tr = Trainer(model=model, args=args, train_dataset=tds["train"], eval_dataset=tds["validation"],
                     data_collator=DataCollatorWithPadding(t), compute_metrics=compute_metrics)
        from transformers.trainer_callback import PrinterCallback
        tr.remove_callback(PrinterCallback)
        t0 = time.perf_counter()
        tr.train()
        res = evaluate_split(tr.model, t, dsd["test"])
        results[name] = res
        print(f"  {name:<18} параметров {n_params(model) / 1e6:5.2f} млн, обучение {time.perf_counter() - t0:4.1f} с, "
              f"val {tr.state.best_metric:.3f}, test macro-F1 {res['macro_f1']:.3f}")
        if name.startswith("свой"):
            d = OUT / "normabag"
            tr.model.save_pretrained(d)
            t.save_pretrained(d)
            print(f"  сохранено: {sorted(p.name for p in d.iterdir())}")
            print(f"  config.json → model_type={AutoConfig.from_pretrained(d).model_type!r}, auto_map="
                  f"{AutoConfig.from_pretrained(d).to_dict().get('auto_map')}")
            back = AutoModelForSequenceClassification.from_pretrained(d)
            x = t(["Проверь фундамент 2×2 м, N = 1500 кН"], return_tensors="pt")
            with torch.no_grad():
                same = torch.equal(back(**x).logits, tr.model.eval()(**x).logits)
            print(f"  AutoModelForSequenceClassification → {type(back).__name__}; логиты совпадают: {same}")
    shutil.rmtree(OUT / "bag-checkpoints", ignore_errors=True)


if __name__ == "__main__":
    main()
