"""Глубокое обучение на PyTorch для NormaBIM (гл. 18).

    from bimai.dl.data import Vocab, IntentDataset, PadCollator, load_prepared
    from bimai.dl.models import BiGRUClassifier, TransformerClassifier, MLPHead
    from bimai.dl.train import Trainer, TrainConfig

Модули:
    data     — словарь «слово + символьные триграммы», Dataset, collate с динамическим паддингом, сэмплер по эпохам;
    models   — классификаторы намерений с нуля (BiGRU, Transformer-энкодер) и MLP над замороженными e5;
    train    — переиспользуемый Trainer: AMP, накопление, клиппинг, warmup+cosine, checkpoint/resume,
               TensorBoard, ранняя остановка, выбор устройства, DDP/FSDP2-совместимость;
    profile  — torch.profiler и замеры памяти (CUDA / MPS / CPU);
    ddp_train — точка входа для torchrun (DDP и набросок FSDP2).
"""
