# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from unitorch.cli import (
    Config,
    register_dataset,
    register_model,
    registered_dataset,
    registered_model,
)
from unitorch.cli.models import (
    ClassificationOutputs,
    ClassificationTargets,
    TensorInputs,
)
from unitorch.cli.tasks.supervised import SupervisedTask
from unitorch.models import GenericModel


class _ToyLinearClassifier(GenericModel):
    def __init__(self, in_dim: int = 4, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Linear(in_dim, num_classes)
        self.init_weights()

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(in_dim=4, num_classes=2)

    def forward(self, features: torch.Tensor) -> ClassificationOutputs:
        return ClassificationOutputs(outputs=self.net(features))


class _ToySplitDataset(Dataset):
    def __init__(self, n: int = 8) -> None:
        torch.manual_seed(0)
        self.x = torch.randn(n, 4)
        self.y = (self.x[:, 0] > 0).long()
        self.dataset = [{"id": i, "text": f"sample_{i}"} for i in range(n)]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            TensorInputs(features=self.x[idx]),
            ClassificationTargets(targets=self.y[idx]),
        )


class _ToyDatasetBundle:
    def __init__(self) -> None:
        self._splits = {
            "train": _ToySplitDataset(8),
            "dev": _ToySplitDataset(6),
            "test": _ToySplitDataset(6),
        }

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls()

    def get(self, split: str = "train"):
        return self._splits[split]


def test_supervised_task_train_eval_and_infer_end_to_end(tmp_path: Path, monkeypatch):
    # Force CPU execution even when running on a multi-GPU machine.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model_key = "core/model/test/toy_supervised_linear"
    dataset_key = "core/dataset/test/toy_supervised_bundle"

    register_model(model_key)(_ToyLinearClassifier)
    register_dataset(dataset_key)(_ToyDatasetBundle)

    ckpt_dir = tmp_path / "ckpt"
    output_jsonl = tmp_path / "preds.jsonl"

    ini = tmp_path / "supervised.ini"
    ini.write_text(
        "[core/cli]\n"
        "task_name = core/task/supervised\n"
        "\n"
        "[core/task/supervised]\n"
        f"model = {model_key}\n"
        f"dataset = {dataset_key}\n"
        "optim = core/optim/adamw\n"
        "loss_fn = core/loss/ce\n"
        "score_fn = core/score/acc\n"
        "monitor_fns = ['core/score/acc']\n"
        "scheduler = core/scheduler/linear_warmup\n"
        f"from_ckpt_dir = {ckpt_dir}\n"
        f"to_ckpt_dir = {ckpt_dir}\n"
        "train_batch_size = 4\n"
        "dev_batch_size = 4\n"
        "test_batch_size = 3\n"
        "num_workers = 0\n"
        "pin_memory = False\n"
        "epochs = 1\n"
        "ckpt_freq = 2\n"
        "log_freq = 1\n"
        "use_amp = False\n"
        "cpu_offload = True\n"
        "postprocess_fn = core/postprocess/classification/score\n"
        "writer = core/writer/jsonl\n"
        f"output_path = {output_jsonl}\n"
        "output_header = ['id', 'text']\n"
        "postprocess_workers = 1\n"
        "\n"
        "[core/optim/adamw]\n"
        "learning_rate = 0.01\n"
        "\n"
        "[core/scheduler/linear_warmup]\n"
        "num_warmup_steps = 1\n",
        encoding="utf-8",
    )

    try:
        cfg = Config(str(ini))
        task = SupervisedTask.from_config(cfg)

        # 1. Train for 1 epoch on CPU
        task.train()
        assert (ckpt_dir / "pytorch_model.bin").is_file()
        assert (ckpt_dir / "info.json").is_file()
        info = json.loads((ckpt_dir / "info.json").read_text(encoding="utf-8"))
        assert "best_score" in info

        # 2. Eval loading the saved checkpoint
        task.eval()

        # 3. Infer with postprocess + JsonlWriter and verify output rows on disk
        task.infer()
        assert output_jsonl.is_file()
        rows = [
            json.loads(line)
            for line in output_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == 6
        assert all("pclass" in row and "pscore" in row for row in rows)
        assert [row["id"] for row in rows] == ["0", "1", "2", "3", "4", "5"]
    finally:
        registered_model.pop(model_key, None)
        registered_dataset.pop(dataset_key, None)
