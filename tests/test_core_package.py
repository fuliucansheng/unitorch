# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import unitorch
from unitorch.losses import BCELoss, CELoss, LMLoss, MSELoss
from unitorch.models import CheckpointMixin, GenericModel
from unitorch.schedulers import CosineWarmupScheduler, LinearWarmupScheduler
from unitorch.scores import accuracy_score, f1_score, roc_auc_score
from unitorch.utils.cache import is_remote_url, url_to_filename
from unitorch.utils.functional import (
    nested_dict_value,
    pop_value,
    rpartial,
    truncate_sequence_pair,
    update_nested_dict,
)


class _TinyModel(GenericModel):
    def __init__(self, in_dim: int = 4, out_dim: int = 2) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x))


def test_temp_cache_and_seed_helpers():
    assert os.path.isdir(unitorch.get_temp_dir())
    assert os.path.isdir(unitorch.get_dir())
    assert isinstance(unitorch.get_cache_dir(), str)

    tmp_dir = unitorch.mktempdir(prefix="ut_test_")
    assert os.path.isdir(tmp_dir)
    os.rmdir(tmp_dir)

    fd, tmp_file = unitorch.mktempfile(prefix="ut_test_", suffix=".txt")
    os.close(fd)
    assert os.path.isfile(tmp_file)
    os.unlink(tmp_file)

    unitorch.set_seed(1234)
    first = torch.rand(4)
    unitorch.set_seed(1234)
    second = torch.rand(4)
    assert torch.equal(first, second)


def test_generic_model_init_weights_and_properties():
    model = _TinyModel()
    model.init_weights()

    assert model.dtype == torch.float32
    assert model.device.type == "cpu"
    assert torch.allclose(model.proj.bias, torch.zeros_like(model.proj.bias))
    assert torch.allclose(model.norm.weight, torch.ones_like(model.norm.weight))
    assert torch.allclose(model.norm.bias, torch.zeros_like(model.norm.bias))


@pytest.mark.parametrize("weight_name", ["pytorch_model.bin", "model.safetensors"])
def test_checkpoint_mixin_save_and_load_creates_dir(tmp_path: Path, weight_name: str):
    src = _TinyModel()
    with torch.no_grad():
        src.proj.weight.fill_(1.25)
        src.proj.bias.fill_(-0.5)

    nested_dir = tmp_path / "nested" / "ckpt"
    src.save_checkpoint(str(nested_dir), weight_name=weight_name)
    assert (nested_dir / weight_name).is_file()

    dst = _TinyModel()
    dst.from_checkpoint(str(nested_dir), weight_name=weight_name)
    assert torch.allclose(dst.proj.weight, src.proj.weight)
    assert torch.allclose(dst.proj.bias, src.proj.bias)


def test_checkpoint_mixin_from_pretrained_remap_and_shape_skip():
    model = _TinyModel(in_dim=4, out_dim=2)
    with torch.no_grad():
        model.proj.weight.zero_()
        model.proj.bias.zero_()
        model.norm.weight.fill_(3.0)

    sd1 = {
        "old_proj.weight": torch.full((2, 4), 2.5),
        "old_proj.bias": torch.full((2,), 0.75),
        "norm.weight": torch.ones((99,)),  # shape mismatch -> skipped
    }
    sd2 = {
        "bias": torch.full((2,), -0.25),
    }

    model.from_pretrained(
        state_dict=[sd1, sd2],
        replace_keys={r"^old_proj\.": "proj."},
        prefix_keys={"^bias$": "norm."},
    )

    assert torch.allclose(model.proj.weight, torch.full((2, 4), 2.5))
    assert torch.allclose(model.proj.bias, torch.full((2,), 0.75))
    assert torch.allclose(model.norm.weight, torch.full((2,), 3.0))
    assert torch.allclose(model.norm.bias, torch.full((2,), -0.25))


def test_cache_helpers():
    assert is_remote_url("https://huggingface.co/model/config.json") is True
    assert is_remote_url("http://example.com/file.bin") is True
    assert is_remote_url("/tmp/local_file.bin") is False
    assert is_remote_url("relative/path.ini") is False

    name_a = url_to_filename("https://example.com/weights.bin")
    name_b = url_to_filename("https://example.com/weights.bin", etag="v1")
    name_h5 = url_to_filename("https://example.com/weights.h5", etag="v1")
    assert name_a != name_b
    assert name_b.startswith(name_a + ".")
    assert name_h5.endswith(".h5")


def test_functional_helpers():
    assert pop_value(None, None, "hit", "later") == "hit"
    assert pop_value(None, "first", "last", first=False, last=True) == "last"
    assert pop_value(None, None, check_none=False) is None
    with pytest.raises(ValueError):
        pop_value(None, None, msg="missing")

    fn = rpartial(lambda a, b, c=0: (a, b, c), 10, c=30)
    assert fn(20) == (10, 20, 30)
    assert fn(20, c=99) == (10, 20, 99)

    a = [1, 2, 3, 4]
    b = [5, 6, 7]
    truncate_sequence_pair(a, b, max_length=4)
    assert len(a) + len(b) == 4
    assert a == [1, 2]
    assert b == [5, 6]

    nested = {"a": {"b": {"c": 42}}}
    assert nested_dict_value(nested, "a", "b", "c") == 42
    assert nested_dict_value(nested, "a", "missing") is None
    update_nested_dict(nested, "x", "y", 7)
    assert nested["x"]["y"] == 7
    with pytest.raises(ValueError):
        update_nested_dict(nested, "only_key")


def test_losses_scores_and_schedulers():
    logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
    targets = torch.tensor([0, 1])

    assert CELoss()(logits, targets).item() > 0
    assert CELoss(smoothing_alpha=0.1)(logits, targets).item() > 0
    assert BCELoss()(logits[:, :1], targets.float()).item() > 0
    assert MSELoss()(logits, torch.zeros_like(logits)).item() > 0

    lm_logits = torch.randn(2, 4, 5)
    lm_targets = torch.randint(0, 5, (2, 4))
    lm_masks = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    assert LMLoss()(lm_logits, lm_targets, masks=lm_masks).item() > 0

    y_true = [0, 1, 1, 0]
    y_pred_cls = [0, 1, 1, 0]
    y_pred_prob = [0.1, 0.9, 0.8, 0.2]
    assert accuracy_score(y_true, y_pred_cls) == pytest.approx(1.0)
    assert f1_score(y_true, y_pred_cls) == pytest.approx(1.0)
    assert roc_auc_score(y_true, y_pred_prob) == pytest.approx(1.0)

    param = nn.Parameter(torch.ones(2))
    optim = torch.optim.AdamW([param], lr=1e-3)
    lin = LinearWarmupScheduler(optim, num_warmup_steps=2, num_training_steps=10)
    cos = CosineWarmupScheduler(optim, num_warmup_steps=2, num_training_steps=10)
    lin.step()
    cos.step()
    assert len(lin.get_last_lr()) == 1
    assert len(cos.get_last_lr()) == 1
