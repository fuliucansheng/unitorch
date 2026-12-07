# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from unitorch.cli import (
    Config,
    init_registered_module,
    registered_loss,
    registered_model,
    registered_optim,
    registered_process,
    registered_scheduler,
    registered_score,
)
from unitorch.cli.copilots.pkg_infos import pkg_infos
from unitorch.cli.models import (
    ClassificationOutputs,
    ClassificationTargets,
    GenerationOutputs,
    GenerationTargets,
)
from unitorch.utils import is_diffusers_available


def _empty_config(tmp_path: Path, body: str = "") -> Config:
    ini = tmp_path / "cli.ini"
    ini.write_text(body or "[core/cli]\n", encoding="utf-8")
    return Config(str(ini))


def test_registered_cli_losses(tmp_path: Path):
    cfg = _empty_config(tmp_path)

    ce = init_registered_module("core/loss/ce", cfg, registered_loss)
    bce = init_registered_module("core/loss/bce", cfg, registered_loss)
    mse = init_registered_module("core/loss/mse", cfg, registered_loss)
    lm = init_registered_module("core/loss/lm", cfg, registered_loss)

    cls_out = ClassificationOutputs(outputs=torch.tensor([[2.0, -1.0], [-1.0, 2.0]]))
    cls_tgt = ClassificationTargets(targets=torch.tensor([0, 1]))
    assert ce(cls_out, cls_tgt).item() > 0

    bce_out = ClassificationOutputs(outputs=torch.tensor([[1.5], [-1.5]]))
    bce_tgt = ClassificationTargets(targets=torch.tensor([1.0, 0.0]))
    assert bce(bce_out, bce_tgt).item() > 0
    assert mse(bce_out, bce_tgt).item() > 0

    lm_out = GenerationOutputs(sequences=torch.randn(2, 4, 6))
    lm_tgt = GenerationTargets(
        refs=torch.randint(0, 6, (2, 4)),
        masks=torch.ones(2, 4, dtype=torch.long),
    )
    assert lm(lm_out, lm_tgt).item() > 0

    for rank_name in (
        "core/loss/ranking/listmle",
        "core/loss/ranking/approxndcg",
        "core/loss/ranking/approxmrr",
    ):
        assert init_registered_module(rank_name, cfg, registered_loss) is not None


def test_registered_cli_scores(tmp_path: Path):
    cfg = _empty_config(tmp_path)

    acc = init_registered_module("core/score/acc", cfg, registered_score)
    f1 = init_registered_module("core/score/f1", cfg, registered_score)
    auc_fn = init_registered_module("core/score/auc", cfg, registered_score)
    bleu = init_registered_module("core/score/bleu", cfg, registered_score)
    r1 = init_registered_module("core/score/rouge1", cfg, registered_score)

    cls_out = ClassificationOutputs(outputs=torch.tensor([[0.9], [0.1], [0.8], [0.2]]))
    cls_tgt = ClassificationTargets(targets=torch.tensor([1, 0, 1, 0]))
    assert acc(cls_out, cls_tgt) == pytest.approx(1.0)
    assert f1(cls_out, cls_tgt) == pytest.approx(1.0)
    assert auc_fn(cls_out, cls_tgt) == pytest.approx(1.0)

    gen_out = GenerationOutputs(sequences=torch.tensor([[2, 3, 4, 5, 6]]))
    gen_tgt = GenerationTargets(refs=torch.tensor([[2, 3, 4, 5, 6]]))
    assert bleu(gen_out, gen_tgt) == pytest.approx(1.0)
    assert r1(gen_out, gen_tgt) == pytest.approx(1.0)


def test_registered_cli_optims_and_schedulers(tmp_path: Path):
    cfg = _empty_config(
        tmp_path,
        "[core/optim/adamw]\n"
        "learning_rate = 0.01\n"
        "[core/optim/lion]\n"
        "learning_rate = 0.005\n"
        "[core/scheduler/linear_warmup]\n"
        "num_warmup_steps = 2\n"
        "[core/scheduler/cosine_warmup]\n"
        "num_warmup_steps = 2\n",
    )

    for opt_name in (
        "core/optim/sgd",
        "core/optim/adam",
        "core/optim/adamw",
        "core/optim/adafactor",
        "core/optim/lion",
    ):
        param = nn.Parameter(torch.ones(2))
        opt = init_registered_module(opt_name, cfg, registered_optim, params=[param])
        assert opt is not None

    p = nn.Parameter(torch.ones(2))
    opt = init_registered_module("core/optim/adamw", cfg, registered_optim, params=[p])
    lin = init_registered_module(
        "core/scheduler/linear_warmup",
        cfg,
        registered_scheduler,
        optimizer=opt,
        num_training_steps=10,
    )
    cos = init_registered_module(
        "core/scheduler/cosine_warmup",
        cfg,
        registered_scheduler,
        optimizer=opt,
        num_training_steps=10,
    )
    opt.step()
    lin.step()
    cos.step()
    assert len(lin.get_last_lr()) == 1
    assert len(cos.get_last_lr()) == 1


def test_copilot_pkg_infos_tool():
    all_infos = pkg_infos()
    expected_keys = {
        "process",
        "copilot_tool",
        "model",
        "fastapi",
        "score",
        "dataset",
        "loss",
        "optimizer",
        "scheduler",
        "task",
        "writer",
    }
    assert expected_keys.issubset(all_infos.keys())

    for key in ("model", "task", "process", "loss", "score", "writer"):
        single = pkg_infos(name=key)
        assert list(single.keys()) == [key]
        assert len(single[key]) > 0

    with pytest.raises(KeyError):
        pkg_infos(name="nonexistent_pkg_type")


def test_kept_model_families_registered():
    expected_models = [
        "core/model/classification/roberta",
        "core/model/classification/llama",
        "core/model/generation/llama",
        "core/model/generation/qwen3",
        "core/model/generation/qwen3_vl",
        "core/model/generation/gemma",
        "core/model/generation/gemma_vl",
        "core/model/pretrain/clip",
        "core/model/classification/clip",
        "core/model/pretrain/siglip",
        "core/model/classification/siglip",
        "core/model/matching/siglip",
        "core/model/classification/dinov2",
        "core/model/classification/swin",
        "core/model/detection/grounding_dino",
        "core/model/segmentation/sam",
        "core/model/segmentation/mask2former",
        "core/model/segmentation/bria",
        "core/model/generation/peft/lora/llama",
        "core/model/generation/peft/lora/qwen3",
        "core/model/generation/peft/dpo/lora/qwen3",
        "core/model/generation/peft/grpo/lora/qwen3",
    ]
    for name in expected_models:
        assert name in registered_model, f"Missing model registration: {name}"

    expected_processes = [
        "core/process/roberta/classification",
        "core/process/llama/generation",
        "core/process/qwen/generation",
        "core/process/gemma/generation",
        "core/process/clip/classification",
        "core/process/siglip/classification",
        "core/process/dinov2/image_classification",
        "core/process/swin/image_classification",
        "core/process/grounding_dino/detection",
        "core/process/sam/segmentation/inputs",
        "core/process/mask2former/image_segmentation",
        "core/process/bria/segmentation",
    ]
    for name in expected_processes:
        assert name in registered_process, f"Missing process registration: {name}"

    if is_diffusers_available():
        for name in (
            "core/model/diffusers/text2image/flux2",
            "core/model/diffusers/text2image/qwen_image",
            "core/model/diffusers/text2video/wan",
            "core/model/diffusers/video_editing/lucy",
            "core/model/diffusers/vae",
        ):
            assert name in registered_model, f"Missing diffusers model: {name}"
