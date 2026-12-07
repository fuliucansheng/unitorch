# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from unitorch.losses import (
    ApproxMRRLoss,
    ApproxNDCGLoss,
    BCELoss,
    CELoss,
    LMLoss,
    ListMLELoss,
    MSELoss,
)
from unitorch.models.modeling_ema import ExponentialMovingAverage
from unitorch.modules.classifier import MLPLayer, ResLayer
from unitorch.optims.lion import Lion
from unitorch.schedulers import CosineWarmupScheduler, LinearWarmupScheduler
from unitorch.scores import (
    bleu_score,
    convert_tensor_to_strings,
    map50_score,
    map_score,
    pearsonr,
    remove_strings_ignore_tokens,
    rouge1_score,
    rouge2_score,
    rougel_score,
)


# ---------------------------------------------------------------------------
# Losses (forward + backward)
# ---------------------------------------------------------------------------


def test_ce_loss_forward_and_backward():
    logits = torch.randn(4, 5, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3])
    weights = torch.tensor([1.0, 2.0, 0.5, 1.5])

    loss = CELoss()(logits, targets, sample_weight=weights)
    assert loss.dim() == 0 and loss.item() > 0
    loss.backward()
    assert logits.grad is not None and logits.grad.shape == logits.shape

    logits_smooth = torch.randn(4, 5, requires_grad=True)
    loss_smooth = CELoss(smoothing_alpha=0.1, reduction="none")(logits_smooth, targets)
    assert loss_smooth.shape == (4,)
    loss_smooth.mean().backward()
    assert logits_smooth.grad is not None


def test_bce_loss_forward_and_backward():
    logits = torch.randn(4, 1, requires_grad=True)
    targets = torch.tensor([0.0, 1.0, 1.0, 0.0])
    weights = torch.tensor([1.0, 1.0, 2.0, 0.5])

    loss = BCELoss()(logits, targets, sample_weight=weights)
    assert loss.dim() == 0 and loss.item() > 0
    loss.backward()
    assert logits.grad is not None and logits.grad.shape == logits.shape


def test_lm_loss_forward_and_backward():
    logits = torch.randn(2, 5, 11, requires_grad=True)
    targets = torch.randint(0, 11, (2, 5))
    masks = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    weights = torch.tensor([1.0, 2.0])

    loss = LMLoss()(logits, targets, masks=masks, sample_weight=weights)
    assert loss.dim() == 0 and loss.item() > 0
    loss.backward()
    assert logits.grad is not None and logits.grad.shape == logits.shape


def test_mse_loss_forward_and_backward():
    preds = torch.randn(3, 4, requires_grad=True)
    targets = torch.randn(3, 4)
    weights = torch.tensor([0.5, 1.0, 1.5])

    loss = MSELoss()(preds, targets, sample_weight=weights)
    assert loss.dim() == 0 and loss.item() >= 0
    loss.backward()
    assert preds.grad is not None and preds.grad.shape == preds.shape


@pytest.mark.parametrize(
    "loss_cls",
    [ListMLELoss, ApproxNDCGLoss, ApproxMRRLoss],
)
def test_ranking_losses_forward_and_backward(loss_cls):
    scores = torch.randn(2, 4, requires_grad=True)
    targets = torch.tensor([[2.0, 1.0, 0.0, 0.0], [1.0, 0.0, 2.0, 0.0]])
    masks = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    weights = torch.tensor([1.0, 1.5])

    loss = loss_cls()(scores, targets, masks=masks, sample_weight=weights)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert scores.grad is not None and scores.grad.shape == scores.shape


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def test_string_and_tensor_score_helpers():
    assert convert_tensor_to_strings(torch.tensor(7)) == "7"
    assert convert_tensor_to_strings(torch.tensor([1, 2, 3])) == ["1", "2", "3"]
    assert convert_tensor_to_strings(torch.tensor([[1, 2], [3, 4]])) == [
        ["1", "2"],
        ["3", "4"],
    ]

    nested = {"a": ["1", "2"], "b": ("3", "4"), "c": {"5"}}
    assert remove_strings_ignore_tokens(nested, None) == nested
    assert remove_strings_ignore_tokens(nested, {"2"}) == nested


def test_bleu_and_rouge_scores():
    refs_bleu = [[["the", "cat", "sat", "on", "the", "mat"]]]
    hyps_bleu = [["the", "cat", "sat", "on", "the", "mat"]]
    assert bleu_score(refs_bleu, hyps_bleu) == pytest.approx(1.0)

    t_refs = torch.tensor([[1, 2, 3, 4, 5, 0]])
    t_hyps = torch.tensor([[1, 2, 3, 4, 5, 0]])
    assert bleu_score(t_refs, t_hyps, ignore_tokens=[0]) == pytest.approx(1.0)

    r1 = rouge1_score(refs_bleu, hyps_bleu)
    r2 = rouge2_score(refs_bleu, hyps_bleu)
    rl = rougel_score(refs_bleu, hyps_bleu)
    for res in (r1, r2, rl):
        assert set(res.keys()) == {"pre", "rec", "f1"}
        assert res["f1"] == pytest.approx(1.0)


def test_map_and_pearsonr_scores():
    gt_boxes = [np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])]
    gt_classes = [np.array([1, 2])]
    pred_boxes = [np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])]
    pred_scores = [np.array([0.95, 0.90])]
    pred_classes = [np.array([1, 2])]

    assert map50_score(
        pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes
    ) == pytest.approx(1.0)
    assert map_score(
        pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes
    ) == pytest.approx(1.0)

    assert pearsonr([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Optimizer: Lion
# ---------------------------------------------------------------------------


def test_lion_optimizer_updates_and_weight_decay():
    p_active = nn.Parameter(torch.tensor([1.0, -2.0]))
    p_unused = nn.Parameter(torch.tensor([3.0, 4.0]))

    opt = Lion([p_active, p_unused], lr=0.1, betas=(0.9, 0.99), weight_decay=0.01)
    before_active = p_active.detach().clone()
    before_unused = p_unused.detach().clone()

    loss = (p_active**2).sum()
    loss.backward()
    opt.step()

    assert not torch.allclose(p_active.detach(), before_active)
    # Parameter with grad=None must remain untouched
    assert torch.equal(p_unused.detach(), before_unused)

    with pytest.raises(ValueError):
        Lion([p_active], lr=-1e-3)
    with pytest.raises(ValueError):
        Lion([p_active], betas=(1.0, 0.99))


# ---------------------------------------------------------------------------
# Schedulers: LinearWarmupScheduler & CosineWarmupScheduler
# ---------------------------------------------------------------------------


def test_linear_and_cosine_warmup_schedulers():
    base_lr = 1.0
    p1 = nn.Parameter(torch.ones(2))
    opt1 = torch.optim.SGD([p1], lr=base_lr)
    lin = LinearWarmupScheduler(opt1, num_warmup_steps=4, num_training_steps=10)

    lrs_lin = []
    for _ in range(10):
        opt1.step()
        lin.step()
        lrs_lin.append(lin.get_last_lr()[0])

    # Warmup increases to peak at step 4, then linearly decays to 0 at step 10
    assert lrs_lin[0] < lrs_lin[1] < lrs_lin[2] < lrs_lin[3]
    assert lrs_lin[3] == pytest.approx(1.0)
    assert lrs_lin[4] < lrs_lin[3]
    assert lrs_lin[-1] == pytest.approx(0.0)

    p2 = nn.Parameter(torch.ones(2))
    opt2 = torch.optim.SGD([p2], lr=base_lr)
    cos = CosineWarmupScheduler(opt2, num_warmup_steps=4, num_training_steps=10)

    lrs_cos = []
    for _ in range(10):
        opt2.step()
        cos.step()
        lrs_cos.append(cos.get_last_lr()[0])

    assert lrs_cos[0] < lrs_cos[1] < lrs_cos[2] < lrs_cos[3]
    assert lrs_cos[3] == pytest.approx(1.0)
    assert lrs_cos[4] < lrs_cos[3]
    assert lrs_cos[-1] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Modules (ResLayer, MLPLayer) & ExponentialMovingAverage
# ---------------------------------------------------------------------------


def test_classifier_modules_reslayer_and_mlplayer():
    x = torch.randn(4, 8, requires_grad=True)

    res_bn = ResLayer(input_dim=8, hidden_dim=16, output_dim=8, use_bn=True)
    out_bn = res_bn(x)
    assert out_bn.shape == (4, 8)
    out_bn.sum().backward()
    assert x.grad is not None

    res_nobn = ResLayer(input_dim=8, hidden_dim=16, output_dim=8, use_bn=False)
    assert res_nobn(torch.randn(4, 8)).shape == (4, 8)

    mlp = MLPLayer(
        input_dim=8,
        hidden_dim=16,
        output_dim=8,
        add_pre_layer_norm=True,
        add_post_layer_norm=True,
    )
    out_mlp = mlp(torch.randn(4, 8))
    assert out_mlp.shape == (4, 8)


def test_exponential_moving_average_step_and_checkpoint(tmp_path: Path):
    base = nn.Linear(4, 2)
    with torch.no_grad():
        base.weight.fill_(1.0)
        base.bias.zero_()

    ema = ExponentialMovingAverage(base, decay=0.9, tau=10)
    assert all(not p.requires_grad for p in ema.model.parameters())
    assert torch.allclose(ema.model.weight, base.weight)

    with torch.no_grad():
        base.weight.fill_(5.0)
    ema.step(base)
    assert ema.num_steps == 1
    assert ema.model.weight.mean().item() > 1.0
    assert ema.model.weight.mean().item() < 5.0

    # Forward delegates to shadow model
    x = torch.ones(2, 4)
    assert torch.allclose(ema(x), ema.model(x))

    # Checkpoint save & reload round-trip
    ckpt_dir = tmp_path / "ema_ckpt"
    ckpt_dir.mkdir()
    ema.save_checkpoint(str(ckpt_dir))
    assert (ckpt_dir / ExponentialMovingAverage.checkpoint_name).is_file()

    ema2 = ExponentialMovingAverage(nn.Linear(4, 2), decay=0.9, tau=10)
    ema2.from_checkpoint(str(ckpt_dir))
    assert torch.allclose(ema2.model.weight, ema.model.weight)
