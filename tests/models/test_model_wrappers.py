# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import contextlib
import json
from pathlib import Path
from unittest import mock

import pytest
import torch

from unitorch.models.clip import (
    ClipForClassification,
    ClipForImageClassification,
    ClipForPretrain,
    ClipForTextClassification,
)
from unitorch.models.dinov2 import DinoV2ForImageClassification
from unitorch.models.llama import LlamaForClassification, LlamaForGeneration
from unitorch.models.peft import (
    LlamaLoraForClassification,
    LlamaLoraForGeneration,
    QWen3DPOLoraForGeneration,
    QWen3GRPOLoraForGeneration,
    QWen3LoraForGeneration,
)
from unitorch.models.qwen import QWen3ForGeneration
from unitorch.models.roberta import RobertaForClassification, RobertaForMaskLM
from unitorch.models.siglip import (
    SiglipForClassification,
    SiglipForMatching,
    SiglipForPretrain,
)
from unitorch.models.swin import SwinForImageClassification


def _write_json(path: Path, payload: dict) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# NLU: RoBERTa
# ---------------------------------------------------------------------------


def _roberta_cfg(tmp_path: Path) -> str:
    return _write_json(
        tmp_path / "roberta_config.json",
        {
            "model_type": "roberta",
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "max_position_embeddings": 32,
            "type_vocab_size": 2,
            "pad_token_id": 1,
        },
    )


def test_roberta_classification_and_masklm(tmp_path: Path):
    cfg = _roberta_cfg(tmp_path)
    input_ids = torch.randint(2, 60, (2, 8))
    attention_mask = torch.ones_like(input_ids)

    cls_model = RobertaForClassification(config_path=cfg, num_classes=3)
    logits = cls_model(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (2, 3)
    logits.sum().backward()
    assert cls_model.classifier.weight.grad is not None

    mlm_model = RobertaForMaskLM(config_path=cfg)
    mlm_logits = mlm_model(input_ids=input_ids, attention_mask=attention_mask)
    assert mlm_logits.shape == (2, 8, 64)
    mlm_logits.sum().backward()
    assert mlm_model.lm_head.decoder.weight.grad is not None


# ---------------------------------------------------------------------------
# Vision: Swin & DINOv2
# ---------------------------------------------------------------------------


def test_swin_image_classification(tmp_path: Path):
    cfg = _write_json(
        tmp_path / "swin_config.json",
        {
            "model_type": "swin",
            "image_size": 32,
            "patch_size": 4,
            "num_channels": 3,
            "embed_dim": 16,
            "depths": [1, 1],
            "num_heads": [2, 2],
            "window_size": 4,
            "mlp_ratio": 2.0,
        },
    )
    model = SwinForImageClassification(config_path=cfg, num_classes=4)
    pixel_values = torch.randn(2, 3, 32, 32)
    logits = model(pixel_values=pixel_values)
    assert logits.shape == (2, 4)
    logits.sum().backward()
    assert model.classifier.weight.grad is not None


def test_dinov2_image_classification(tmp_path: Path):
    cfg = _write_json(
        tmp_path / "dinov2_config.json",
        {
            "model_type": "dinov2",
            "image_size": 28,
            "patch_size": 14,
            "num_channels": 3,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "mlp_ratio": 2,
        },
    )
    model = DinoV2ForImageClassification(config_path=cfg, num_classes=5)
    pixel_values = torch.randn(2, 3, 28, 28)
    logits = model(pixel_values=pixel_values)
    assert logits.shape == (2, 5)
    logits.sum().backward()
    assert model.classifier.weight.grad is not None


# ---------------------------------------------------------------------------
# Multimodal: CLIP & SigLIP
# ---------------------------------------------------------------------------


def _clip_cfg(tmp_path: Path) -> str:
    return _write_json(
        tmp_path / "clip_config.json",
        {
            "model_type": "clip",
            "projection_dim": 16,
            "logit_scale_init_value": 2.6592,
            "text_config": {
                "model_type": "clip_text_model",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
                "projection_dim": 16,
            },
            "vision_config": {
                "model_type": "clip_vision_model",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "image_size": 16,
                "patch_size": 8,
                "num_channels": 3,
                "projection_dim": 16,
            },
        },
    )


def test_clip_wrappers(tmp_path: Path):
    cfg = _clip_cfg(tmp_path)
    input_ids = torch.randint(0, 60, (2, 8))
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(8).unsqueeze(0).expand(2, -1)
    pixel_values = torch.randn(2, 3, 16, 16)

    pretrain = ClipForPretrain(
        config_path=cfg, projection_dim=16, freeze_base_model=False, use_all_gather=False
    )
    loss = pretrain(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert pretrain.text_projection.weight.grad is not None

    cls_mm = ClipForClassification(
        config_path=cfg, projection_dim=16, num_classes=3, freeze_base_model=True
    )
    out_mm = cls_mm(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    assert out_mm.shape == (2, 3)

    cls_txt = ClipForTextClassification(
        config_path=cfg, projection_dim=16, num_classes=2, freeze_base_model=True
    )
    out_txt = cls_txt(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    assert out_txt.shape == (2, 2)

    cls_img = ClipForImageClassification(
        config_path=cfg, projection_dim=16, num_classes=4, freeze_base_model=True
    )
    out_img = cls_img(pixel_values=pixel_values)
    assert out_img.shape == (2, 4)


def _siglip_cfg(tmp_path: Path) -> str:
    return _write_json(
        tmp_path / "siglip_config.json",
        {
            "model_type": "siglip",
            "logit_scale_init_value": 2.6592,
            "text_config": {
                "model_type": "siglip_text_model",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
            },
            "vision_config": {
                "model_type": "siglip_vision_model",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "image_size": 16,
                "patch_size": 8,
                "num_channels": 3,
                "vision_use_head": True,
            },
        },
    )


def test_siglip_wrappers(tmp_path: Path):
    cfg = _siglip_cfg(tmp_path)
    input_ids = torch.randint(0, 60, (2, 8))
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(8).unsqueeze(0).expand(2, -1)
    pixel_values = torch.randn(2, 3, 16, 16)

    pretrain = SiglipForPretrain(
        config_path=cfg, freeze_base_model=False, use_all_gather=False
    )
    loss = pretrain(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert pretrain.logit_scale.grad is not None

    cls_model = SiglipForClassification(
        config_path=cfg, num_classes=3, freeze_base_model=True
    )
    out_cls = cls_model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    assert out_cls.shape == (2, 3)

    match_model = SiglipForMatching(config_path=cfg, freeze_base_model=True)
    out_match = match_model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    assert out_match.shape == (2, 1)


# ---------------------------------------------------------------------------
# LLMs & PEFT: LLaMA & QWen3 (LoRA, DPO, GRPO)
# ---------------------------------------------------------------------------


def _llama_cfg(tmp_path: Path) -> str:
    return _write_json(
        tmp_path / "llama_config.json",
        {
            "model_type": "llama",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 32,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    )


def _qwen3_cfg(tmp_path: Path) -> str:
    return _write_json(
        tmp_path / "qwen3_config.json",
        {
            "model_type": "qwen3",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 32,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    )


@contextlib.contextmanager
def _peft_compat():
    """Allow PEFT 0.18.1 to exercise transformers' add_adapter in unit tests."""
    with mock.patch(
        "transformers.integrations.peft.check_peft_version", lambda **kwargs: None
    ):
        yield


def test_llama_classification_generation_and_lora(tmp_path: Path):
    cfg = _llama_cfg(tmp_path)
    input_ids = torch.randint(1, 60, (2, 6))
    attention_mask = torch.ones_like(input_ids)

    cls_model = LlamaForClassification(config_path=cfg, num_classes=3)
    out_cls = cls_model(input_ids=input_ids, attention_mask=attention_mask)
    assert out_cls.shape == (2, 3)

    gen_model = LlamaForGeneration(config_path=cfg)
    out_gen = gen_model(input_ids=input_ids, attention_mask=attention_mask)
    assert out_gen.shape == (2, 6, 64)

    with _peft_compat():
        lora_cls = LlamaLoraForClassification(
            config_path=cfg,
            lora_r=4,
            lora_alpha=8,
            fan_in_fan_out=False,
            num_classes=3,
            freeze_classifer=False,
        )
        out_lora_cls = lora_cls(input_ids=input_ids, attention_mask=attention_mask)
        assert out_lora_cls.shape == (2, 3)

        lora_gen = LlamaLoraForGeneration(
            config_path=cfg,
            lora_r=4,
            lora_alpha=8,
            fan_in_fan_out=False,
        )
        # Verify LoRA parameter isolation: base weights frozen, LoRA weights trainable
        trainable_names = [n for n, p in lora_gen.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0
        assert all("lora_" in n for n in trainable_names)

        out_lora_gen = lora_gen(input_ids=input_ids, attention_mask=attention_mask)
        assert out_lora_gen.shape == (2, 6, 64)
        out_lora_gen.sum().backward()
        assert any(p.grad is not None for p in lora_gen.parameters() if p.requires_grad)

        # Checkpoint save/load round-trip
        ckpt_dir = tmp_path / "llama_lora_ckpt"
        ckpt_dir.mkdir()
        lora_gen.save_checkpoint(str(ckpt_dir))
        assert (ckpt_dir / "pytorch_model.bin").is_file()

        lora_gen2 = LlamaLoraForGeneration(
            config_path=cfg,
            lora_r=4,
            lora_alpha=8,
            fan_in_fan_out=False,
        )
        lora_gen2.from_checkpoint(str(ckpt_dir))
        for n, p in lora_gen.named_parameters():
            if "lora_" in n:
                assert torch.allclose(p, dict(lora_gen2.named_parameters())[n])


def test_qwen3_generation_lora_dpo_and_grpo(tmp_path: Path):
    cfg = _qwen3_cfg(tmp_path)
    input_ids = torch.randint(1, 60, (2, 6))
    attention_mask = torch.ones_like(input_ids)

    base = QWen3ForGeneration(config_path=cfg)
    logits = base(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (2, 6, 64)

    with _peft_compat():
        lora = QWen3LoraForGeneration(
            config_path=cfg,
            lora_r=4,
            lora_alpha=8,
            fan_in_fan_out=False,
        )
        trainable_names = [n for n, p in lora.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0
        assert all("lora_" in n for n in trainable_names)
        lora_logits = lora(input_ids=input_ids, attention_mask=attention_mask)
        assert lora_logits.shape == (2, 6, 64)
        lora_logits.sum().backward()

        # DPO LoRA forward + backward
        dpo = QWen3DPOLoraForGeneration(
            config_path=cfg,
            lora_r=4,
            lora_alpha=8,
            fan_in_fan_out=False,
            dpo_beta=0.1,
        )
        win_ids = torch.randint(1, 60, (2, 4))
        lose_ids = torch.randint(1, 60, (2, 4))
        dpo_loss = dpo(
            input_ids=input_ids,
            win_input_ids=win_ids,
            lose_input_ids=lose_ids,
            attention_mask=attention_mask,
            win_attention_mask=torch.ones_like(win_ids),
            lose_attention_mask=torch.ones_like(lose_ids),
        )
        assert dpo_loss.dim() == 0 and torch.isfinite(dpo_loss)
        dpo_loss.backward()

        # GRPO LoRA forward + backward (offline pre-sampled rollouts)
        grpo = QWen3GRPOLoraForGeneration(
            config_path=cfg,
            lora_r=4,
            lora_alpha=8,
            fan_in_fan_out=False,
            use_separate_sampler=False,
        )
        sampled_ids = torch.randint(1, 60, (2, 3, 4))
        sampled_mask = torch.ones_like(sampled_ids)
        sampled_rewards = torch.tensor([[1.0, 0.2, -0.5], [0.5, 0.5, 1.5]])
        grpo_loss = grpo(
            input_ids=input_ids,
            sampled_ids=sampled_ids,
            sampled_rewards=sampled_rewards,
            attention_mask=attention_mask,
            sampled_attention_mask=sampled_mask,
        )
        assert grpo_loss.dim() == 0 and torch.isfinite(grpo_loss)
        grpo_loss.backward()

        # LoRA checkpoint save/load round-trip
        ckpt_dir = tmp_path / "qwen3_lora_ckpt"
        ckpt_dir.mkdir()
        lora.save_checkpoint(str(ckpt_dir))
        lora2 = QWen3LoraForGeneration(
            config_path=cfg,
            lora_r=4,
            lora_alpha=8,
            fan_in_fan_out=False,
        )
        lora2.from_checkpoint(str(ckpt_dir))
        for n, p in lora.named_parameters():
            if "lora_" in n:
                assert torch.allclose(p, dict(lora2.named_parameters())[n])
