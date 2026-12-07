# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

"""Unit tests for Megatron GPT finetuning support and MegatronTask using mocked megatron.core."""

import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn


def _build_fake_megatron_modules():
    """Create isolated fake ``megatron.core`` modules so tests run without megatron-core."""
    saved_ckpts = {}
    init_calls = []

    megatron_pkg = types.ModuleType("megatron")
    core_pkg = types.ModuleType("megatron.core")
    mpu_mod = types.ModuleType("megatron.core.mpu")
    dist_ckpt_mod = types.ModuleType("megatron.core.dist_checkpointing")
    tp_mod = types.ModuleType("megatron.core.tensor_parallel")
    transformer_pkg = types.ModuleType("megatron.core.transformer")
    transformer_enums = types.ModuleType("megatron.core.transformer.enums")
    models_pkg = types.ModuleType("megatron.core.models")
    gpt_pkg = types.ModuleType("megatron.core.models.gpt")
    gpt_specs = types.ModuleType("megatron.core.models.gpt.gpt_layer_specs")
    pp_pkg = types.ModuleType("megatron.core.pipeline_parallel")
    pp_sched = types.ModuleType("megatron.core.pipeline_parallel.schedules")
    dist_pkg = types.ModuleType("megatron.core.distributed")

    state = {
        "tp_size": 1,
        "pp_size": 1,
        "vp_size": None,
        "cp_size": 1,
        "dp_size": 1,
        "is_first": True,
        "is_last": True,
    }

    def initialize_model_parallel(**kwargs):
        init_calls.append(kwargs)
        state["tp_size"] = kwargs.get("tensor_model_parallel_size", 1)
        state["pp_size"] = kwargs.get("pipeline_model_parallel_size", 1)
        state["vp_size"] = kwargs.get("virtual_pipeline_model_parallel_size", None)
        state["cp_size"] = kwargs.get("context_parallel_size", 1)

    mpu_mod.initialize_model_parallel = initialize_model_parallel
    mpu_mod.get_tensor_model_parallel_world_size = lambda: state["tp_size"]
    mpu_mod.get_tensor_model_parallel_rank = lambda: 0
    mpu_mod.get_tensor_model_parallel_src_rank = lambda: 0
    mpu_mod.get_tensor_model_parallel_group = lambda: None
    mpu_mod.get_pipeline_model_parallel_world_size = lambda: state["pp_size"]
    mpu_mod.get_pipeline_model_parallel_rank = lambda: 0
    mpu_mod.get_virtual_pipeline_model_parallel_world_size = lambda: state["vp_size"]
    mpu_mod.get_context_parallel_world_size = lambda: state["cp_size"]
    mpu_mod.get_context_parallel_rank = lambda: 0
    mpu_mod.get_context_parallel_group = lambda: None
    mpu_mod.get_data_parallel_world_size = lambda: state["dp_size"]
    mpu_mod.get_data_parallel_rank = lambda: 0
    mpu_mod.is_pipeline_first_stage = lambda ignore_virtual=True: state["is_first"]
    mpu_mod.is_pipeline_last_stage = lambda ignore_virtual=True: state["is_last"]

    def _dist_save(sharded_state_dict, ckpt_dir):
        os.makedirs(ckpt_dir, exist_ok=True)
        marker = os.path.join(ckpt_dir, "common.pt")
        with open(marker, "wb") as f:
            f.write(b"fake")
        saved_ckpts[ckpt_dir] = {k: v.clone() for k, v in sharded_state_dict.items()}

    def _dist_load(sharded_state_dict, checkpoint_dir):
        return saved_ckpts.get(checkpoint_dir, {})

    dist_ckpt_mod.save = _dist_save
    dist_ckpt_mod.load = _dist_load

    tp_mod.model_parallel_cuda_manual_seed = lambda seed: None

    class FakeTransformerConfig:
        def __init__(self, **kwargs):
            self.num_attention_heads = kwargs.get("num_attention_heads", 4)
            for k, v in kwargs.items():
                setattr(self, k, v)

    transformer_pkg.TransformerConfig = FakeTransformerConfig

    class FakeModelType:
        encoder_or_decoder = "encoder_or_decoder"

    transformer_enums.ModelType = FakeModelType

    class FakeGPTModel(nn.Module):
        def __init__(self, config, vocab_size=32, **kwargs):
            super().__init__()
            self.config = config
            self.model_type = "gpt"
            self.embedding = nn.Embedding(vocab_size, 8)
            self.self_attention = nn.Linear(8, 8)
            self.output_layer = nn.Linear(8, vocab_size)
            self.last_attention_mask = None

        def sharded_state_dict(self):
            return {f"model.{k}": v for k, v in self.state_dict().items()}

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            labels=None,
            decoder_input=None,
        ):
            self.last_attention_mask = attention_mask
            x = self.embedding(input_ids)
            h = self.self_attention(x)
            logits = self.output_layer(h)
            # Return per-token positive loss tensor of shape [B, L]
            return (logits.float() ** 2).mean(dim=-1)

    gpt_pkg.GPTModel = FakeGPTModel
    gpt_specs.get_gpt_decoder_block_spec = lambda *a, **kw: "decoder_spec"
    gpt_specs.get_gpt_layer_local_spec = lambda *a, **kw: "local_spec"
    gpt_specs.get_gpt_layer_with_transformer_engine_spec = lambda *a, **kw: "te_spec"
    gpt_specs.get_gpt_mtp_block_spec = lambda *a, **kw: "mtp_spec"

    def _run_schedule(
        forward_step_func,
        data_iterator,
        model,
        num_microbatches=1,
        seq_length=None,
        micro_batch_size=1,
        forward_only=False,
    ):
        m = model[0] if isinstance(model, list) else model
        it = data_iterator[0] if isinstance(data_iterator, list) else data_iterator
        losses = []
        for _ in range(num_microbatches):
            out, loss_fn = forward_step_func(it, m)
            loss, reduced = loss_fn(out)
            if not forward_only and loss.requires_grad:
                loss.backward()
            losses.append(reduced)
        return losses

    pp_sched.forward_backward_no_pipelining = _run_schedule
    pp_sched.forward_backward_pipelining_with_interleaving = _run_schedule
    pp_sched.forward_backward_pipelining_without_interleaving = _run_schedule
    pp_sched.get_forward_backward_func = lambda: _run_schedule

    class FakeDDPConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeDDP(nn.Module):
        def __init__(self, config, module, ddp_config):
            super().__init__()
            self.config = config
            self.module = module
            self.ddp_config = ddp_config

        def forward(self, *args, **kwargs):
            return self.module(*args, **kwargs)

    dist_pkg.DistributedDataParallelConfig = FakeDDPConfig
    dist_pkg.DistributedDataParallel = FakeDDP

    core_pkg.mpu = mpu_mod
    core_pkg.dist_checkpointing = dist_ckpt_mod
    core_pkg.tensor_parallel = tp_mod
    megatron_pkg.core = core_pkg

    modules = {
        "megatron": megatron_pkg,
        "megatron.core": core_pkg,
        "megatron.core.mpu": mpu_mod,
        "megatron.core.dist_checkpointing": dist_ckpt_mod,
        "megatron.core.tensor_parallel": tp_mod,
        "megatron.core.transformer": transformer_pkg,
        "megatron.core.transformer.enums": transformer_enums,
        "megatron.core.models": models_pkg,
        "megatron.core.models.gpt": gpt_pkg,
        "megatron.core.models.gpt.gpt_layer_specs": gpt_specs,
        "megatron.core.pipeline_parallel": pp_pkg,
        "megatron.core.pipeline_parallel.schedules": pp_sched,
        "megatron.core.distributed": dist_pkg,
    }
    return modules, state, init_calls, saved_ckpts


class MegatronSupportTest(unittest.TestCase):
    def setUp(self):
        self._fake_modules, self._mp_state, self._init_calls, self._saved_ckpts = (
            _build_fake_megatron_modules()
        )
        self._modules_patch = mock.patch.dict(sys.modules, self._fake_modules)
        self._modules_patch.start()
        for mod_name in list(sys.modules):
            if mod_name.startswith("unitorch.models.megatron") or mod_name == "unitorch.cli.tasks.megatron":
                sys.modules.pop(mod_name, None)

        self._tmpdir = tempfile.TemporaryDirectory()
        self._cfg_path = Path(self._tmpdir.name) / "gpt_config.json"
        self._cfg_path.write_text(
            json.dumps({"num_layers": 2, "hidden_size": 8, "num_attention_heads": 4}),
            encoding="utf-8",
        )

    def tearDown(self):
        for mod_name in list(sys.modules):
            if mod_name.startswith("unitorch.models.megatron") or mod_name == "unitorch.cli.tasks.megatron":
                sys.modules.pop(mod_name, None)
        self._modules_patch.stop()
        self._tmpdir.cleanup()

    def test_gpt_model_forward_masks_freeze_dtype_and_checkpoints(self):
        megatron_models = importlib.import_module("unitorch.models.megatron")
        MegatronGPTForGeneration = megatron_models.MegatronGPTForGeneration

        model = MegatronGPTForGeneration(
            config_path=str(self._cfg_path),
            vocab_size=32,
            dtype="float32",
            freeze_base_model=True,
            trainable_module_patterns=["output_layer"],
        )
        self.assertEqual(model.dtype, torch.float32)

        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(len(trainable_names) > 0)
        self.assertTrue(all("output_layer" in n for n in trainable_names))
        expected_trainable = sum(
            p.numel() for p in model.model.output_layer.parameters()
        )
        self.assertEqual(model.num_trainable_parameters(), expected_trainable)

        # Forward with attention_mask=None and attention_mask_label=None
        input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        out = model(input_ids=input_ids, input_ids_label=input_ids)
        self.assertTrue(torch.isfinite(out.loss))
        self.assertIsNotNone(model.model.last_attention_mask)

        # Forward with all-zero attention_mask_label must not produce NaN
        zero_mask = torch.zeros_like(input_ids)
        out_zero = model(
            input_ids=input_ids,
            input_ids_label=input_ids,
            attention_mask=torch.ones_like(input_ids),
            attention_mask_label=zero_mask,
        )
        self.assertTrue(torch.isfinite(out_zero.loss))
        self.assertAlmostEqual(out_zero.loss.item(), 0.0, places=6)

        # Checkpoint save and load via MegatronCheckpointMixin
        ckpt_dir = os.path.join(self._tmpdir.name, "ckpt")
        model.save_checkpoint(ckpt_dir)
        self.assertIn(ckpt_dir, self._saved_ckpts)
        model.from_checkpoint(ckpt_dir)

    def test_megatron_task_vp_size_barrier_optional_dev_and_eval(self):
        megatron_task_mod = importlib.import_module("unitorch.cli.tasks.megatron")
        from unitorch.cli.models import LossOutputs, TensorInputs, TensorTargets

        # _dist_barrier should be a safe no-op when distributed is not initialized
        megatron_task_mod._dist_barrier()

        # Verify from_config forwards virtual_pipeline_model_parallel_size when > 1
        class _FakeConfig:
            def set_default_section(self, section):
                self._section = section

            def getoption(self, key, default=None):
                mapping = {
                    "tensor_model_parallel_size": 2,
                    "pipeline_model_parallel_size": 2,
                    "context_parallel_size": 1,
                    "virtual_pipeline_model_parallel_size": 2,
                    "model": None,
                    "dataset": None,
                }
                return mapping.get(key, default)

            def getdefault(self, section, key, default=None):
                return default

        megatron_task_mod.MegatronTask.from_config.__wrapped__(
            megatron_task_mod.MegatronTask, _FakeConfig()
        )
        self.assertEqual(len(self._init_calls), 1)
        self.assertEqual(
            self._init_calls[0].get("virtual_pipeline_model_parallel_size"), 2
        )

        # Reset to pp=1, vp=None for local single-process eval test
        self._mp_state["tp_size"] = 1
        self._mp_state["pp_size"] = 1
        self._mp_state["vp_size"] = None

        class _ToyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(1))
                self.saved = []

            def save_checkpoint(self, ckpt_dir, weight_name=None):
                self.saved.append(ckpt_dir)

            def from_checkpoint(self, ckpt_dir, weight_name=None):
                pass

            def forward(self, input_ids, refs=None, **kwargs):
                return LossOutputs(loss=(self.w * input_ids.float().mean()).sum())

        class _ToyDataset(torch.utils.data.Dataset):
            def __len__(self):
                return 4

            def __getitem__(self, idx):
                return (
                    TensorInputs(input_ids=torch.tensor([1, 2], dtype=torch.long)),
                    TensorTargets(),
                )

        task = megatron_task_mod.MegatronTask(
            configure=_FakeConfig(),
            model=_ToyModel(),
            datasets={"dev": _ToyDataset()},
            local_rank=-1,
        )
        eval_loss = megatron_task_mod.MegatronTask.eval.__wrapped__(
            task,
            from_ckpt_dir=os.path.join(self._tmpdir.name, "nonexistent"),
            dev_batch_size=2,
            pin_memory=False,
            num_workers=0,
            grad_acc_step=1,
            num_dev_samples=4,
        )
        self.assertIsNotNone(eval_loss)
        self.assertAlmostEqual(eval_loss, 1.5, places=5)

        # Optional dev dataset: eval returns None cleanly when no dev/test split exists
        task_no_dev = megatron_task_mod.MegatronTask(
            configure=_FakeConfig(),
            model=_ToyModel(),
            datasets={"train": _ToyDataset()},
            local_rank=-1,
        )
        self.assertIsNone(
            megatron_task_mod.MegatronTask.eval.__wrapped__(
                task_no_dev,
                from_ckpt_dir=os.path.join(self._tmpdir.name, "nonexistent"),
                dev_batch_size=2,
                pin_memory=False,
                num_workers=0,
            )
        )


if __name__ == "__main__":
    unittest.main()
