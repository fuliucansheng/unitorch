# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import os
import json
import logging
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from typing import Any, Dict, List, Optional, Union
from torch.utils.data import DataLoader
from megatron.core import mpu, tensor_parallel
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_no_pipelining,
    forward_backward_pipelining_with_interleaving,
    forward_backward_pipelining_without_interleaving,
)
from megatron.core.distributed import (
    DistributedDataParallelConfig,
    DistributedDataParallel,
)
from unitorch import set_seed
from unitorch.utils import get_local_rank
from unitorch.cli import (
    register_task,
    registered_model,
    registered_optim,
    registered_dataset,
    registered_loss,
    registered_score,
    registered_scheduler,
    init_registered_module,
    config_defaults_init,
    config_defaults_method,
)
from unitorch.cli.models import LossOutputs
from unitorch.cli.tasks.supervised import collate_fn
import unitorch.cli.wandb as wandb


def _dist_barrier() -> None:
    """Safely invoke ``torch.distributed.barrier()`` only when distributed is initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _get_batch_on_cp_rank(batch: Dict[str, Any]) -> Dict[str, Any]:
    """Slice *batch* tensors to only the tokens owned by the current context-parallel rank.

    Each sequence is split into ``2 * cp_size`` chunks; the rank takes chunks at positions
    ``[cp_rank, 2*cp_size - cp_rank - 1]`` (ring-attention interleaving).
    """
    cp_size = mpu.get_context_parallel_world_size()
    if cp_size <= 1:
        return batch

    cp_rank = mpu.get_context_parallel_rank()
    for key, val in batch.items():
        if val is None:
            continue
        seq_dim = 1
        val = val.view(
            *val.shape[:seq_dim],
            2 * cp_size,
            val.shape[seq_dim] // (2 * cp_size),
            *val.shape[seq_dim + 1 :],
        )
        index = torch.tensor(
            [cp_rank, 2 * cp_size - cp_rank - 1],
            device="cpu",
            pin_memory=True,
        ).cuda(non_blocking=True)
        val = val.index_select(seq_dim, index)
        batch[key] = val.view(*val.shape[:seq_dim], -1, *val.shape[seq_dim + 2 :])

    return batch


def _prepare_batch(inputs, targets) -> Dict[str, Any]:
    """Broadcast *inputs* and *targets* across the tensor-model-parallel group, move to GPU,
    and apply context-parallel sequence slicing.
    """
    data = [inputs, targets]
    if dist.is_available() and dist.is_initialized() and mpu.get_tensor_model_parallel_world_size() > 1:
        dist.broadcast_object_list(
            data,
            src=mpu.get_tensor_model_parallel_src_rank(),
            group=mpu.get_tensor_model_parallel_group(),
        )
    batch = {**data[0], **data[1]}
    if torch.cuda.is_available():
        batch = {k: v.cuda() if v is not None else v for k, v in batch.items()}
    return _get_batch_on_cp_rank(batch)


@register_task("core/task/megatron/supervised")
class MegatronTask:
    """Supervised learning task backed by Megatron-Core parallelism."""

    def __init__(
        self,
        configure,
        model,
        datasets,
        local_rank: int = -1,  # GPU index for distributed training; -1 for single-GPU
        seed: int = 1123,  # global random seed for reproducibility
    ):
        set_seed(seed)
        if torch.cuda.is_available():
            tensor_parallel.model_parallel_cuda_manual_seed(seed)
        self.config = configure
        self.model = model
        self.datasets = datasets
        self.local_rank = local_rank

        if self.local_rank != -1 and torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)

        if torch.cuda.is_available() and self.model is not None:
            self.model = self.model.cuda()

        self.best_score = -np.inf
        self.dp_rank = mpu.get_data_parallel_rank()
        self.dp_size = mpu.get_data_parallel_world_size()
        self.pp_rank = mpu.get_pipeline_model_parallel_rank()
        self.pp_size = mpu.get_pipeline_model_parallel_world_size()
        self.vp_size = mpu.get_virtual_pipeline_model_parallel_world_size()
        self.cp_rank = mpu.get_context_parallel_rank()
        self.cp_group = mpu.get_context_parallel_group()
        self.cp_size = mpu.get_context_parallel_world_size()
        self.tp_rank = mpu.get_tensor_model_parallel_rank()
        self.is_pp_last_rank = mpu.is_pipeline_last_stage(ignore_virtual=True)

    @property
    def _is_primary_rank(self) -> bool:
        """True only on the single rank responsible for logging and checkpoint writes."""
        return (
            self.dp_rank == 0
            and self.is_pp_last_rank
            and self.cp_rank == 0
            and self.tp_rank == 0
        )

    def _select_pipeline_schedule(self):
        if self.pp_size == 1:
            return forward_backward_no_pipelining
        if self.vp_size is not None and self.vp_size > 1:
            return forward_backward_pipelining_with_interleaving
        return forward_backward_pipelining_without_interleaving

    def _make_pipeline_args(self, model, data_iterator):
        """Wrap model/data_iterator into lists when using interleaved VP schedule."""
        if self.vp_size is not None and self.vp_size > 1:
            if not isinstance(model, list):
                model = [model]
            if not isinstance(data_iterator, list):
                data_iterator = [data_iterator] * len(model)
        return model, data_iterator

    @staticmethod
    def _forward_step(data_iter, model):
        inputs, targets = next(data_iter)
        batch = _prepare_batch(inputs.dict(), targets.dict())
        outputs = model(**batch)
        if not isinstance(outputs, LossOutputs):
            # Non-loss output: return tensor + identity loss_func
            return outputs, lambda x: (x, x.detach())
        loss = outputs.loss
        # CP loss averaging is handled internally by Megatron's forward_step
        # (it multiplies by cp_world_size after dividing by num_microbatches).
        # Do NOT manually all_reduce or scale here to avoid double-scaling.
        return loss.unsqueeze(0), lambda x: (x.squeeze(0), x.detach().squeeze(0))

    @classmethod
    @config_defaults_init("core/task/megatron/supervised")
    def from_config(cls, config, **kwargs):
        try:
            torch.distributed.init_process_group(backend="nccl", init_method="env://")
        except Exception:
            logging.info("PyTorch is not in distributed mode")

        config.set_default_section("core/task/megatron/supervised")

        mp_kwargs: Dict[str, Any] = {
            "tensor_model_parallel_size": config.getoption(
                "tensor_model_parallel_size", 1
            ),
            "pipeline_model_parallel_size": config.getoption(
                "pipeline_model_parallel_size", 1
            ),
            "context_parallel_size": config.getoption("context_parallel_size", 1),
        }
        vp_size = config.getoption("virtual_pipeline_model_parallel_size", None)
        if vp_size is not None and int(vp_size) > 1:
            mp_kwargs["virtual_pipeline_model_parallel_size"] = int(vp_size)

        mpu.initialize_model_parallel(**mp_kwargs)

        model = config.getoption("model", None)
        dataset = config.getoption("dataset", None)

        if model is not None:
            model = init_registered_module(model, config, registered_model)
        if dataset is not None:
            dataset = init_registered_module(dataset, config, registered_dataset)

        return dict(
            configure=config,
            model=model,
            datasets=dataset,
            local_rank=config.getdefault("core/cli", "local_rank", get_local_rank()),
        )

    @config_defaults_method("core/task/megatron/supervised")
    def train(
        self,
        optim: str,  # registered optimizer name
        loss_fn: Optional[str] = None,  # registered loss function name
        score_fn: Optional[str] = None,  # registered scoring function name
        monitor_fns: Optional[
            Union[str, List[str]]
        ] = None,  # extra metrics logged at checkpoints
        scheduler: Optional[str] = None,  # registered LR scheduler name
        from_ckpt_dir: str = "./from_ckpt",  # directory to load pretrained weights from
        to_ckpt_dir: str = "./to_ckpt",  # directory to write checkpoints to
        train_batch_size: int = 128,  # per-DP-rank micro-batch size for training
        dev_batch_size: int = 128,  # per-DP-rank batch size for validation
        pin_memory: bool = True,  # pin DataLoader memory for faster GPU transfer
        num_workers: int = 4,  # DataLoader worker processes
        log_freq: int = 100,  # log training loss every N steps
        ckpt_freq: int = 10000,  # save checkpoint every N steps
        grad_acc_step: int = 1,  # gradient accumulation microbatches
        max_grad_norm: float = 1.0,  # gradient clipping max norm
        num_training_samples: int = 1_000_000_000,  # fallback total samples for iterable datasets
        num_dev_samples: int = 10000,  # number of samples used per validation pass
        seq_length: Optional[
            int
        ] = None,  # sequence length hint passed to pipeline schedules
        epochs: int = 5,  # total training epochs
    ):
        if self.local_rank in [-1, 0]:
            os.makedirs(to_ckpt_dir, exist_ok=True)

        if loss_fn is not None:
            loss_fn = init_registered_module(loss_fn, self.config, registered_loss)
        if score_fn is not None:
            score_fn = init_registered_module(score_fn, self.config, registered_score)
        if monitor_fns is not None:
            if isinstance(monitor_fns, str):
                monitor_fns = [monitor_fns]
            monitor_fns = [
                init_registered_module(fn, self.config, registered_score)
                for fn in monitor_fns
                if fn in registered_score
            ]

        if optim is not None and self.model is not None:
            optim = init_registered_module(
                optim,
                self.config,
                registered_optim,
                params=filter(lambda p: p.requires_grad, self.model.parameters()),
            )

        if os.path.exists(from_ckpt_dir):
            self.model.from_checkpoint(from_ckpt_dir)
        if os.path.exists(os.path.join(to_ckpt_dir, "pytorch_model_latest")):
            self.model.from_checkpoint(
                os.path.join(to_ckpt_dir, "pytorch_model_latest")
            )

        info_path = os.path.join(to_ckpt_dir, "info.json")
        if os.path.exists(info_path):
            with open(info_path) as f:
                info = json.load(f)
        else:
            info = {}

        global_epoch = info.get("global_epoch", 0)
        global_step = info.get("global_step", 0)
        self.best_score = info.get("best_score", self.best_score)
        logging.info("best score so far: %s", self.best_score)

        for name, param in self.model.named_parameters():
            logging.debug(
                "%s: trainable=%s dtype=%s shape=%s device=%s",
                name,
                param.requires_grad,
                param.dtype,
                param.shape,
                param.device,
            )

        _ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
        if self.dp_size > 1:
            if isinstance(self.model, list):
                self.model = [
                    DistributedDataParallel(
                        config=chunk.config,
                        module=chunk,
                        ddp_config=_ddp_config,
                    )
                    for chunk in self.model
                ]
            else:
                self.model = DistributedDataParallel(
                    config=self.model.config,
                    module=self.model,
                    ddp_config=_ddp_config,
                )

        dataset_train = self.datasets.get("train")
        dataset_dev = self.datasets.get("dev")

        iter_train = iter(
            DataLoader(
                dataset_train,
                sampler=None,
                batch_size=train_batch_size,
                shuffle=False,
                pin_memory=pin_memory,
                num_workers=num_workers,
                collate_fn=collate_fn,
            )
        )
        iter_dev = (
            iter(
                DataLoader(
                    dataset_dev,
                    sampler=None,
                    batch_size=dev_batch_size,
                    shuffle=False,
                    pin_memory=pin_memory,
                    num_workers=num_workers,
                    collate_fn=collate_fn,
                )
            )
            if dataset_dev is not None
            else None
        )

        if scheduler is not None:
            num_training_steps = max(
                1,
                int(
                    epochs
                    * num_training_samples
                    // max(1, train_batch_size)
                    // max(1, self.dp_size)
                    // max(1, grad_acc_step)
                ),
            )
            scheduler = init_registered_module(
                scheduler,
                self.config,
                registered_scheduler,
                optimizer=optim,
                num_training_steps=num_training_steps,
            )

        forward_backward_pipeline = self._select_pipeline_schedule()

        num_train_steps = num_training_samples // max(1, train_batch_size) // max(1, self.dp_size)
        num_dev_steps = (
            num_dev_samples // max(1, dev_batch_size) // max(1, self.dp_size)
            if dataset_dev is not None
            else 0
        )

        def _run_eval() -> Optional[float]:
            if iter_dev is None or num_dev_steps <= 0:
                return None
            self.model.eval()
            dev_loss = 0.0
            _model, _iter_dev = self._make_pipeline_args(self.model, iter_dev)
            for _ in range(num_dev_steps):
                loss_list = forward_backward_pipeline(
                    forward_step_func=self._forward_step,
                    data_iterator=_iter_dev,
                    model=_model,
                    num_microbatches=grad_acc_step,
                    seq_length=seq_length,
                    micro_batch_size=dev_batch_size,
                    forward_only=True,
                )
                if self.is_pp_last_rank:
                    dev_loss += loss_list[0].item() / num_dev_steps
            self.model.train()
            if self._is_primary_rank:
                logging.info("val/loss: %.6f", dev_loss)
                if wandb.is_available():
                    wandb.log({"val/loss": dev_loss})
            return dev_loss

        def _save_checkpoint(epoch, step):
            base_model = getattr(self.model, "module", self.model)
            dev_loss = _run_eval()
            if dev_loss is None or -dev_loss > self.best_score:
                base_model.save_checkpoint(
                    ckpt_dir=os.path.join(to_ckpt_dir, "pytorch_model"),
                    weight_name="common.pt",
                )
                if dev_loss is not None:
                    self.best_score = -dev_loss
            base_model.save_checkpoint(
                ckpt_dir=os.path.join(to_ckpt_dir, "pytorch_model_latest"),
                weight_name="common.pt",
            )
            info.update(
                best_score=self.best_score, global_epoch=epoch, global_step=step
            )
            if self._is_primary_rank:
                with open(info_path, "w") as f:
                    json.dump(info, f, indent=4)

        log_loss = 0.0
        dev_epoch = 0

        for e in range(epochs):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if e < global_epoch:
                continue

            if hasattr(dataset_train, "set_epoch"):
                dataset_train.set_epoch(e)
            if hasattr(dataset_train, "set_skip_step"):
                dataset_train.set_skip_step(global_step)

            self.model.train()

            for step in range(num_train_steps):
                step = step + global_step

                _model, _iter_train = self._make_pipeline_args(self.model, iter_train)
                loss_list = forward_backward_pipeline(
                    forward_step_func=self._forward_step,
                    data_iterator=_iter_train,
                    model=_model,
                    num_microbatches=grad_acc_step,
                    seq_length=seq_length,
                    micro_batch_size=train_batch_size,
                )

                # Copy main_grad into .grad so standard optimizers can consume it
                for param in self.model.parameters():
                    if hasattr(param, "main_grad") and param.main_grad is not None:
                        param.grad = param.main_grad

                if self.is_pp_last_rank:
                    log_loss += loss_list[0].item()

                nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=max_grad_norm
                )
                optim.step()
                if scheduler is not None:
                    scheduler.step()
                optim.zero_grad()

                if (step + 1) % log_freq == 0 and self._is_primary_rank:
                    avg_loss = log_loss / log_freq
                    log_payload: Dict[str, Any] = {
                        "epoch": e,
                        "step": step,
                        "train/loss": avg_loss,
                    }
                    if scheduler is not None and hasattr(scheduler, "get_last_lr"):
                        last_lrs = scheduler.get_last_lr()
                        if last_lrs:
                            lr = float(last_lrs[0])
                            log_payload["train/lr"] = lr
                            logging.info(
                                "epoch %d step %d: train/loss=%.6f lr=%.6e",
                                e,
                                step,
                                avg_loss,
                                lr,
                            )
                        else:
                            logging.info(
                                "epoch %d step %d: train/loss=%.6f", e, step, avg_loss
                            )
                    else:
                        logging.info(
                            "epoch %d step %d: train/loss=%.6f", e, step, avg_loss
                        )
                    if wandb.is_available():
                        wandb.log(log_payload)
                    log_loss = 0.0

                if (step + 1) % ckpt_freq == 0:
                    _dist_barrier()
                    if dataset_dev is not None and hasattr(dataset_dev, "set_epoch"):
                        dataset_dev.set_epoch(dev_epoch)
                    dev_epoch += 1
                    _save_checkpoint(e, step + 1)
                    _dist_barrier()

            log_loss = 0.0
            _dist_barrier()

            if dataset_dev is not None and hasattr(dataset_dev, "set_epoch"):
                dataset_dev.set_epoch(dev_epoch)
            dev_epoch += 1
            _save_checkpoint(e + 1, 0)

            _dist_barrier()
            global_step = 0

    @config_defaults_method("core/task/megatron/supervised")
    @torch.no_grad()
    def eval(
        self,
        from_ckpt_dir: str = "./from_ckpt",
        dev_batch_size: int = 128,
        pin_memory: bool = True,
        num_workers: int = 4,
        grad_acc_step: int = 1,
        num_dev_samples: int = 10000,
        seq_length: Optional[int] = None,
    ) -> Optional[float]:
        """Evaluate a Megatron model on the ``dev`` (or ``test``) split."""
        if os.path.exists(from_ckpt_dir):
            self.model.from_checkpoint(from_ckpt_dir)

        dataset_eval = self.datasets.get("dev") or self.datasets.get("test")
        if dataset_eval is None:
            logging.warning("MegatronTask.eval: no 'dev' or 'test' dataset split found.")
            return None

        iter_eval = iter(
            DataLoader(
                dataset_eval,
                sampler=None,
                batch_size=dev_batch_size,
                shuffle=False,
                pin_memory=pin_memory,
                num_workers=num_workers,
                collate_fn=collate_fn,
            )
        )
        forward_backward_pipeline = self._select_pipeline_schedule()
        num_eval_steps = max(
            1, num_dev_samples // max(1, dev_batch_size) // max(1, self.dp_size)
        )

        self.model.eval()
        eval_loss = 0.0
        _model, _iter_eval = self._make_pipeline_args(self.model, iter_eval)
        for _ in range(num_eval_steps):
            loss_list = forward_backward_pipeline(
                forward_step_func=self._forward_step,
                data_iterator=_iter_eval,
                model=_model,
                num_microbatches=grad_acc_step,
                seq_length=seq_length,
                micro_batch_size=dev_batch_size,
                forward_only=True,
            )
            if self.is_pp_last_rank:
                eval_loss += loss_list[0].item() / num_eval_steps

        if self._is_primary_rank:
            logging.info("eval/loss: %.6f", eval_loss)
            if wandb.is_available():
                wandb.log({"eval/loss": eval_loss})

        _dist_barrier()
        return eval_loss
