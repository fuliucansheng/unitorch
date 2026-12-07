# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

"""GRPO (Group Relative Policy Optimization) loss and separate-process sampler."""

import importlib
import logging
import multiprocessing
import os
import queue
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F


def compute_grpo_loss(
    logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    sampled_rewards: torch.Tensor,
    labels_mask: torch.Tensor,
    old_logprobs: Optional[torch.Tensor] = None,
    kl_coef: float = 0.02,
    clip_eps: float = 0.2,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute the Group Relative Policy Optimization (GRPO) loss.

    Rewards are normalized per prompt group ``(r - mean) / (std + eps)`` and
    detached. Token-level log-probabilities are reduced to sequence-level means
    using ``labels_mask`` with ``.clamp(min=eps)`` on mask sums to guard against
    empty masks.

    When ``old_logprobs`` is provided, a PPO/GRPO clipped surrogate objective is
    used:

        ratio = exp(logprob_mean - old_logprob_mean.detach())
        policy_loss = -min(ratio * adv, clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)

    When ``old_logprobs`` is ``None``, the function falls back to the
    backwards-compatible offline rollout objective
    ``-adv * (logprob_mean - ref_logprob_mean.detach())``.

    In both cases a quadratic KL penalty ``kl_coef * (logprob_mean - ref_logprob_mean.detach()) ** 2``
    is added.

    Args:
        logprobs: Per-token policy log-probabilities of shape ``(B * G, L)``.
        ref_logprobs: Per-token reference log-probabilities of shape ``(B * G, L)``.
        sampled_rewards: Group rewards of shape ``(B, G)`` or ``(B * G,)``.
        labels_mask: Mask of valid completion tokens of shape ``(B * G, L)``.
        old_logprobs: Optional per-token rollout policy log-probabilities of
            shape ``(B * G, L)`` (or sequence-level ``(B * G,)``).
        kl_coef: Coefficient for the KL divergence penalty.
        clip_eps: Clipping epsilon for the PPO/GRPO importance-sampling ratio.
        eps: Small constant for numerical stability.

    Returns:
        Scalar GRPO loss tensor.
    """
    rewards = sampled_rewards.float()
    if rewards.dim() >= 2:
        mean_rewards = rewards.mean(dim=-1, keepdim=True)
        std_rewards = rewards.std(dim=-1, keepdim=True, unbiased=False)
        adv_rewards = ((rewards - mean_rewards) / (std_rewards + eps)).detach().reshape(-1)
    else:
        mean_rewards = rewards.mean()
        std_rewards = rewards.std(unbiased=False)
        adv_rewards = ((rewards - mean_rewards) / (std_rewards + eps)).detach().reshape(-1)

    mask = labels_mask.float()
    mask_sum = mask.sum(dim=-1).clamp(min=eps)

    logprob_mean = (logprobs.float() * mask).sum(dim=-1) / mask_sum
    ref_logprob_mean = (ref_logprobs.float() * mask).sum(dim=-1) / mask_sum
    log_ref_diff = logprob_mean - ref_logprob_mean.detach()

    if old_logprobs is not None:
        if old_logprobs.dim() == logprobs.dim():
            old_logprob_mean = (old_logprobs.float() * mask).sum(dim=-1) / mask_sum
        else:
            old_logprob_mean = old_logprobs.float().reshape(-1)
        log_ratio = (logprob_mean - old_logprob_mean.detach()).clamp(min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio)
        unclipped = ratio * adv_rewards
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_rewards
        policy_loss = -torch.minimum(unclipped, clipped)
    else:
        policy_loss = -adv_rewards * log_ref_diff

    kl_div = kl_coef * (log_ref_diff ** 2)
    return (policy_loss + kl_div).mean()


def _length_reward_fn(
    input_ids: torch.Tensor,
    sampled_ids: torch.Tensor,
    sampled_attention_mask: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """Default built-in reward proportional to normalized completion length."""
    mask = sampled_attention_mask.float()
    seq_len = max(1, sampled_ids.size(-1))
    return mask.sum(dim=-1) / float(seq_len)


def _exact_match_reward_fn(
    input_ids: torch.Tensor,
    sampled_ids: torch.Tensor,
    sampled_attention_mask: torch.Tensor,
    reference_ids: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    """Built-in reward returning 1.0 for completions matching ``reference_ids``."""
    if reference_ids is None:
        return torch.zeros(
            sampled_ids.shape[:2], dtype=torch.float32, device=sampled_ids.device
        )
    batch_size, num_gens, seq_len = sampled_ids.shape
    ref = reference_ids.to(sampled_ids.device)
    if ref.dim() == 1:
        ref = ref.unsqueeze(0)
    ref_len = min(seq_len, ref.size(-1))
    ref_expanded = ref[:, :ref_len].unsqueeze(1).expand(batch_size, num_gens, ref_len)
    matches = (sampled_ids[:, :, :ref_len] == ref_expanded).all(dim=-1)
    return matches.float()


_BUILTIN_REWARD_FNS: Dict[str, Callable] = {
    "length": _length_reward_fn,
    "exact_match": _exact_match_reward_fn,
}


def resolve_reward_fn(reward_fn: Optional[Union[str, Callable]]) -> Callable:
    """Resolve a reward function from a callable, built-in name, or import spec.

    Supported values:
    - ``None``: returns the built-in ``"length"`` reward function.
    - ``Callable``: returned as-is.
    - ``"length"`` or ``"exact_match"``: returns the corresponding built-in.
    - ``"module.path:func_name"``: imports ``module.path`` and retrieves ``func_name``.

    Raises:
        ValueError: If the specification is invalid or not callable.
    """
    if reward_fn is None:
        return _length_reward_fn
    if callable(reward_fn):
        return reward_fn
    if isinstance(reward_fn, str):
        if reward_fn in _BUILTIN_REWARD_FNS:
            return _BUILTIN_REWARD_FNS[reward_fn]
        if ":" not in reward_fn:
            raise ValueError(
                f"Unknown reward_fn {reward_fn!r}. Expected a built-in name "
                f"{sorted(_BUILTIN_REWARD_FNS)} or 'module.path:func_name'."
            )
        module_name, attr_name = reward_fn.split(":", 1)
        if not module_name or not attr_name:
            raise ValueError(f"Invalid reward_fn import path: {reward_fn!r}")
        module = importlib.import_module(module_name)
        fn = getattr(module, attr_name, None)
        if not callable(fn):
            raise ValueError(f"Resolved reward_fn {reward_fn!r} is not callable.")
        return fn
    raise ValueError(f"Unsupported reward_fn type: {type(reward_fn).__name__}")


def _extract_state_dict(source: Union[Dict[str, Any], str]) -> Dict[str, Any]:
    if isinstance(source, str):
        if source.endswith(".safetensors"):
            import safetensors.torch

            return safetensors.torch.load_file(source, device="cpu")
        return torch.load(source, map_location="cpu", weights_only=False)
    return source


def _default_generate_and_score(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    num_generations: int,
    gen_kwargs: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run generation on the worker model and return ``(sampled_ids, sampled_mask, old_logprobs)``."""
    input_ids_dev = input_ids.to(device)
    attn_mask_dev = attention_mask.to(device) if attention_mask is not None else None
    batch_size, prompt_len = input_ids_dev.shape

    max_new_tokens = int(gen_kwargs.get("max_gen_seq_length", gen_kwargs.get("max_new_tokens", 128)))
    pad_token_id = gen_kwargs.get("decoder_pad_token_id", gen_kwargs.get("pad_token_id", 0))
    eos_token_id = gen_kwargs.get("decoder_end_token_id", gen_kwargs.get("eos_token_id", None))
    do_sample = bool(gen_kwargs.get("do_sample", True))
    temperature = float(gen_kwargs.get("temperature", 1.0))
    top_p = float(gen_kwargs.get("top_p", 1.0))
    top_k = int(gen_kwargs.get("top_k", 50))

    if hasattr(model, "sample_for_grpo") and callable(model.sample_for_grpo):
        result = model.sample_for_grpo(
            input_ids=input_ids_dev,
            attention_mask=attn_mask_dev,
            num_generations=num_generations,
            **gen_kwargs,
        )
        sampled_ids = result["sampled_ids"]
        sampled_mask = result["sampled_attention_mask"]
        old_logprobs = result.get("old_logprobs", None)
        return sampled_ids, sampled_mask, old_logprobs

    generate_kwargs: Dict[str, Any] = {
        "input_ids": input_ids_dev,
        "max_new_tokens": max_new_tokens,
        "num_return_sequences": num_generations,
        "do_sample": do_sample,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "pad_token_id": pad_token_id,
    }
    if attn_mask_dev is not None:
        generate_kwargs["attention_mask"] = attn_mask_dev
    if eos_token_id is not None:
        generate_kwargs["eos_token_id"] = eos_token_id

    with torch.no_grad():
        sequences = model.generate(**generate_kwargs)
        if not isinstance(sequences, torch.Tensor):
            sequences = sequences.sequences

        # Extract completion tokens after the prompt
        if sequences.size(-1) > prompt_len:
            completions = sequences[:, prompt_len:]
        else:
            completions = sequences

        comp_len = completions.size(-1)
        sampled_ids = completions.reshape(batch_size, num_generations, comp_len)

        if pad_token_id is not None:
            sampled_mask = (sampled_ids != pad_token_id).long()
            # Ensure at least the first token is active to avoid empty masks
            empty = sampled_mask.sum(dim=-1) == 0
            if empty.any():
                sampled_mask = sampled_mask.clone()
                sampled_mask[empty, 0] = 1
        else:
            sampled_mask = torch.ones_like(sampled_ids, dtype=torch.long)

        # Compute old_logprobs under the sampler policy if the model supports forward logits
        old_logprobs = None
        if callable(model):
            try:
                repeated_in = input_ids_dev.repeat_interleave(num_generations, dim=0)
                all_ids = torch.cat(
                    [repeated_in, sampled_ids.reshape(-1, comp_len)], dim=1
                )
                if attn_mask_dev is not None:
                    repeated_mask = attn_mask_dev.repeat_interleave(num_generations, dim=0)
                    all_mask = torch.cat(
                        [repeated_mask, sampled_mask.reshape(-1, comp_len)], dim=1
                    )
                else:
                    all_mask = None
                out = model(input_ids=all_ids, attention_mask=all_mask, return_dict=True)
                logits = out.logits if hasattr(out, "logits") else out
                shift_logits = logits[:, prompt_len - 1 : -1, :]
                labels = all_ids[:, prompt_len:]
                nll = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    labels.reshape(-1),
                    reduction="none",
                ).reshape(labels.size(0), -1)
                old_logprobs = (-nll * sampled_mask.reshape(-1, comp_len).float()).reshape(
                    batch_size, num_generations, comp_len
                )
            except Exception:
                old_logprobs = None

    return sampled_ids, sampled_mask, old_logprobs


def _grpo_sampler_worker(
    model_builder: Callable[..., Any],
    builder_kwargs: Dict[str, Any],
    reward_fn_spec: Optional[Union[str, Callable]],
    device_str: Optional[str],
    request_queue: Any,
    response_queue: Any,
) -> None:
    """Dedicated child-process worker loop for separate-process GRPO sampling."""
    try:
        if device_str is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device_str)

        model = model_builder(**builder_kwargs)
        if hasattr(model, "to"):
            model = model.to(device)
        if hasattr(model, "eval"):
            model.eval()

        reward_fn = resolve_reward_fn(reward_fn_spec)
        response_queue.put({"status": "ready", "pid": os.getpid()})
    except Exception:
        response_queue.put(
            {
                "status": "error",
                "error": traceback.format_exc(),
                "pid": os.getpid(),
            }
        )
        return

    while True:
        try:
            msg = request_queue.get()
        except (EOFError, OSError):
            break

        if msg is None or msg.get("cmd") == "stop":
            response_queue.put({"status": "stopped", "pid": os.getpid()})
            break

        cmd = msg.get("cmd")
        try:
            if cmd == "sync_weights":
                state_dict = _extract_state_dict(msg["state_dict"])
                model.load_state_dict(state_dict, strict=False)
                response_queue.put({"status": "synced", "pid": os.getpid()})
            elif cmd == "sample":
                input_ids = msg["input_ids"]
                attention_mask = msg.get("attention_mask")
                num_generations = int(msg.get("num_generations", 4))
                gen_kwargs = msg.get("gen_kwargs") or {}
                reward_kwargs = msg.get("reward_kwargs") or {}

                sampled_ids, sampled_mask, old_logprobs = _default_generate_and_score(
                    model=model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    num_generations=num_generations,
                    gen_kwargs=gen_kwargs,
                    device=device,
                )

                rewards = reward_fn(
                    input_ids=input_ids.to(sampled_ids.device),
                    sampled_ids=sampled_ids,
                    sampled_attention_mask=sampled_mask,
                    **reward_kwargs,
                )
                if not isinstance(rewards, torch.Tensor):
                    rewards = torch.as_tensor(rewards, dtype=torch.float32)
                rewards = rewards.detach().cpu().float()
                if rewards.dim() == 1:
                    rewards = rewards.reshape(input_ids.size(0), num_generations)

                payload = {
                    "sampled_ids": sampled_ids.detach().cpu(),
                    "sampled_attention_mask": sampled_mask.detach().cpu(),
                    "sampled_rewards": rewards,
                    "old_logprobs": (
                        old_logprobs.detach().cpu() if old_logprobs is not None else None
                    ),
                }
                response_queue.put({"status": "ok", "data": payload, "pid": os.getpid()})
            else:
                raise ValueError(f"Unknown sampler worker command: {cmd!r}")
        except Exception:
            response_queue.put(
                {
                    "status": "error",
                    "error": traceback.format_exc(),
                    "pid": os.getpid(),
                }
            )


class SeparateProcessGRPOSampler:
    """Separate-process rollout sampler for GRPO finetuning.

    Uses ``multiprocessing.get_context("spawn")`` so sampling runs in a
    dedicated child process isolated from the trainer process (avoiding CUDA
    context sharing issues and enabling placement on a separate device).

    Args:
        model_builder: Top-level picklable callable that builds and returns the
            sampler model in the child process.
        builder_kwargs: Keyword arguments forwarded to ``model_builder``.
        reward_fn: Optional reward callable, built-in name (``"length"``,
            ``"exact_match"``), or ``"module.path:func_name"`` string.
        device: Target device string for the worker (e.g. ``"cpu"``, ``"cuda:1"``).
        timeout: Maximum seconds to wait for worker responses before raising
            ``RuntimeError``.
    """

    def __init__(
        self,
        model_builder: Callable[..., Any],
        builder_kwargs: Optional[Dict[str, Any]] = None,
        reward_fn: Optional[Union[str, Callable]] = None,
        device: Optional[str] = None,
        timeout: float = 300.0,
    ):
        self.model_builder = model_builder
        self.builder_kwargs = dict(builder_kwargs or {})
        self.reward_fn = reward_fn
        self.device = device
        self.timeout = float(timeout)

        self._ctx = multiprocessing.get_context("spawn")
        self._request_queue: Any = None
        self._response_queue: Any = None
        self._process: Optional[Any] = None
        self._worker_pid: Optional[int] = None

    @property
    def pid(self) -> Optional[int]:
        """PID of the child sampler process, or ``None`` if not running."""
        if self._process is not None and self._process.is_alive():
            return self._process.pid
        return self._worker_pid

    def is_alive(self) -> bool:
        """Return ``True`` if the child sampler process is alive."""
        return self._process is not None and self._process.is_alive()

    def _get_response(self) -> Dict[str, Any]:
        if self._response_queue is None:
            raise RuntimeError("SeparateProcessGRPOSampler has not been started.")
        try:
            resp = self._response_queue.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise RuntimeError(
                f"SeparateProcessGRPOSampler timed out after {self.timeout}s waiting for worker."
            ) from exc
        if resp.get("status") == "error":
            raise RuntimeError(
                f"SeparateProcessGRPOSampler worker error:\n{resp.get('error', '')}"
            )
        return resp

    def start(self) -> "SeparateProcessGRPOSampler":
        """Spawn the child sampler process and wait for the ready handshake."""
        if self.is_alive():
            return self
        self._request_queue = self._ctx.Queue()
        self._response_queue = self._ctx.Queue()
        self._process = self._ctx.Process(
            target=_grpo_sampler_worker,
            args=(
                self.model_builder,
                self.builder_kwargs,
                self.reward_fn,
                self.device,
                self._request_queue,
                self._response_queue,
            ),
            daemon=True,
        )
        self._process.start()
        resp = self._get_response()
        if resp.get("status") != "ready":
            self.close()
            raise RuntimeError(f"Unexpected sampler handshake response: {resp!r}")
        self._worker_pid = resp.get("pid", self._process.pid)
        logging.info(
            "SeparateProcessGRPOSampler started worker pid=%s (trainer pid=%s, device=%s)",
            self._worker_pid,
            os.getpid(),
            self.device,
        )
        return self

    def sync_weights(self, state_dict: Union[Dict[str, Any], str]) -> None:
        """Synchronize policy/LoRA weights to the child sampler process."""
        if not self.is_alive():
            self.start()
        if isinstance(state_dict, dict):
            payload: Union[Dict[str, Any], str] = {
                k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                for k, v in state_dict.items()
            }
        else:
            payload = state_dict
        self._request_queue.put({"cmd": "sync_weights", "state_dict": payload})
        resp = self._get_response()
        if resp.get("status") != "synced":
            raise RuntimeError(f"Unexpected sync_weights response: {resp!r}")

    def sample(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_generations: int = 4,
        reward_kwargs: Optional[Dict[str, Any]] = None,
        **gen_kwargs,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Sample ``num_generations`` completions per prompt in the worker process."""
        if not self.is_alive():
            self.start()
        cpu_reward_kwargs: Dict[str, Any] = {}
        if reward_kwargs:
            for k, v in reward_kwargs.items():
                cpu_reward_kwargs[k] = (
                    v.detach().cpu() if isinstance(v, torch.Tensor) else v
                )
        self._request_queue.put(
            {
                "cmd": "sample",
                "input_ids": input_ids.detach().cpu(),
                "attention_mask": (
                    attention_mask.detach().cpu() if attention_mask is not None else None
                ),
                "num_generations": int(num_generations),
                "reward_kwargs": cpu_reward_kwargs,
                "gen_kwargs": gen_kwargs,
            }
        )
        resp = self._get_response()
        return resp["data"]

    def close(self, timeout: float = 10.0) -> None:
        """Shut down the child sampler process and release IPC queues."""
        if self._process is not None:
            if self._process.is_alive():
                try:
                    if self._request_queue is not None:
                        self._request_queue.put({"cmd": "stop"})
                    self._process.join(timeout=timeout)
                except Exception:
                    pass
                if self._process.is_alive():
                    self._process.terminate()
                    self._process.join(timeout=timeout)
            self._process = None

        for q in (self._request_queue, self._response_queue):
            if q is not None:
                try:
                    q.close()
                    q.join_thread()
                except Exception:
                    pass
        self._request_queue = None
        self._response_queue = None
        self._worker_pid = None

    def __enter__(self) -> "SeparateProcessGRPOSampler":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
