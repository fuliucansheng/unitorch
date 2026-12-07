# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Callable, Dict, List, Optional, Union
from peft import LoraConfig
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from unitorch.models import GenericModel, GenericOutputs
from unitorch.models.peft import PeftModelForSequenceClassification, GenericPeftModel
from unitorch.models.peft.grpo import (
    SeparateProcessGRPOSampler,
    compute_grpo_loss,
)


class QWen3LoraForGeneration(GenericPeftModel):
    prefix_keys_in_state_dict = {"^(?!model\.model\.).*": "model."}
    replace_keys_in_state_dict = {
        "q_proj.weight": "q_proj.base_layer.weight",
        "q_proj.bias": "q_proj.base_layer.bias",
        "v_proj.weight": "v_proj.base_layer.weight",
        "v_proj.bias": "v_proj.base_layer.bias",
    }

    def __init__(
        self,
        config_path: str,
        lora_r: Optional[int] = 16,
        lora_alpha: Optional[int] = 32,
        lora_dropout: Optional[float] = 0.05,
        fan_in_fan_out: Optional[bool] = True,
        target_modules: Optional[Union[List[str], str]] = ["q_proj", "v_proj"],
        gradient_checkpointing: Optional[bool] = False,
    ):
        """
        QWen3 LoRA model for text generation.

        Args:
            config_path (str): Path to the model configuration file.
            gradient_checkpointing (bool, optional): Whether to use gradient checkpointing. Defaults to False.
        """
        super().__init__()
        self.config = Qwen3Config.from_json_file(config_path)
        self.config.gradient_checkpointing = gradient_checkpointing
        self.peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            fan_in_fan_out=fan_in_fan_out,
            target_modules=target_modules,
        )
        self.model = Qwen3ForCausalLM(self.config)
        self.model.add_adapter(self.peft_config)
        self.init_weights()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass of the generation model.

        Args:
            input_ids (torch.Tensor): Input tensor of shape (batch_size, sequence_length).
            attention_mask (torch.Tensor, optional): Attention mask tensor. Defaults to None.

        Returns:
            torch.Tensor: Output logits of shape (batch_size, sequence_length, vocab_size).
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        logits = outputs.logits
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        num_beams: Optional[int] = 5,
        decoder_start_token_id: Optional[int] = 151643,
        decoder_end_token_id: Optional[Union[int, List[int]]] = 151645,
        decoder_pad_token_id: Optional[int] = 151643,
        num_return_sequences: Optional[int] = 1,
        min_gen_seq_length: Optional[int] = 0,
        max_gen_seq_length: Optional[int] = 512,
        repetition_penalty: Optional[float] = 1.0,
        no_repeat_ngram_size: Optional[int] = 0,
        early_stopping: Optional[bool] = True,
        length_penalty: Optional[float] = 1.0,
        num_beam_groups: Optional[int] = 1,
        diversity_penalty: Optional[float] = 0.0,
        do_sample: Optional[bool] = False,
        temperature: Optional[float] = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 1.0,
    ):
        """
        Generate text using the generation model.

        Args:
            input_ids: Input tensor of shape (batch_size, sequence_length).
            num_beams (int, optional): Number of beams for beam search. Defaults to 5.
            decoder_start_token_id (int, optional): The ID of the decoder start token. Defaults to 2.
            decoder_end_token_id (int or List[int], optional): The ID(s) of the decoder end token(s). Defaults to 2.
            num_return_sequences (int, optional): Number of generated sequences to return. Defaults to 1.
            min_gen_seq_length (int, optional): Minimum length of generated sequences. Defaults to 0.
            max_gen_seq_length (int, optional): Maximum length of generated sequences. Defaults to 48.
            repetition_penalty (float, optional): Penalty for repeated tokens. Defaults to 1.0.
            no_repeat_ngram_size (int, optional): Size of n-grams to avoid repeating. Defaults to 0.
            early_stopping (bool, optional): Whether to stop generation early. Defaults to True.
            length_penalty (float, optional): Penalty for longer sequences. Defaults to 1.0.
            num_beam_groups (int, optional): Number of beam groups for diverse beam search. Defaults to 1.
            diversity_penalty (float, optional): Penalty for diverse sequences in diverse beam search. Defaults to 0.0.
            do_sample (bool, optional): Whether to use sampling for generation. Defaults to False.
            temperature (float, optional): Sampling temperature. Defaults to 1.0.
            top_k (int, optional): Top-k value for sampling. Defaults to 50.
            top_p (float, optional): Top-p value for sampling. Defaults to 1.0.

        Returns:
            GenericOutputs: Generated sequences and their scores.
        """
        input_seq_length = input_ids.size(1)
        outputs = self.model.generate(
            input_ids=input_ids,
            max_length=max_gen_seq_length + input_seq_length,
            min_length=min_gen_seq_length + input_seq_length,
            num_beams=num_beams,
            do_sample=do_sample,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=early_stopping,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            num_return_sequences=num_return_sequences,
            bos_token_id=decoder_start_token_id,
            eos_token_id=decoder_end_token_id,
            pad_token_id=decoder_pad_token_id,
            num_beam_groups=num_beam_groups,
            diversity_penalty=diversity_penalty,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            return_dict_in_generate=True,
            output_scores=True,
        )

        sequences = outputs.sequences.reshape(
            -1, num_return_sequences, outputs.sequences.size(-1)
        )
        outputs.sequences = (
            torch.zeros(sequences.size(0), num_return_sequences, max_gen_seq_length).to(
                device=sequences.device
            )
            + decoder_start_token_id
        )
        outputs.sequences[:, :, : sequences.size(-1) - input_seq_length].copy_(
            sequences[:, :, input_seq_length : sequences.size(-1)]
        )

        if num_return_sequences == 1:
            outputs.sequences = outputs.sequences.reshape(-1, max_gen_seq_length)

        return GenericOutputs(
            sequences=outputs.sequences.long(),
            sequences_scores=outputs.sequences_scores,
        )


class QWen3DPOLoraForGeneration(GenericPeftModel):
    prefix_keys_in_state_dict = {"^(?!model\.model\.).*": "model."}
    replace_keys_in_state_dict = {
        "q_proj.weight": "q_proj.base_layer.weight",
        "q_proj.bias": "q_proj.base_layer.bias",
        "v_proj.weight": "v_proj.base_layer.weight",
        "v_proj.bias": "v_proj.base_layer.bias",
    }

    def __init__(
        self,
        config_path: str,
        lora_r: Optional[int] = 16,
        lora_alpha: Optional[int] = 32,
        lora_dropout: Optional[float] = 0.05,
        fan_in_fan_out: Optional[bool] = True,
        target_modules: Optional[Union[List[str], str]] = ["q_proj", "v_proj"],
        gradient_checkpointing: Optional[bool] = False,
        dpo_beta: Optional[float] = 0.1,
    ):
        """
        QWen3 DPO LoRA model for preference optimization.

        Args:
            config_path (str): Path to the model configuration file.
            gradient_checkpointing (bool, optional): Whether to use gradient checkpointing. Defaults to False.
            dpo_beta (float, optional): DPO beta coefficient. Defaults to 0.1.
        """
        super().__init__()
        self.config = Qwen3Config.from_json_file(config_path)
        self.config.gradient_checkpointing = gradient_checkpointing
        self.peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            fan_in_fan_out=fan_in_fan_out,
            target_modules=target_modules,
        )
        self.model = Qwen3ForCausalLM(self.config)
        self.model.add_adapter(self.peft_config)
        self.init_weights()
        self.dpo_beta = dpo_beta

    def forward(
        self,
        input_ids: torch.Tensor,
        win_input_ids: torch.Tensor,
        lose_input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        win_attention_mask: Optional[torch.Tensor] = None,
        lose_attention_mask: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass computing DPO loss.

        Args:
            input_ids (torch.Tensor): Prompt input IDs.
            win_input_ids (torch.Tensor): Winning response IDs.
            lose_input_ids (torch.Tensor): Losing response IDs.
            attention_mask (torch.Tensor, optional): Prompt attention mask. Defaults to None.
            win_attention_mask (torch.Tensor, optional): Win response attention mask. Defaults to None.
            lose_attention_mask (torch.Tensor, optional): Lose response attention mask. Defaults to None.

        Returns:
            torch.Tensor: DPO loss scalar.
        """
        win_input_ids = torch.cat([input_ids, win_input_ids], dim=1)
        lose_input_ids = torch.cat([input_ids, lose_input_ids], dim=1)
        if attention_mask is not None and win_attention_mask is not None:
            win_attention_mask = torch.cat([attention_mask, win_attention_mask], dim=1)
        if attention_mask is not None and lose_attention_mask is not None:
            lose_attention_mask = torch.cat(
                [attention_mask, lose_attention_mask], dim=1
            )
        win_outputs = self.model(
            input_ids=win_input_ids,
            attention_mask=win_attention_mask,
            return_dict=True,
        )
        lose_outputs = self.model(
            input_ids=lose_input_ids,
            attention_mask=lose_attention_mask,
            return_dict=True,
        )
        input_seq_length = input_ids.size(1)
        win_logits = win_outputs.logits[:, input_seq_length - 1 : -1, :]
        lose_logits = lose_outputs.logits[:, input_seq_length - 1 : -1, :]
        win_labels = win_input_ids[:, input_seq_length:]
        lose_labels = lose_input_ids[:, input_seq_length:]
        win_labels_mask = win_attention_mask[:, input_seq_length:]
        lose_labels_mask = lose_attention_mask[:, input_seq_length:]
        win_nll_loss = F.cross_entropy(
            win_logits.reshape(-1, win_logits.size(-1)),
            win_labels.reshape(-1),
            reduction="none",
        ).reshape(win_labels.size(0), -1)
        win_logprobs = -win_nll_loss * win_labels_mask
        lose_nll_loss = F.cross_entropy(
            lose_logits.reshape(-1, lose_logits.size(-1)),
            lose_labels.reshape(-1),
            reduction="none",
        ).reshape(lose_labels.size(0), -1)
        lose_logprobs = -lose_nll_loss * lose_labels_mask

        with torch.no_grad():
            self.model.disable_adapters()
            ref_win_outputs = self.model(
                input_ids=win_input_ids,
                attention_mask=win_attention_mask,
                return_dict=True,
            )
            ref_lose_outputs = self.model(
                input_ids=lose_input_ids,
                attention_mask=lose_attention_mask,
                return_dict=True,
            )
            ref_win_logits = ref_win_outputs.logits[:, input_seq_length - 1 : -1, :]
            ref_lose_logits = ref_lose_outputs.logits[:, input_seq_length - 1 : -1, :]
            ref_win_nll_loss = F.cross_entropy(
                ref_win_logits.reshape(-1, ref_win_logits.size(-1)),
                win_labels.reshape(-1),
                reduction="none",
            ).reshape(win_labels.size(0), -1)
            ref_win_logprobs = -ref_win_nll_loss * win_labels_mask
            ref_lose_nll_loss = F.cross_entropy(
                ref_lose_logits.reshape(-1, ref_lose_logits.size(-1)),
                lose_labels.reshape(-1),
                reduction="none",
            ).reshape(lose_labels.size(0), -1)
            ref_lose_logprobs = -ref_lose_nll_loss * lose_labels_mask
            self.model.enable_adapters()

        logratios = win_logprobs - lose_logprobs
        ref_logratios = ref_win_logprobs - ref_lose_logprobs
        logits = logratios - ref_logratios
        loss = -F.logsigmoid(self.dpo_beta * logits).mean()
        return loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        num_beams: Optional[int] = 5,
        decoder_start_token_id: Optional[int] = 151643,
        decoder_end_token_id: Optional[Union[int, List[int]]] = 151645,
        decoder_pad_token_id: Optional[int] = 151643,
        num_return_sequences: Optional[int] = 1,
        min_gen_seq_length: Optional[int] = 0,
        max_gen_seq_length: Optional[int] = 512,
        repetition_penalty: Optional[float] = 1.0,
        no_repeat_ngram_size: Optional[int] = 0,
        early_stopping: Optional[bool] = True,
        length_penalty: Optional[float] = 1.0,
        num_beam_groups: Optional[int] = 1,
        diversity_penalty: Optional[float] = 0.0,
        do_sample: Optional[bool] = False,
        temperature: Optional[float] = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 1.0,
    ):
        """
        Generate text using the generation model.

        Args:
            input_ids: Input tensor of shape (batch_size, sequence_length).
            num_beams (int, optional): Number of beams for beam search. Defaults to 5.
            decoder_start_token_id (int, optional): The ID of the decoder start token. Defaults to 2.
            decoder_end_token_id (int or List[int], optional): The ID(s) of the decoder end token(s). Defaults to 2.
            num_return_sequences (int, optional): Number of generated sequences to return. Defaults to 1.
            min_gen_seq_length (int, optional): Minimum length of generated sequences. Defaults to 0.
            max_gen_seq_length (int, optional): Maximum length of generated sequences. Defaults to 48.
            repetition_penalty (float, optional): Penalty for repeated tokens. Defaults to 1.0.
            no_repeat_ngram_size (int, optional): Size of n-grams to avoid repeating. Defaults to 0.
            early_stopping (bool, optional): Whether to stop generation early. Defaults to True.
            length_penalty (float, optional): Penalty for longer sequences. Defaults to 1.0.
            num_beam_groups (int, optional): Number of beam groups for diverse beam search. Defaults to 1.
            diversity_penalty (float, optional): Penalty for diverse sequences in diverse beam search. Defaults to 0.0.
            do_sample (bool, optional): Whether to use sampling for generation. Defaults to False.
            temperature (float, optional): Sampling temperature. Defaults to 1.0.
            top_k (int, optional): Top-k value for sampling. Defaults to 50.
            top_p (float, optional): Top-p value for sampling. Defaults to 1.0.

        Returns:
            GenericOutputs: Generated sequences and their scores.
        """
        input_seq_length = input_ids.size(1)
        outputs = self.model.generate(
            input_ids=input_ids,
            max_length=max_gen_seq_length + input_seq_length,
            min_length=min_gen_seq_length + input_seq_length,
            num_beams=num_beams,
            do_sample=do_sample,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=early_stopping,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            num_return_sequences=num_return_sequences,
            bos_token_id=decoder_start_token_id,
            eos_token_id=decoder_end_token_id,
            pad_token_id=decoder_pad_token_id,
            num_beam_groups=num_beam_groups,
            diversity_penalty=diversity_penalty,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            return_dict_in_generate=True,
            output_scores=True,
        )

        sequences = outputs.sequences.reshape(
            -1, num_return_sequences, outputs.sequences.size(-1)
        )
        outputs.sequences = (
            torch.zeros(sequences.size(0), num_return_sequences, max_gen_seq_length).to(
                device=sequences.device
            )
            + decoder_start_token_id
        )
        outputs.sequences[:, :, : sequences.size(-1) - input_seq_length].copy_(
            sequences[:, :, input_seq_length : sequences.size(-1)]
        )

        if num_return_sequences == 1:
            outputs.sequences = outputs.sequences.reshape(-1, max_gen_seq_length)

        return GenericOutputs(
            sequences=outputs.sequences.long(),
            sequences_scores=outputs.sequences_scores,
        )


def _build_qwen3_grpo_sampler_model(
    config_path: str,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    fan_in_fan_out: bool = True,
    target_modules: Optional[Union[List[str], str]] = None,
):
    """Top-level picklable builder for the separate-process QWen3 GRPO sampler."""
    config = Qwen3Config.from_json_file(config_path)
    config.gradient_checkpointing = False
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        fan_in_fan_out=fan_in_fan_out,
        target_modules=target_modules or ["q_proj", "v_proj"],
    )
    model = Qwen3ForCausalLM(config)
    model.add_adapter(peft_config)
    return model


class QWen3GRPOLoraForGeneration(GenericPeftModel):
    prefix_keys_in_state_dict = {"^(?!model\.model\.).*": "model."}
    replace_keys_in_state_dict = {
        "q_proj.weight": "q_proj.base_layer.weight",
        "q_proj.bias": "q_proj.base_layer.bias",
        "v_proj.weight": "v_proj.base_layer.weight",
        "v_proj.bias": "v_proj.base_layer.bias",
    }

    def __init__(
        self,
        config_path: str,
        lora_r: Optional[int] = 16,
        lora_alpha: Optional[int] = 32,
        lora_dropout: Optional[float] = 0.05,
        fan_in_fan_out: Optional[bool] = True,
        target_modules: Optional[Union[List[str], str]] = ["q_proj", "v_proj"],
        gradient_checkpointing: Optional[bool] = False,
        kl_coef: float = 0.02,
        clip_eps: float = 0.2,
        use_separate_sampler: bool = False,
        num_generations: int = 4,
        sampler_device: Optional[str] = None,
        sampler_sync_steps: int = 1,
        sampler_timeout: float = 300.0,
        reward_fn: Optional[Union[str, Callable]] = None,
        max_gen_seq_length: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 50,
        do_sample: bool = True,
    ):
        """
        QWen3 GRPO LoRA model for group relative policy optimization.

        Supports both offline pre-sampled rollouts (passing ``sampled_ids`` and
        ``sampled_rewards`` directly to ``forward``) and online separate-process
        rollout sampling via :class:`SeparateProcessGRPOSampler` when
        ``use_separate_sampler=True``.

        Args:
            config_path (str): Path to the model configuration file.
            lora_r (int, optional): LoRA rank. Defaults to 16.
            lora_alpha (int, optional): LoRA alpha scaling factor. Defaults to 32.
            lora_dropout (float, optional): LoRA dropout rate. Defaults to 0.05.
            fan_in_fan_out (bool, optional): Set True for Conv1D-style layers. Defaults to True.
            target_modules (List[str] or str, optional): Modules to inject LoRA into.
            gradient_checkpointing (bool, optional): Whether to use gradient checkpointing. Defaults to False.
            kl_coef (float, optional): KL divergence penalty coefficient. Defaults to 0.02.
            clip_eps (float, optional): PPO/GRPO ratio clipping epsilon. Defaults to 0.2.
            use_separate_sampler (bool, optional): Enable separate-process online sampling. Defaults to False.
            num_generations (int, optional): Completions sampled per prompt when using online sampler. Defaults to 4.
            sampler_device (str, optional): Target device for the sampler worker process (e.g. ``"cuda:1"`` or ``"cpu"``).
            sampler_sync_steps (int, optional): Sync policy weights to the sampler every N forward steps. Defaults to 1.
            sampler_timeout (float, optional): Worker IPC timeout in seconds. Defaults to 300.0.
            reward_fn (str or Callable, optional): Reward callable, built-in name, or ``"module:func"`` spec.
            max_gen_seq_length (int, optional): Max completion tokens for online sampling. Defaults to 128.
            temperature (float, optional): Sampling temperature. Defaults to 1.0.
            top_p (float, optional): Nucleus sampling probability. Defaults to 1.0.
            top_k (int, optional): Top-k sampling cutoff. Defaults to 50.
            do_sample (bool, optional): Whether to sample stochastically. Defaults to True.
        """
        super().__init__()
        self._config_path = config_path
        self._lora_kwargs: Dict[str, Any] = {
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "fan_in_fan_out": fan_in_fan_out,
            "target_modules": target_modules,
        }
        self.config = Qwen3Config.from_json_file(config_path)
        self.config.gradient_checkpointing = gradient_checkpointing
        self.peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            fan_in_fan_out=fan_in_fan_out,
            target_modules=target_modules,
        )
        self.model = Qwen3ForCausalLM(self.config)
        self.model.add_adapter(self.peft_config)
        self.init_weights()

        self.kl_coef = float(kl_coef)
        self.clip_eps = float(clip_eps)
        self.use_separate_sampler = bool(use_separate_sampler)
        self.num_generations = int(num_generations)
        self.sampler_device = sampler_device
        self.sampler_sync_steps = max(1, int(sampler_sync_steps))
        self.sampler_timeout = float(sampler_timeout)
        self.reward_fn = reward_fn
        self.max_gen_seq_length = int(max_gen_seq_length)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.do_sample = bool(do_sample)

        self._sampler: Optional[SeparateProcessGRPOSampler] = None
        self._sampler_step: int = 0
        self._sampler_initialized_base: bool = False

    def _ensure_sampler(self) -> SeparateProcessGRPOSampler:
        if self._sampler is None:
            self._sampler = SeparateProcessGRPOSampler(
                model_builder=_build_qwen3_grpo_sampler_model,
                builder_kwargs={
                    "config_path": self._config_path,
                    **self._lora_kwargs,
                },
                reward_fn=self.reward_fn,
                device=self.sampler_device,
                timeout=self.sampler_timeout,
            )
            self._sampler.start()
            self._sampler_initialized_base = False
        return self._sampler

    def _sync_sampler_weights(self) -> None:
        sampler = self._ensure_sampler()
        if not self._sampler_initialized_base:
            # First sync transfers full model weights so base + LoRA match trainer.
            sampler.sync_weights(self.model.state_dict())
            self._sampler_initialized_base = True
        elif self._sampler_step % self.sampler_sync_steps == 0:
            # Subsequent syncs only transfer trainable LoRA adapter tensors.
            lora_state = {
                k: v
                for k, v in self.model.state_dict().items()
                if "lora_" in k
            }
            if lora_state:
                sampler.sync_weights(lora_state)

    def close_sampler(self) -> None:
        """Close the background GRPO sampler process if running."""
        if self._sampler is not None:
            self._sampler.close()
            self._sampler = None
            self._sampler_initialized_base = False

    def __del__(self):
        try:
            self.close_sampler()
        except Exception:
            pass

    def forward(
        self,
        input_ids: torch.Tensor,
        sampled_ids: Optional[torch.Tensor] = None,
        sampled_rewards: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        sampled_attention_mask: Optional[torch.Tensor] = None,
        old_logprobs: Optional[torch.Tensor] = None,
        reference_ids: Optional[torch.Tensor] = None,
        **reward_kwargs,
    ):
        """
        Forward pass of the QWen3 GRPO LoRA model.

        Args:
            input_ids (torch.Tensor): Prompt token IDs of shape ``(B, L_in)``.
            sampled_ids (torch.Tensor, optional): Pre-sampled completion token IDs of shape ``(B, G, L_out)``.
                If ``None`` and ``use_separate_sampler=True``, completions are sampled online in the
                separate sampler worker process.
            sampled_rewards (torch.Tensor, optional): Group rewards of shape ``(B, G)``.
            attention_mask (torch.Tensor, optional): Prompt attention mask of shape ``(B, L_in)``.
            sampled_attention_mask (torch.Tensor, optional): Completion attention mask of shape ``(B, G, L_out)``.
            old_logprobs (torch.Tensor, optional): Rollout policy log-probabilities for PPO clipping.
            reference_ids (torch.Tensor, optional): Optional reference token IDs forwarded to ``reward_fn``.
            **reward_kwargs: Additional keyword arguments forwarded to ``reward_fn``.

        Returns:
            torch.Tensor: Scalar GRPO loss tensor.
        """
        if sampled_ids is None:
            if not self.use_separate_sampler:
                raise ValueError(
                    "sampled_ids is None while use_separate_sampler=False. "
                    "Either provide pre-sampled rollouts (sampled_ids, sampled_rewards) "
                    "or set use_separate_sampler=True for online separate-process sampling."
                )
            sampler = self._ensure_sampler()
            self._sync_sampler_weights()
            self._sampler_step += 1

            extra_reward_kwargs = dict(reward_kwargs)
            if reference_ids is not None:
                extra_reward_kwargs["reference_ids"] = reference_ids

            rollout = sampler.sample(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_generations=self.num_generations,
                reward_kwargs=extra_reward_kwargs,
                max_gen_seq_length=self.max_gen_seq_length,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                do_sample=self.do_sample,
            )
            device = input_ids.device
            sampled_ids = rollout["sampled_ids"].to(device)
            sampled_attention_mask = rollout["sampled_attention_mask"].to(device)
            sampled_rewards = rollout["sampled_rewards"].to(device)
            if rollout.get("old_logprobs") is not None:
                old_logprobs = rollout["old_logprobs"].to(device)

        if sampled_rewards is None:
            raise ValueError("sampled_rewards must be provided when sampled_ids is supplied.")

        G = sampled_ids.size(1)
        repeated_input_ids = input_ids.repeat_interleave(G, dim=0)  # [B*G, L_in]
        repeated_attention = (
            attention_mask.repeat_interleave(G, dim=0)
            if attention_mask is not None
            else None
        )
        sampled_seq_length = sampled_ids.size(-1)
        flat_sampled_ids = sampled_ids.reshape(-1, sampled_seq_length)
        all_input_ids = torch.cat([repeated_input_ids, flat_sampled_ids], dim=1)  # [B*G, L_in + L_out]

        if sampled_attention_mask is not None:
            flat_sampled_mask = sampled_attention_mask.reshape(-1, sampled_seq_length)
        else:
            flat_sampled_mask = torch.ones_like(flat_sampled_ids, dtype=torch.long)

        if repeated_attention is not None:
            all_attention_mask = torch.cat([repeated_attention, flat_sampled_mask], dim=1)
        else:
            all_attention_mask = None

        all_outputs = self.model(
            input_ids=all_input_ids,
            attention_mask=all_attention_mask,
            return_dict=True,
        )

        input_seq_length = input_ids.size(1)
        logits = all_outputs.logits[:, input_seq_length - 1 : -1, :]

        labels = all_input_ids[:, input_seq_length:]
        labels_mask = flat_sampled_mask
        nll_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            reduction="none",
        ).reshape(labels.size(0), -1)
        logprobs = -nll_loss * labels_mask

        with torch.no_grad():
            self.model.disable_adapters()
            try:
                ref_outputs = self.model(
                    input_ids=all_input_ids,
                    attention_mask=all_attention_mask,
                    return_dict=True,
                )
                ref_logits = ref_outputs.logits[:, input_seq_length - 1 : -1, :]
                ref_nll_loss = F.cross_entropy(
                    ref_logits.reshape(-1, ref_logits.size(-1)),
                    labels.reshape(-1),
                    reduction="none",
                ).reshape(labels.size(0), -1)
                ref_logprobs = -ref_nll_loss * labels_mask
            finally:
                self.model.enable_adapters()

        flat_old_logprobs = (
            old_logprobs.reshape(-1, sampled_seq_length)
            if old_logprobs is not None and old_logprobs.dim() == 3
            else old_logprobs
        )

        return compute_grpo_loss(
            logprobs=logprobs,
            ref_logprobs=ref_logprobs,
            sampled_rewards=sampled_rewards,
            labels_mask=labels_mask,
            old_logprobs=flat_old_logprobs,
            kl_coef=self.kl_coef,
            clip_eps=self.clip_eps,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        num_beams: Optional[int] = 5,
        decoder_start_token_id: Optional[int] = 151643,
        decoder_end_token_id: Optional[Union[int, List[int]]] = 151645,
        decoder_pad_token_id: Optional[int] = 151643,
        num_return_sequences: Optional[int] = 1,
        min_gen_seq_length: Optional[int] = 0,
        max_gen_seq_length: Optional[int] = 512,
        repetition_penalty: Optional[float] = 1.0,
        no_repeat_ngram_size: Optional[int] = 0,
        early_stopping: Optional[bool] = True,
        length_penalty: Optional[float] = 1.0,
        num_beam_groups: Optional[int] = 1,
        diversity_penalty: Optional[float] = 0.0,
        do_sample: Optional[bool] = False,
        temperature: Optional[float] = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 1.0,
    ):
        """
        Generate text using the generation model.

        Args:
            input_ids: Input tensor of shape (batch_size, sequence_length).
            num_beams (int, optional): Number of beams for beam search. Defaults to 5.
            decoder_start_token_id (int, optional): The ID of the decoder start token. Defaults to 151643.
            decoder_end_token_id (int or List[int], optional): The ID(s) of the decoder end token(s). Defaults to 151645.
            num_return_sequences (int, optional): Number of generated sequences to return. Defaults to 1.
            min_gen_seq_length (int, optional): Minimum length of generated sequences. Defaults to 0.
            max_gen_seq_length (int, optional): Maximum length of generated sequences. Defaults to 512.
            repetition_penalty (float, optional): Penalty for repeated tokens. Defaults to 1.0.
            no_repeat_ngram_size (int, optional): Size of n-grams to avoid repeating. Defaults to 0.
            early_stopping (bool, optional): Whether to stop generation early. Defaults to True.
            length_penalty (float, optional): Penalty for longer sequences. Defaults to 1.0.
            num_beam_groups (int, optional): Number of beam groups for diverse beam search. Defaults to 1.
            diversity_penalty (float, optional): Penalty for diverse sequences in diverse beam search. Defaults to 0.0.
            do_sample (bool, optional): Whether to use sampling for generation. Defaults to False.
            temperature (float, optional): Sampling temperature. Defaults to 1.0.
            top_k (int, optional): Top-k value for sampling. Defaults to 50.
            top_p (float, optional): Top-p value for sampling. Defaults to 1.0.

        Returns:
            GenericOutputs: Generated sequences and their scores.
        """
        input_seq_length = input_ids.size(1)
        outputs = self.model.generate(
            input_ids=input_ids,
            max_length=max_gen_seq_length + input_seq_length,
            min_length=min_gen_seq_length + input_seq_length,
            num_beams=num_beams,
            do_sample=do_sample,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=early_stopping,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            num_return_sequences=num_return_sequences,
            bos_token_id=decoder_start_token_id,
            eos_token_id=decoder_end_token_id,
            pad_token_id=decoder_pad_token_id,
            num_beam_groups=num_beam_groups,
            diversity_penalty=diversity_penalty,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            return_dict_in_generate=True,
            output_scores=True,
        )

        sequences = outputs.sequences.reshape(
            -1, num_return_sequences, outputs.sequences.size(-1)
        )
        outputs.sequences = (
            torch.zeros(sequences.size(0), num_return_sequences, max_gen_seq_length).to(
                device=sequences.device
            )
            + decoder_start_token_id
        )
        outputs.sequences[:, :, : sequences.size(-1) - input_seq_length].copy_(
            sequences[:, :, input_seq_length : sequences.size(-1)]
        )

        if num_return_sequences == 1:
            outputs.sequences = outputs.sequences.reshape(-1, max_gen_seq_length)

        return GenericOutputs(
            sequences=outputs.sequences.long(),
            sequences_scores=outputs.sequences_scores,
        )
