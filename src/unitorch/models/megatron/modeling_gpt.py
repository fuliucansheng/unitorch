# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import re
import torch
from typing import List, Optional
from megatron.core import mpu
from megatron.core.transformer import TransformerConfig
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from unitorch.utils import read_json_file
from unitorch.models import GenericOutputs
from unitorch.models.megatron import GenericMegatronModel


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _resolve_dtype(dtype: str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).lower()
    if key not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported Megatron dtype {dtype!r}. Expected one of {sorted(_DTYPE_MAP)}."
        )
    return _DTYPE_MAP[key]


class MegatronGPTForGeneration(GenericMegatronModel):
    """
    Megatron-Core GPT model wrapper supporting pretraining and finetuning.
    """

    modules_to_save_checkpoints = ["model"]

    def __init__(
        self,
        config_path: str,
        vocab_size: int,
        max_position_embeddings: Optional[int] = 512,
        normalization: Optional[str] = "RMSNorm",
        position_embedding_type: Optional[str] = "rope",
        rotary_percent: Optional[float] = 0.5,
        rotary_base: Optional[int] = 10000,
        rope_scaling: Optional[bool] = False,
        num_experts: Optional[int] = None,
        use_transformer_engine: Optional[bool] = False,
        dtype: str = "bfloat16",
        freeze_base_model: bool = False,
        trainable_module_patterns: Optional[List[str]] = None,
    ):
        super().__init__()
        torch_dtype = _resolve_dtype(dtype)
        self._torch_dtype = torch_dtype
        self.config = TransformerConfig(
            **read_json_file(config_path),
            tensor_model_parallel_size=mpu.get_tensor_model_parallel_world_size(),
            pipeline_model_parallel_size=mpu.get_pipeline_model_parallel_world_size(),
            virtual_pipeline_model_parallel_size=mpu.get_virtual_pipeline_model_parallel_world_size(),
            context_parallel_size=mpu.get_context_parallel_world_size(),
            pipeline_dtype=torch_dtype,
            bf16=(torch_dtype == torch.bfloat16),
            fp16=(torch_dtype == torch.float16),
            autocast_dtype=torch_dtype,
        )
        self.use_transformer_engine = use_transformer_engine
        self.tp_size = mpu.get_tensor_model_parallel_world_size()
        self.is_pp_first_rank = mpu.is_pipeline_first_stage(ignore_virtual=True)
        self.is_pp_last_rank = mpu.is_pipeline_last_stage(ignore_virtual=True)
        use_preprocess, use_postprocess = self.is_pp_first_rank, self.is_pp_last_rank

        if num_experts is not None:
            if self.use_transformer_engine:
                self.layer_spec = get_gpt_layer_with_transformer_engine_spec(
                    num_experts=num_experts,
                    moe_grouped_gemm=True,
                    qk_layernorm=True,
                )
            else:
                self.layer_spec = get_gpt_layer_local_spec(
                    num_experts=num_experts,
                    moe_grouped_gemm=True,
                    qk_layernorm=True,
                    normalization=normalization,
                )
        self.model = GPTModel(
            config=self.config,
            transformer_layer_spec=get_gpt_decoder_block_spec(
                self.config,
                use_transformer_engine=use_transformer_engine,
                normalization=normalization,
            ),
            pre_process=use_preprocess,
            post_process=use_postprocess,
            vocab_size=vocab_size,
            max_sequence_length=max_position_embeddings,
            position_embedding_type=position_embedding_type,
            rotary_percent=rotary_percent,
            rotary_base=rotary_base,
            rope_scaling=rope_scaling,
            mtp_block_spec=(
                get_gpt_mtp_block_spec(
                    self.config,
                    self.layer_spec,
                    use_transformer_engine=use_transformer_engine,
                )
                if num_experts is not None
                else None
            ),
        )
        self.model_type = self.model.model_type
        self.model = self.model.to(torch_dtype)

        if freeze_base_model:
            compiled = [re.compile(p) for p in (trainable_module_patterns or [])]
            for name, param in self.model.named_parameters():
                keep_trainable = any(pattern.search(name) for pattern in compiled)
                param.requires_grad = keep_trainable

    def num_trainable_parameters(self) -> int:
        """Return the total number of trainable scalar parameters in this model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_input_tensor(self, input_tensor):
        self.model.decoder.set_input_tensor(input_tensor[0])

    def forward(
        self,
        input_ids: torch.Tensor = None,
        input_ids_label: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        attention_mask_label: Optional[torch.Tensor] = None,
    ):
        if self.is_pp_first_rank:
            batch_size, seq_len = input_ids.size()
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            position_ids = torch.arange(
                seq_len, dtype=torch.long, device=input_ids.device
            )
            position_ids = position_ids.unsqueeze(0).expand(batch_size, seq_len)
            causal_mask = torch.tril(
                torch.ones(
                    (seq_len, seq_len), dtype=torch.bool, device=attention_mask.device
                )
            )
            causal_mask = causal_mask.unsqueeze(0).unsqueeze(
                0
            )  # shape (1, 1, seq_len, seq_len)
            pad_mask = attention_mask.unsqueeze(1).unsqueeze(2).bool()
            pad_mask = pad_mask.expand(-1, -1, seq_len, -1)
            attn_mask_4d = (
                causal_mask & pad_mask
            )  # shape: (batch_size, 1, seq_len, seq_len)
            attn_mask_4d = attn_mask_4d.expand(
                batch_size,
                max(1, self.config.num_attention_heads // max(1, self.tp_size)),
                seq_len,
                seq_len,
            )
            output_tensor = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask_4d.bool(),
                position_ids=position_ids,
                labels=input_ids_label if self.is_pp_last_rank else None,
            )
        else:
            output_tensor = self.model(
                decoder_input=None,
                input_ids=None,
                position_ids=None,
                attention_mask=None,
                labels=input_ids_label,
            )

        if self.is_pp_last_rank:
            losses = output_tensor.float()
            if attention_mask_label is None:
                loss_mask = torch.ones_like(losses, dtype=torch.float32).view(-1)
            else:
                loss_mask = attention_mask_label.view(-1).float()
            loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum().clamp(min=1.0)
            return GenericOutputs(loss=loss)

        return output_tensor
