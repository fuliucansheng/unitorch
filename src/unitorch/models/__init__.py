# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

from unitorch import hf_cached_path
from unitorch.models.base import CheckpointMixin, GenericModel, GenericOutputs
from unitorch.models.modeling_ema import ExponentialMovingAverage
from unitorch.models.onnx import GenericOnnxModel
from unitorch.models.processing_utils import (
    HfImageClassificationProcessor,
    HfLlmProcessor,
    HfTextClassificationProcessor,
    HfTextGenerationProcessor,
)
from unitorch.utils import (
    is_diffusers_available,
    is_megatron_available,
    is_vllm_available,
    load_weight,
    replace,
)

import unitorch.models.bria
import unitorch.models.clip
import unitorch.models.dinov2
import unitorch.models.gemma
import unitorch.models.grounding_dino
import unitorch.models.llama
import unitorch.models.mask2former
import unitorch.models.onnx
import unitorch.models.peft
import unitorch.models.qwen
import unitorch.models.roberta
import unitorch.models.sam
import unitorch.models.siglip
import unitorch.models.swin

if is_diffusers_available():
    import unitorch.models.diffusers

if is_megatron_available():
    import unitorch.models.megatron

if is_vllm_available():
    import unitorch.models.vllm
