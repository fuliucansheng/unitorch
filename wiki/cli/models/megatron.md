# unitorch.cli.models.megatron

## MegatronGPTForGeneration

!!! tip
    **`core/model/generation/megatron/gpt`** is the section for configuration of MegatronGPTForGeneration.

Supports distributed pretraining and finetuning with `core/task/megatron/supervised`, including configurable `dtype` (`bfloat16`/`float16`/`float32`), `pretrained_weight_path`, `freeze_base_model`, and `trainable_module_patterns`.

::: unitorch.cli.models.megatron.modeling_gpt.MegatronGPTForGeneration
