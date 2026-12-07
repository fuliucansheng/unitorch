# unitorch.cli.tasks

## SupervisedTask

!!! tip
    **`core/task/supervised`** is the section for configuration of SupervisedTask.

::: unitorch.cli.tasks.supervised.SupervisedTask

## DeepspeedTask

!!! tip
    **`core/task/deepspeed/supervised`** is the section for configuration of DeepspeedTask.

::: unitorch.cli.tasks.deepspeed.DeepspeedTask

## MegatronTask

!!! tip
    **`core/task/megatron/supervised`** is the section for configuration of MegatronTask.

Supports distributed training (`unitorch-train`) and evaluation (`unitorch-eval`) with TP, PP, optional interleaved VP (`virtual_pipeline_model_parallel_size`), CP, and optional `dev` splits.

::: unitorch.cli.tasks.megatron.MegatronTask
