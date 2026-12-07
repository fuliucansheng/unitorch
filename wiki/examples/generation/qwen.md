# QWen3 Text Generation

This example demonstrates fine-tuning and running batch inference with **QWen3** (full fine-tuning or PEFT LoRA) using `unitorch-train` and `unitorch-infer`.

## Data Format

Prepare tab-separated files (`train.tsv`, `dev.tsv`, `test.tsv`):

- `train.tsv` / `dev.tsv`: two columns (`encode`, `decode`) for prompt and target response.
- `test.tsv`: one column (`encode`) for inference prompts.

## Full Fine-Tuning Configuration

Reference config: `src/unitorch/cli/configs/generation/qwen.ini`.

```ini
[core/cli]
task_name = core/task/supervised
from_ckpt_dir = ./cache
cache_dir = ./cache
train_file = ./train.tsv
dev_file = ./dev.tsv
test_file = ./test.tsv

[core/model/generation/qwen3]
pretrained_name = qwen3-4b-thinking
no_repeat_ngram_size = 3
max_gen_seq_length = 512

[core/dataset/ast]
names = ['encode', 'decode']

[core/dataset/ast/train]
data_files = ${core/cli:train_file}
preprocess_functions = ['core/process/qwen/generation(encode, decode)']

[core/dataset/ast/dev]
data_files = ${core/cli:dev_file}
preprocess_functions = ['core/process/qwen/generation/inputs(encode)', 'core/process/qwen/generation/labels(decode)']

[core/dataset/ast/test]
names = ['encode']
data_files = ${core/cli:test_file}
preprocess_functions = ['core/process/qwen/generation/inputs(encode)']

[core/process/qwen]
pretrained_name = qwen3-4b-thinking
max_seq_length = 512
max_gen_seq_length = 512

[core/optim/adamw]
learning_rate = 0.0001

[core/scheduler/linear_warmup]
num_warmup_rate = 0.001

[core/task/supervised]
model = core/model/generation/qwen3
optim = core/optim/adamw
scheduler = core/scheduler/linear_warmup
dataset = core/dataset/ast
loss_fn = core/loss/lm
score_fn = core/score/bleu
monitor_fns = ['core/score/bleu', 'core/score/rouge1', 'core/score/rouge2', 'core/score/rougel']
output_header = ['encode']
postprocess_fn = core/postprocess/qwen/detokenize
writer = core/writer/csv
```

## LoRA Fine-Tuning

For parameter-efficient fine-tuning, use `src/unitorch/cli/configs/generation/qwen.lora.ini` (which swaps the model section to `core/model/generation/peft/lora/qwen3`).

## Training

```bash
torchrun --no_python --nproc_per_node 4 \
    unitorch-train src/unitorch/cli/configs/generation/qwen.lora.ini \
    --train_file ./train.tsv \
    --dev_file ./dev.tsv \
    --cache_dir ./cache/qwen_lora
```

## Inference

```bash
unitorch-infer src/unitorch/cli/configs/generation/qwen.lora.ini \
    --from_ckpt_dir ./cache/qwen_lora \
    --test_file ./test.tsv \
    --cache_dir ./cache/qwen_lora
```
