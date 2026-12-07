# Examples

This directory contains ready-to-use configuration files and examples for training, evaluation, inference, serving, and model conversion with unitorch.

## Directory Structure

```text
src/unitorch/cli/configs/
├── classification/     # Text, image, and multimodal classification
├── deepspeed/          # DeepSpeed optimizer configs
├── detection/          # Open-vocabulary object detection
├── diffusion/          # Image & video generation/editing (FLUX.2, FLUX.3, QWenImage, Wan, Lucy)
├── fastapis/           # Focused FastAPI model server configs
├── fastapis.ini        # Multi-service FastAPI model server config
├── generation/         # Causal LM and VLM generation (QWen3, Gemma 4, LLaMA)
├── pretrain/           # Pretraining (CLIP, VAE)
├── segmentation/       # Image segmentation & background removal
├── servers/            # Lightweight HTTP / zip file-serving configs
└── clip-interrogator.ini

examples/
├── configs/
│   ├── deepspeed/      # FLUX.2 ZeRO-3 CPU offload config
│   └── diffusion/      # Portable FLUX.2 dev & klein-4b text2image/editing configs
└── deepseek-moe-16b/   # Megatron-Core DeepSeek-MoE-16B config & weight conversion
```

---

## `src/unitorch/cli/configs/`

### `classification/`

| File | Model | Input |
|------|-------|-------|
| `roberta.ini` | RoBERTa | text |
| `llama.ini` | LLaMA | text |
| `llama.lora.ini` | LLaMA + LoRA | text |
| `clip.ini` | CLIP | text + image |
| `clip.lora.ini` | CLIP + LoRA | text + image |
| `text_clip.ini` | CLIP | text only |
| `image_clip.ini` | CLIP | image only |
| `swin.ini` | Swin Transformer | image |
| `dinov2.ini` | DINOv2 | image |

```bash
unitorch-train src/unitorch/cli/configs/classification/roberta.ini \
    --train_file train.tsv --dev_file dev.tsv --test_file test.tsv
```

TSV columns: `text`, `label` (or `text`, `image`, `label` for multimodal).

---

### `generation/`

| File | Model | Notes |
|------|-------|-------|
| `gemma.ini` | Gemma 4 | causal LM |
| `gemma.lora.ini` | Gemma 4 + LoRA | PEFT fine-tuning |
| `gemma_vl.ini` | Gemma 4-VL | vision-language |
| `llama.ini` | LLaMA | causal LM |
| `llama.lora.ini` | LLaMA + LoRA | PEFT fine-tuning |
| `qwen.ini` | QWen3 | causal LM |
| `qwen.lora.ini` | QWen3 + LoRA | PEFT fine-tuning |
| `qwen.dpo.lora.ini` | QWen3 + DPO LoRA | preference learning |
| `qwen.grpo.lora.ini` | QWen3 + GRPO LoRA | RL fine-tuning (offline rollouts) |
| `qwen.grpo.online.lora.ini` | QWen3 + GRPO LoRA | RL fine-tuning with separate-process online sampler |
| `megatron.gpt.ini` | Megatron GPT | Megatron-Core distributed finetuning |
| `qwen.vllm.ini` | QWen3 (vLLM) | high-throughput inference |
| `qwen_vl.ini` | QWen3-VL | vision-language |
| `qwen_vl.dpo.lora.ini` | QWen3-VL + DPO LoRA | preference learning |
| `qwen_vl.vllm.ini` | QWen3-VL (vLLM) | high-throughput inference |

```bash
# Single-GPU training
unitorch-train src/unitorch/cli/configs/generation/qwen.lora.ini \
    --train_file train.tsv --dev_file dev.tsv

# Multi-GPU training with torchrun
torchrun --no_python --nproc_per_node 4 \
    unitorch-train src/unitorch/cli/configs/generation/qwen.lora.ini \
    --train_file train.tsv --dev_file dev.tsv
```

TSV columns: `encode` (input), `decode` (target); DPO adds `win_decode`, `lose_decode`.

---

### `diffusion/`

Image and video generation/editing with FLUX.2, FLUX.3, QWenImage, Wan (`wan-v2.2-ti2v-5b`), and Lucy.

| Subdirectory | Task | Files |
|---|---|---|
| `text2image/` | Text → image | `flux2.ini`, `flux2.lora.ini`, `flux3.ini`, `flux3.klein-base.e2e.ini`, `flux3.klein-base.lora.ini`, `qwen-image.ini`, `qwen-image.lora.ini` |
| `editing/` | Image / video editing | `flux2.ini`, `flux2.lora.ini`, `flux3.ini`, `flux3.klein-base.e2e.ini`, `flux3.klein-base.lora.ini`, `lucy.ini`, `lucy.lora.ini`, `qwen-image.ini`, `qwen-image.lora.ini` |
| `text2video/` | Text → video | `wan.ini`, `wan.lora.ini` |
| `image2video/` | Image → video | `wan.ini`, `wan.lora.ini` |

Portable FLUX.2 dev and klein-4b end-to-end and LoRA configs with relative paths also live under `examples/configs/diffusion/{text2image,editing}/` alongside `examples/configs/deepspeed/flux2.zero3.cpu.json`.

---

### `detection/`

| File | Model | Task |
|------|-------|------|
| `grounding_dino.ini` | Grounding DINO | Open-vocabulary object detection |

### `segmentation/`

| File | Model | Task |
|------|-------|------|
| `sam.ini` | SAM | Segment Anything |
| `mask2former.ini` | Mask2Former | Panoptic segmentation |
| `bria.ini` | BRIA | Background removal |

### `pretrain/`

| File | Model | Task |
|------|-------|------|
| `clip.ini` | CLIP | Contrastive image-text pretraining |
| `vae.ini` | VAE | Variational autoencoder pretraining |

### `fastapis/` & `servers/`

| File | Purpose |
|------|---------|
| `fastapis.ini` | Combined FastAPI server (Gemma 4, QWen3, FLUX.2, Wan, Lucy) |
| `fastapis/clip.ini` | CLIP classification/matching FastAPI service |
| `fastapis/flux2.ini` | FLUX.2 text2image/editing FastAPI service |
| `fastapis/gemma.ini` | Gemma 4 / Gemma 4-VL FastAPI service |
| `fastapis/lucy.ini` | Lucy video editing FastAPI service |
| `fastapis/wan.ini` | Wan text2video/image2video FastAPI service |
| `servers/http_files.ini` | Static HTTP file server |
| `servers/zip_files.ini`, `servers/zip_files.v2.ini`, `servers/zip_saver.ini` | Zip archive file servers |

```bash
unitorch-fastapi src/unitorch/cli/configs/fastapis.ini --port 8000 --device cpu
```

---

## `examples/deepseek-moe-16b/`

Large language model training with Megatron-Core parallelism:

| File | Description |
|------|-------------|
| `config.ini` | Megatron supervised training config for DeepSeek-MoE-16B (TP=8, PP=1) |
| `config.json` | Megatron `TransformerConfig` JSON (28 layers, 64 experts) |
| `processing.py` | HuggingFace → Megatron weight conversion with TP/PP/EP sharding |

```bash
python3 examples/deepseek-moe-16b/processing.py \
    --hf_dir /path/to/hf_model \
    --out_dir ./cache/deepseek-moe-16b \
    --tp_size 8 --pp_size 2 --ep_size 1

torchrun --no_python --nproc_per_node 16 \
    unitorch-train examples/deepseek-moe-16b/config.ini \
    --train_file train.tsv --dev_file dev.tsv
```

---

## Common CLI Patterns

```bash
unitorch-train   <config.ini> [--key value ...]
unitorch-eval    <config.ini> [--key value ...]
unitorch-infer   <config.ini> [--key value ...]
unitorch-fastapi <config.ini> --port 8000 --device cpu
```

Override any section parameter from the command line with `--<section>@<key> <value>`:

```bash
unitorch-train src/unitorch/cli/configs/generation/qwen.lora.ini \
    --train_file ./my_train.tsv \
    --core/optim/adamw@learning_rate 5e-5 \
    --train_batch_size 4
```
