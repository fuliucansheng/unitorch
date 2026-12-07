# Service Examples

unitorch provides lightweight HTTP and file-serving utilities via `unitorch-fastapi` alongside model serving endpoints.

## Quick Examples

### Python API

```python
import unitorch
from unitorch.models.qwen import QWen3ForGeneration
from unitorch.cli import Config

model = QWen3ForGeneration("path/to/qwen3/config.json")
config = Config("src/unitorch/cli/configs/generation/qwen.lora.ini")
```

### Multi-GPU Training

```bash
torchrun --no_python --nproc_per_node 4 \
    unitorch-train src/unitorch/cli/configs/generation/qwen.lora.ini \
    --train_file path/to/train.tsv --dev_file path/to/dev.tsv
```

### Single-GPU Inference

```bash
unitorch-infer src/unitorch/cli/configs/generation/qwen.lora.ini --test_file path/to/test.tsv
```

### FastAPI File Service

See [Zip Files Service](zip_files.md) for serving archived datasets and media over HTTP with `unitorch-fastapi`.
