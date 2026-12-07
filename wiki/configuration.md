---
hide:
  - toc
---
# Configuration

&nbsp;&nbsp;&nbsp;&nbsp;unitorch command workflows use a unified configuration system for the ML lifecycle, including training, inference, evaluation, serving, and agent-driven automation. In this example, we explore configuring `QWen3ForGeneration` in unitorch.

&nbsp;&nbsp;&nbsp;&nbsp;Here is a training command example for QWen3 generation with local files:

```bash
unitorch-train \
    src/unitorch/cli/configs/generation/qwen.ini \
    --train_file train.tsv \
    --dev_file dev.tsv \
    --core/model/generation/qwen3@max_gen_seq_length 256 \
    --core/model/generation/qwen3@no_repeat_ngram_size 0
```

&nbsp;&nbsp;&nbsp;&nbsp;In this command, we provide the path to the configuration file `src/unitorch/cli/configs/generation/qwen.ini` and override specific section options using `--<section>@<key> <value>`. Parameters without `@` override keys in `[core/cli]`. The INI configuration looks like this:

```ini
# model
[core/model/generation/qwen3]
pretrained_name = qwen3-4b-thinking
no_repeat_ngram_size = 3
max_gen_seq_length = 512

# dataset
[core/dataset/ast]
names = ['encode', 'decode']

# ...
```

In this configuration, we specify:

* `pretrained_name`: The registered pretrained checkpoint preset (here `qwen3-4b-thinking`).
* `no_repeat_ngram_size`: N-gram repetition blocking size. Set to `3` in the file and overridden to `0` on the command line.
* `max_gen_seq_length`: Maximum generated sequence length. Set to `512` in the file and overridden to `256` on the command line.

&nbsp;&nbsp;&nbsp;&nbsp;Every CLI model class pairs explicit `__init__` arguments with a `@config_defaults_init` `from_config` classmethod and `@config_defaults_method` decorators on runtime methods such as `generate`:

```python
@register_model("core/model/generation/qwen3", generation_model_decorator)
class QWen3ForGeneration(_QWen3ForGeneration):
    @classmethod
    @config_defaults_init("core/model/generation/qwen3")
    def from_config(cls, config, **kwargs):
        config.set_default_section("core/model/generation/qwen3")
        pretrained_name = config.getoption("pretrained_name", "qwen3-4b-thinking")
        ...
        return inst

    @config_defaults_method("core/model/generation/qwen3")
    def generate(
        self,
        input_ids: torch.Tensor,
        num_beams: Optional[int] = 5,
        max_gen_seq_length: Optional[int] = 512,
        no_repeat_ngram_size: Optional[int] = 0,
        ...
    ):
        ...
```

&nbsp;&nbsp;&nbsp;&nbsp;`from_config` reads initialization arguments from `[core/model/generation/qwen3]` and loads pretrained weights if configured. `@config_defaults_method("core/model/generation/qwen3")` injects section defaults (including any CLI overrides) directly into `generate` at call time.
