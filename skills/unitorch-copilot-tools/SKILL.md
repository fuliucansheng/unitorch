---
name: "unitorch-copilot-tools"
description: "Use when an agent needs to discover or invoke unitorch copilot tools, inspect registered models, processors, tasks, FastAPI services, and writers, or automate ML workflows through unitorch-copilot-cli."
version: "0.0.2.1"
author: "fuliucansheng@gmail.com"
license: "MIT"
metadata:
  hermes:
    tags: ["unitorch", "copilot", "cli", "skills", "ml", "clawhub", "hermeshub"]
    related_skills: ["unitorch-config-ini", "unitorch-train-model", "unitorch-infer-model", "unitorch-serve-fastapi"]
  clawhub:
    tags: ["unitorch", "copilot", "cli", "skills", "ml", "clawhub", "hermeshub"]
related_skills: ["unitorch-config-ini", "unitorch-train-model", "unitorch-infer-model", "unitorch-serve-fastapi"]
---

# unitorch-copilot-tools

## Overview

`unitorch-copilot-tools` is the generated skill index for unitorch copilot tools. Use it to discover registered components, invoke tools through `unitorch-copilot-cli`, call the same tools from Python, and bridge to remote services exposed by `unitorch-fastapi` when a tool declares a FastAPI adapter. It also preserves access to model and algorithm related workflows, including package info discovery for registered unitorch components.

## Install

Generate the canonical project skills under the root `skills/` directory:

Install unitorch first; for local development, use an editable install such as `python3 -m pip install -e .` and run without `PYTHONPATH=src`:

```bash
npm run generate-skills
```

Install the published root skills into an agent skill folder with the external `skills` npm package:

```bash
npx skills add fuliucansheng/unitorch
npx skills add fuliucansheng/unitorch --folder ./agent-skills
```

With `--folder ./agent-skills`, that external installer copies the root `skills/` package and can report:

```json
{
  "repo": "fuliucansheng/unitorch",
  "folder": "./agent-skills",
  "copied": [
    "unitorch-config-ini",
    "unitorch-copilot-tools",
    "unitorch-infer-model",
    "unitorch-replace-decorator",
    "unitorch-serve-fastapi",
    "unitorch-train-model"
  ]
}
```

Generate, export, and validate from Python when updating this repository:

```bash
python3 -m unitorch.cli.copilots.skills install all --folder ./skills --force true
python3 -m unitorch.cli.copilots.skills validate --folder ./skills
```

## When To Use

- Discover registered unitorch models, processors, tasks, writers, and services.
- Invoke small agent-facing utilities through `unitorch-copilot-cli`.
- Install the packaged root `skills/` tree into an agent-local skill folder with the external `skills` npm package.

## CLI

```bash
unitorch-copilot-cli
unitorch-copilot-cli <tool-name> --arg=value
```

## Python

```python
from unitorch.cli.copilots import get_copilot_tool

tool = get_copilot_tool("core/copilot/pkg_infos")
result = tool.invoke(name="model")
```

## Registered Tools

| Tool | Skill | Description |
|------|-------|-------------|
| `core/copilot/pkg_infos` | [core-copilot-pkg_infos](core-copilot-pkg_infos/SKILL.md) | List registered unitorch packages and copilot tools. |

## Verification Checklist

- Run `python3 -m unitorch.cli.copilots.skills validate --folder ./skills` after generation.
- Confirm the parent index lists every generated child skill.
- Confirm the root `skills/` package contains `skills/unitorch-copilot-tools/SKILL.md` and child `SKILL.md` files before installing it elsewhere.

## Common Pitfalls

- Generate into `skills/` so the generated copilot skill sits beside the hand-written root skills.
- Use `npx skills add fuliucansheng/unitorch` only through the external open-agent skills ecosystem; this repository does not publish or alias that installer.
- The external installer copies published skills into an agent-local folder; it does not regenerate this repository's skill markdown.
- Install unitorch and any extension packages before generation; do not rely on `PYTHONPATH=src` as the normal path.
- Keep the checked-in root `skills/` tree in sync when copilot tool metadata or installation guidance changes.
