# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import os
from typing import Any, Dict, List, Tuple

import torch.distributed as dist

import unitorch.cli
from unitorch.cli import (
    Config,
    cached_path,
    import_library,
    init_registered_module,
    registered_task,
)
import unitorch.cli.wandb as wandb


def parse_cli_params(kwargs: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    """Parse Fire keyword arguments into ``(section, key, value)`` tuples.

    Keys containing ``@`` split on the first ``@`` into ``(section, key)``;
    bare keys default to the ``core/cli`` section.
    """
    params: List[Tuple[str, str, Any]] = []
    for k, v in kwargs.items():
        if "@" in k:
            section, key = k.split("@", 1)
        else:
            section, key = "core/cli", k
        params.append((section, key, v))
    return params


def load_cli_config(config_path: str, kwargs: Dict[str, Any]) -> Config:
    """Resolve *config_path* and construct a :class:`Config` with CLI overrides."""
    resolved = cached_path(config_path)
    return Config(resolved, params=parse_cli_params(kwargs))


def shutdown_distributed() -> None:
    """Destroy the active ``torch.distributed`` process group if initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def run_task_console(
    action: str,
    config_path: str,
    exit_process: bool = True,
    **kwargs,
) -> None:
    """Load config, initialize the registered task, and invoke *action*."""
    try:
        config = load_cli_config(config_path, kwargs)

        depends_libraries = config.getdefault("core/cli", "depends_libraries", None)
        if depends_libraries:
            for library in depends_libraries:
                import_library(library)

        wandb.setup(config)

        task_name = config.getdefault("core/cli", "task_name", None)
        assert task_name is not None and task_name in registered_task
        cli_task = init_registered_module(task_name, config, registered_task)

        getattr(cli_task, action)()
    finally:
        wandb.finish()
        shutdown_distributed()

    if exit_process:
        os._exit(0)
