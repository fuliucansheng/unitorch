# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import importlib
import importlib.metadata as importlib_metadata
import importlib_resources
import logging
import os
import re
from typing import Dict, List, Optional, Union

from unitorch.utils import cached_path as hf_cached_path
from unitorch.utils import is_remote_url
from unitorch.cli.core import Config


def import_library(library: str) -> bool:
    """Try to import *library*; return True on success, False on failure."""
    try:
        importlib.import_module(library)
        return True
    except importlib_metadata.PackageNotFoundError:
        logging.debug("import %s failed.", library)
        return False


UNITORCH_HF_ENDPOINT = os.environ.get("UNITORCH_HF_ENDPOINT", "https://huggingface.co")


def hf_endpoint_url(url: str) -> str:
    if is_remote_url(url):
        return url
    return f"{UNITORCH_HF_ENDPOINT}/{url.lstrip('/')}"


UNITORCH_EXTENSIONS: List[str] = [
    e.strip()
    for e in re.split(r"[,;]", os.environ.get("UNITORCH_EXTENSIONS", ""))
    if e.strip()
]


def set_pkg_extensions(extensions: List[str]) -> None:
    global UNITORCH_EXTENSIONS
    UNITORCH_EXTENSIONS += extensions


def get_pkg_extensions() -> List[str]:
    return UNITORCH_EXTENSIONS


def cached_path(
    url_or_filename: str,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
    proxies: Optional[Dict] = None,
    resume_download: bool = False,
    use_auth_token: Union[bool, str, None] = None,
) -> Optional[str]:
    if not is_remote_url(url_or_filename):
        for pkg in ["unitorch"] + get_pkg_extensions():
            pkg_filename = os.path.join(importlib_resources.files(pkg), url_or_filename)
            if os.path.exists(pkg_filename):
                url_or_filename = pkg_filename
                break

    return hf_cached_path(
        url_or_filename,
        cache_dir=cache_dir,
        force_download=force_download,
        proxies=proxies,
        resume_download=resume_download,
        use_auth_token=use_auth_token,
    )


from unitorch.cli.decorators import (
    config_defaults_init,
    config_defaults_method,
)
from unitorch.cli.replicas import PipelineReplicaLease, PipelineReplicaPool
from unitorch.cli.registry import (
    ProcessRegistry,
    Registry,
    get_import_module,
    init_registered_module,
    init_registered_process,
    register_dataset,
    register_fastapi,
    register_loss,
    register_model,
    register_optim,
    register_process,
    register_scheduler,
    register_score,
    register_task,
    register_writer,
    registered_dataset,
    registered_fastapi,
    registered_loss,
    registered_model,
    registered_optim,
    registered_process,
    registered_scheduler,
    registered_score,
    registered_task,
    registered_writer,
    registry_func,
)
from unitorch.cli.base import (
    GenericCopilotRemoteSpec,
    GenericCopilotTool,
    GenericFastAPI,
    register_copilot_tool,
    registered_copilot_tool,
    serialize_copilot_output,
)
from unitorch.cli.writers import WriterMixin, WriterOutputs

import unitorch.cli.datasets
import unitorch.cli.losses
import unitorch.cli.models
import unitorch.cli.optims
import unitorch.cli.schedulers
import unitorch.cli.scores
import unitorch.cli.tasks
import unitorch.cli.writers
