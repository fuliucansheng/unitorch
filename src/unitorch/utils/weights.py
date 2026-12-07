# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import json
import logging
import re
from typing import Any, Dict, List, Optional, Union

import safetensors
import torch
from transformers import AddedToken

from unitorch.utils.cache import cached_path


def read_file(file: str, lines: bool = False) -> Union[str, List[str]]:
    """Read a text file and return its contents as a string or list of lines."""
    with open(file, "r") as f:
        content = f.read()
    return content.splitlines() if lines else content


def read_json_file(file: str) -> Any:
    """Parse and return the contents of a JSON file."""
    with open(file, "r") as f:
        return json.load(f)


def remap_state_dict_key(
    key: str,
    replace_keys: Optional[Dict[str, str]] = None,
    prefix_keys: Optional[Dict[str, str]] = None,
) -> str:
    """Apply prefix and regex replacement rules to a single state-dict key."""
    if prefix_keys:
        for pattern, prefix in prefix_keys.items():
            if re.match(pattern, key):
                key = prefix + key
                break
    if replace_keys:
        for pattern, replacement in replace_keys.items():
            key = re.sub(pattern, replacement, key)
    return key


def load_weight(
    path: Optional[Union[str, List[str]]],
    replace_keys: Optional[Dict[str, str]] = None,
    prefix_keys: Optional[Dict[str, str]] = None,
    use_auth_token: Union[bool, str, None] = None,
) -> Dict[str, Any]:
    """Load model weights from one or more checkpoint files.

    Args:
        path: Single path or list of paths to ``.safetensors`` or PyTorch checkpoint files.
        replace_keys: Mapping of regex patterns to replacement strings applied to state-dict keys.
        prefix_keys: Mapping of regex patterns to prefix strings prepended to matching keys.
        use_auth_token: HuggingFace auth token, or ``True`` to read it from
            ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN``.

    Returns:
        Merged state dictionary with keys transformed according to *replace_keys* and *prefix_keys*.
    """
    if path is None:
        return {}

    replace_keys = replace_keys or {}
    prefix_keys = prefix_keys or {}

    if isinstance(path, str):
        path = [path]

    state_dict: Dict[str, Any] = {}
    for p in path:
        logging.debug("Resolving weight source %s", p)
        local = cached_path(p, use_auth_token=use_auth_token)
        logging.debug("Loading weight file %s", local)
        if p.endswith(".safetensors"):
            chunk = safetensors.torch.load_file(local)
        else:
            chunk = torch.load(local, map_location="cpu")
        logging.debug("Loaded %d tensors from %s", len(chunk), local)
        state_dict.update(chunk)

    return {
        remap_state_dict_key(key, replace_keys=replace_keys, prefix_keys=prefix_keys): value
        for key, value in state_dict.items()
    }


def get_added_token(spec: Union[str, Dict[str, Any]]) -> AddedToken:
    """Construct an ``AddedToken`` from a string or attribute dictionary.

    Args:
        spec: Token string or dict with ``content`` and optional fields
              ``lstrip``, ``rstrip``, ``normalized``, ``special``, ``single_word``.

    Returns:
        Configured ``AddedToken`` instance.

    Raises:
        ValueError: If *spec* is not a ``str`` or ``dict``.
    """
    if isinstance(spec, str):
        return AddedToken(
            spec,
            lstrip=False,
            rstrip=False,
            normalized=False,
            single_word=False,
        )
    if isinstance(spec, dict):
        return AddedToken(
            spec["content"],
            lstrip=spec.get("lstrip", False),
            rstrip=spec.get("rstrip", False),
            normalized=spec.get("normalized", False),
            special=spec.get("special", False),
            single_word=spec.get("single_word", False),
        )
    raise ValueError(f"Unsupported spec type: {type(spec)}")
