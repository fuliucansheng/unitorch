# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import logging
import os
from typing import Dict, List, Optional, Tuple, Union

import safetensors
import torch
import torch.nn as nn
from transformers.utils import ModelOutput as GenericOutputs

from unitorch.utils import load_weight, remap_state_dict_key


def _collect_state_dicts(
    weight_path: Optional[Union[str, List[str]]] = None,
    state_dict: Optional[Union[Dict, List[Dict]]] = None,
) -> List[Dict]:
    state_dicts: List[Dict] = []
    if weight_path:
        paths = [weight_path] if isinstance(weight_path, str) else list(weight_path)
        for path in paths:
            logging.debug("Loading weights from %s", path)
        state_dicts.extend(load_weight(p) for p in paths)
    if state_dict:
        state_dicts.extend(state_dict if isinstance(state_dict, list) else [state_dict])
    return state_dicts


def _merge_matching_weights(
    target_state_dict: Dict[str, torch.Tensor],
    source_state_dicts: List[Dict],
    replace_keys: Dict[str, str],
    prefix_keys: Dict[str, str],
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    loaded_keys: List[str] = []
    loaded_set = set()

    for sd in source_state_dicts:
        if not sd:
            continue
        for raw_key, value in sd.items():
            key = remap_state_dict_key(
                raw_key,
                replace_keys=replace_keys,
                prefix_keys=prefix_keys,
            )
            if key in target_state_dict and value.shape == target_state_dict[key].shape:
                target_state_dict[key] = value
                if key not in loaded_set:
                    loaded_set.add(key)
                    loaded_keys.append(key)
            else:
                logging.debug(
                    "Key %s with shape %s does not match model shape %s",
                    key,
                    getattr(value, "shape", None),
                    target_state_dict.get(key, torch.empty(0)).shape,
                )

    return target_state_dict, loaded_keys


class CheckpointMixin:
    """Mixin that adds checkpoint save/load and pretrained-weight loading to a model."""

    checkpoint_name = "pytorch_model.bin"
    replace_keys_in_state_dict: Dict[str, str] = {}
    prefix_keys_in_state_dict: Dict[str, str] = {}

    def from_checkpoint(
        self,
        ckpt_dir: str,
        weight_name: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Load model weights from *ckpt_dir*."""
        weight_name = weight_name or self.checkpoint_name
        weight_path = os.path.join(ckpt_dir, weight_name)
        if not os.path.exists(weight_path):
            return
        if weight_path.endswith(".safetensors"):
            state_dict = safetensors.torch.load_file(weight_path)
        else:
            state_dict = torch.load(weight_path, map_location="cpu", weights_only=False)
        self.load_state_dict(state_dict)
        logging.info("%s loaded weights from %s", type(self).__name__, weight_path)

    def save_checkpoint(
        self,
        ckpt_dir: str,
        weight_name: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Save model weights to *ckpt_dir*."""
        os.makedirs(ckpt_dir, exist_ok=True)
        weight_name = weight_name or self.checkpoint_name
        weight_path = os.path.join(ckpt_dir, weight_name)
        state_dict = self.state_dict()
        if weight_path.endswith(".safetensors"):
            safetensors.torch.save_file(state_dict, weight_path)
        else:
            torch.save(state_dict, weight_path)
        logging.info("%s saved checkpoint to %s", type(self).__name__, weight_path)

    def from_pretrained(
        self,
        weight_path: Optional[Union[str, List[str]]] = None,
        state_dict: Optional[Union[Dict, List[Dict]]] = None,
        replace_keys: Optional[Dict[str, str]] = None,
        prefix_keys: Optional[Dict[str, str]] = None,
    ) -> None:
        """Load pretrained weights into the model.

        Args:
            weight_path: Path(s) to pretrained weight file(s).
            state_dict: Pretrained state dict(s) to load from.
            replace_keys: Regex substitution rules ``{pattern: replacement}``
                applied to each key before matching.
            prefix_keys: Regex prefix rules ``{pattern: prefix}`` — the first
                matching pattern prepends *prefix* to the key.
        """
        assert weight_path or state_dict, "weight_path or state_dict must be provided"

        merged_replace_keys = {
            **self.replace_keys_in_state_dict,
            **(replace_keys or {}),
        }
        merged_prefix_keys = {
            **self.prefix_keys_in_state_dict,
            **(prefix_keys or {}),
        }

        state_dicts = _collect_state_dicts(
            weight_path=weight_path,
            state_dict=state_dict,
        )
        self_state_dict, load_keys = _merge_matching_weights(
            self.state_dict(),
            state_dicts,
            replace_keys=merged_replace_keys,
            prefix_keys=merged_prefix_keys,
        )

        self.load_state_dict(self_state_dict, strict=False)
        missed_keys = set(self_state_dict.keys()) - set(load_keys)
        for key in missed_keys:
            logging.debug(
                "%s key %s not in pretrained weights (shape %s)",
                type(self).__name__,
                key,
                self_state_dict[key].shape,
            )
        load_percent = (
            len(load_keys) / len(self_state_dict) * 100 if self_state_dict else 0
        )
        logging.info("%s loaded weights (%d%%)", type(self).__name__, int(load_percent))


class GenericModel(nn.Module, CheckpointMixin):
    """Base class for all unitorch models."""

    def __init__(self) -> None:
        super().__init__()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        if isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def init_weights(self) -> None:
        """Initialise all submodule weights with the default scheme."""
        self.apply(self._init_weights)

    @property
    def dtype(self) -> torch.dtype:
        """Data type of the model's parameters."""
        return next(self.parameters()).dtype

    @property
    def device(self) -> torch.device:
        """Device of the model's parameters."""
        return next(self.parameters()).device
