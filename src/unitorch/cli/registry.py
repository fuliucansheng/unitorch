# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import sys
import traceback
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Union

from unitorch.cli.core import Config
from unitorch.utils import rpartial


class Registry(dict):
    """Dictionary-backed component registry supporting decorator registration."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind

    def register(
        self,
        name: str,
        decorators: Union[Callable, List[Callable], None] = None,
    ) -> Callable:
        """Return a class decorator that registers *name* in this registry."""

        def actual_func(obj: Any) -> Any:
            self[name] = {"obj": obj, "decorators": decorators}
            return obj

        return actual_func

    def init(self, name: str, config: Config, **kwargs) -> Any:
        """Instantiate the component registered under *name* from *config*."""
        if name not in self:
            return None
        entry = self[name]
        obj = entry["obj"]
        decorators = entry["decorators"]
        if decorators:
            return decorators(obj).from_config(config, **kwargs)
        return obj.from_config(config, **kwargs)


def get_import_module(import_file: str):
    """Find the loaded module corresponding to *import_file*."""
    for mod in sys.modules.copy().values():
        if hasattr(mod, "__file__") and mod.__file__ == import_file:
            return mod
    raise ValueError(f"Cannot find module for file: {import_file!r}")


class ProcessRegistry(dict):
    """Dictionary-backed registry for processor methods bound to their owning class."""

    def register(
        self,
        name: str,
        decorators: Union[Callable, List[Callable], None] = None,
    ) -> Callable:
        """Register a processor method by capturing its enclosing class and module."""

        def actual_func(obj: Callable) -> Callable:
            trace_stacks = traceback.extract_stack()
            import_file = trace_stacks[-2][0]
            import_cls_name = trace_stacks[-2][2]
            import_module = get_import_module(import_file)
            self[name] = {
                "cls": {"module": import_module, "name": import_cls_name},
                "obj": obj,
                "decorators": decorators,
            }
            return obj

        return actual_func

    def init(self, name: str, config: Config, **kwargs) -> Any:
        """Instantiate the owning processor class and bind the registered method."""
        if name not in self:
            return None
        entry = self[name]
        cls = getattr(entry["cls"]["module"], entry["cls"]["name"])
        inst = cls.from_config(config, **kwargs)
        if entry["decorators"]:
            return rpartial(entry["decorators"](entry["obj"]), inst)
        return rpartial(entry["obj"], inst)


def registry_func(
    name: str,
    decorators: Union[Callable, List[Callable], None] = None,
    save_dict: Optional[Dict] = None,
) -> Callable:
    """Return a class decorator that registers *name* in *save_dict*."""
    if save_dict is None:
        save_dict = {}

    def actual_func(obj: Any) -> Any:
        save_dict[name] = {"obj": obj, "decorators": decorators}
        return obj

    return actual_func


registered_score = Registry("score")
registered_dataset = Registry("dataset")
registered_loss = Registry("loss")
registered_model = Registry("model")
registered_optim = Registry("optim")
registered_writer = Registry("writer")
registered_scheduler = Registry("scheduler")
registered_task = Registry("task")
registered_fastapi = Registry("fastapi")
registered_process = ProcessRegistry()

register_score = registered_score.register
register_dataset = registered_dataset.register
register_loss = registered_loss.register
register_model = registered_model.register
register_optim = registered_optim.register
register_writer = registered_writer.register
register_scheduler = registered_scheduler.register
register_task = registered_task.register
register_fastapi = registered_fastapi.register
register_process = registered_process.register


def init_registered_module(
    name: str,
    config: Config,
    registered_module: Dict,
    **kwargs,
) -> Any:
    """Instantiate a registered component from *registered_module*."""
    if isinstance(registered_module, Registry):
        return registered_module.init(name, config, **kwargs)
    if name not in registered_module:
        return None
    v = registered_module[name]
    if v["decorators"]:
        return v["decorators"](v["obj"]).from_config(config, **kwargs)
    return v["obj"].from_config(config, **kwargs)


def init_registered_process(
    name: str,
    config: Config,
    **kwargs,
) -> Any:
    """Instantiate and bind a registered processor function."""
    return registered_process.init(name, config, **kwargs)
