# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

from dataclasses import dataclass
from pathlib import Path

import torch

from unitorch.cli.copilots.base import (
    GenericCopilotRemoteSpec,
    register_copilot_tool,
    registered_copilot_tool,
    serialize_copilot_output,
)
from unitorch.cli.core import Config
from unitorch.cli.registry import (
    ProcessRegistry,
    Registry,
    init_registered_module,
)


def test_registry_register_and_init(tmp_path: Path):
    ini = tmp_path / "reg.ini"
    ini.write_text("[demo]\nvalue = 123\n", encoding="utf-8")
    cfg = Config(str(ini))

    reg = Registry("demo")

    @reg.register("core/demo/item")
    class DemoItem:
        def __init__(self, value: int):
            self.value = value

        @classmethod
        def from_config(cls, config: Config, **kwargs):
            return cls(value=config.getdefault("demo", "value", 0))

    assert "core/demo/item" in reg
    assert reg["core/demo/item"]["obj"] is DemoItem

    inst = init_registered_module("core/demo/item", cfg, reg)
    assert isinstance(inst, DemoItem)
    assert inst.value == 123
    assert init_registered_module("core/demo/missing", cfg, reg) is None


def test_registry_with_decorator(tmp_path: Path):
    ini = tmp_path / "reg2.ini"
    ini.write_text("[demo]\n", encoding="utf-8")
    cfg = Config(str(ini))

    reg = Registry("decorated")

    def wrap_cls(cls):
        class Wrapped(cls):
            wrapped = True

        return Wrapped

    @reg.register("core/demo/wrapped", decorators=wrap_cls)
    class BaseItem:
        @classmethod
        def from_config(cls, config: Config, **kwargs):
            return cls()

    inst = reg.init("core/demo/wrapped", cfg)
    assert getattr(inst, "wrapped", False) is True


_PROC_REGISTRY = ProcessRegistry()


class _DemoProcessor:
    def __init__(self, prefix: str):
        self.prefix = prefix

    @classmethod
    def from_config(cls, config: Config, **kwargs):
        return cls(prefix=config.getdefault("proc", "prefix", "p"))

    @_PROC_REGISTRY.register("core/process/demo/format")
    def format_text(self, text: str) -> str:
        return f"{self.prefix}:{text}"


def test_process_registry_init(tmp_path: Path):
    ini = tmp_path / "proc.ini"
    ini.write_text("[proc]\nprefix = hi\n", encoding="utf-8")
    cfg = Config(str(ini))

    fn = _PROC_REGISTRY.init("core/process/demo/format", cfg)
    assert fn("world") == "hi:world"
    assert _PROC_REGISTRY.init("core/process/missing", cfg) is None


@dataclass
class _SampleResult:
    path: Path
    raw: bytes
    tensor: torch.Tensor


def test_copilot_tool_registration_and_serialization():
    name = "core/copilot/test_registry_dummy"
    try:
        @register_copilot_tool(
            name=name,
            description="Dummy test tool",
            tags=["test"],
            remote={"route": "/dummy", "method": "post", "resp_type": "json"},
        )
        def dummy_tool(x: int = 1):
            return _SampleResult(
                path=Path("a/b.txt"),
                raw=b"abc",
                tensor=torch.tensor([x, x + 1]),
            )

        tool = registered_copilot_tool[name]
        assert isinstance(tool.remote, GenericCopilotRemoteSpec)
        assert tool.remote.method == "POST"
        result = tool.invoke(x=5)
        assert result == {
            "path": "a/b.txt",
            "raw": {"type": "bytes", "encoding": "base64", "data": "YWJj"},
            "tensor": [5, 6],
        }
        assert serialize_copilot_output((1, Path("z"))) == [1, "z"]
    finally:
        registered_copilot_tool.pop(name, None)
