# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import copy
from pathlib import Path

from unitorch.cli.core import Config


SAMPLE_INI = """
[core/cli]
root_dir = ./workspace
cache_dir = ${core/cli:root_dir}/cache
count = 42
ratio = 0.25
enabled = True
disabled = False
empty_val = None
items = ['a', 'b', 3]
mapping = {'lr': 1e-4, 'beta': 0.9}
raw_expr = 1 + 2
plain_text = hello-world

[core/model/test]
name = demo_model
batch_size = 8
"""


def test_config_parsing_interpolation_and_overrides(tmp_path: Path):
    ini_file = tmp_path / "sample.ini"
    ini_file.write_text(SAMPLE_INI.strip(), encoding="utf-8")

    cfg = Config(
        str(ini_file),
        params=[
            ("core/cli", "count", "100"),
            ("core/extra", "flag", "True"),
        ],
    )

    assert cfg.getdefault("core/cli", "cache_dir") == "./workspace/cache"
    assert cfg.getdefault("core/cli", "count") == 100
    assert cfg.getdefault("core/cli", "ratio") == 0.25
    assert cfg.getdefault("core/cli", "enabled") is True
    assert cfg.getdefault("core/cli", "disabled") is False
    assert cfg.getdefault("core/cli", "empty_val") is None
    assert cfg.getdefault("core/cli", "items") == ["a", "b", 3]
    assert cfg.getdefault("core/cli", "mapping") == {"lr": 1e-4, "beta": 0.9}
    assert cfg.getdefault("core/cli", "raw_expr") == "1 + 2"
    assert cfg.getdefault("core/cli", "plain_text") == "hello-world"
    assert cfg.getdefault("core/cli", "missing_key", "fallback") == "fallback"
    assert cfg.getdefault("missing/section", "k", 7) == 7
    assert cfg.getdefault("core/extra", "flag") is True

    cfg.set_default_section("core/model/test")
    assert cfg.getoption("name") == "demo_model"
    assert cfg.getoption("batch_size") == 8
    assert cfg.getoption("unknown", "default") == "default"


def test_config_hexsha_save_and_copy(tmp_path: Path):
    ini_file = tmp_path / "sample.ini"
    ini_file.write_text(SAMPLE_INI.strip(), encoding="utf-8")

    cfg = Config(str(ini_file))
    sha_full = cfg.hexsha()
    sha_short = cfg.hexsha(8)
    assert len(sha_full) == 40
    assert sha_short == sha_full[:8]

    saved_path = tmp_path / "saved.ini"
    assert cfg.save(str(saved_path)) == str(saved_path)
    assert saved_path.is_file()

    shallow = copy.copy(cfg)
    deep = copy.deepcopy(cfg)
    assert shallow.hexsha() == cfg.hexsha()
    assert deep.hexsha() == cfg.hexsha()
    shallow.set("core/cli", "count", "999")
    assert cfg.getdefault("core/cli", "count") == 42
    assert shallow.hexsha() != cfg.hexsha()
