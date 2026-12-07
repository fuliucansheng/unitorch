# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

from pathlib import Path
import re
import unittest

from unitorch.cli.core import Config


ROOT = Path(__file__).resolve().parents[2]
REMOVED_MODELS = (
    "bart",
    "mbart",
    "beit",
    "bert",
    "xlm_roberta",
    "chinese_clip",
    "kolors",
    "llava",
    "mistral",
    "detr",
    "dpt",
    "segformer",
    "blip",
    "pegasus",
    "xpegasus",
    "t5",
    "visualbert",
    "vit",
)
# Match removed model names in config section/component paths like
# core/model/.../<name>, core/process/<name>, core/fastapi/<name>
REMOVED_COMPONENT_PATTERN = re.compile(
    r"core/(?:model|process|postprocess|fastapi)/(?:[a-z0-9_]+/)*"
    r"(?:" + "|".join(REMOVED_MODELS) + r")(?:|/)"
)


def _discover_ini_files():
    roots = [
        ROOT / "src/unitorch/cli/configs",
        ROOT / "examples/configs",
    ]
    files = []
    for base in roots:
        if base.is_dir():
            files.extend(sorted(base.rglob("*.ini")))
    return files


class ConfigsIntegrityTest(unittest.TestCase):
    def test_all_ini_configs_parse_and_avoid_removed_models(self):
        ini_files = _discover_ini_files()
        self.assertGreater(len(ini_files), 0)

        for path in ini_files:
            rel = path.relative_to(ROOT).as_posix()
            with self.subTest(config=rel):
                cfg = Config(str(path))
                self.assertGreater(len(cfg.sections()), 0, f"No sections in {rel}")
                raw = path.read_text(encoding="utf-8")
                match = REMOVED_COMPONENT_PATTERN.search(raw)
                self.assertIsNone(
                    match,
                    f"Removed model reference {match.group(0)!r} found in {rel}"
                    if match
                    else None,
                )


if __name__ == "__main__":
    unittest.main()
