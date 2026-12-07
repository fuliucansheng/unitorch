# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

from pathlib import Path
from unittest import mock

from unitorch.cli.consoles._runner import parse_cli_params, run_task_console
from unitorch.cli.consoles.copilot import _coerce_kwargs
from unitorch.cli.copilots.base import register_copilot_tool, registered_copilot_tool


def test_parse_cli_params():
    params = parse_cli_params(
        {
            "train_file": "train.tsv",
            "core/optim/adamw@learning_rate": "5e-5",
            "sec@key@with@at": "val",
        }
    )
    assert params == [
        ("core/cli", "train_file", "train.tsv"),
        ("core/optim/adamw", "learning_rate", "5e-5"),
        ("sec", "key@with@at", "val"),
    ]


def test_run_task_console_invokes_action_and_cleans_up(tmp_path: Path):
    ini = tmp_path / "task.ini"
    ini.write_text(
        "[core/cli]\ntask_name = core/task/mock_unit_test\n",
        encoding="utf-8",
    )

    events = []

    class MockTask:
        @classmethod
        def from_config(cls, config, **kwargs):
            events.append(("init", config.getdefault("core/cli", "extra")))
            return cls()

        def train(self):
            events.append(("train", None))

    with (
        mock.patch.dict(
            "unitorch.cli.consoles._runner.registered_task",
            {"core/task/mock_unit_test": {"obj": MockTask, "decorators": None}},
        ),
        mock.patch("unitorch.cli.consoles._runner.wandb.setup") as mock_setup,
        mock.patch("unitorch.cli.consoles._runner.wandb.finish") as mock_finish,
        mock.patch(
            "unitorch.cli.consoles._runner.shutdown_distributed"
        ) as mock_shutdown,
    ):
        run_task_console("train", str(ini), exit_process=False, extra="ok")

    assert events == [("init", "ok"), ("train", None)]
    mock_setup.assert_called_once()
    mock_finish.assert_called_once()
    mock_shutdown.assert_called_once()


def test_copilot_coerce_kwargs():
    tool_name = "core/copilot/test_console_coerce"
    try:
        @register_copilot_tool(name=tool_name)
        def sample_tool(count: int, ratio: float, flag: bool, text: str):
            return (count, ratio, flag, text)

        coerced = _coerce_kwargs(
            tool_name,
            {
                "count": "7",
                "ratio": "0.5",
                "flag": "True",
                "text": "hello",
                "extra": "[1, 2]",
            },
        )
        assert coerced == {
            "count": 7,
            "ratio": 0.5,
            "flag": True,
            "text": "hello",
            "extra": [1, 2],
        }
    finally:
        registered_copilot_tool.pop(tool_name, None)
