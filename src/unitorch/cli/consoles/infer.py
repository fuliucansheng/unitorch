# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import os
import fire

from unitorch.cli.consoles._runner import run_task_console


@fire.decorators.SetParseFn(str)
def infer(config_path: str, **kwargs):
    run_task_console("infer", config_path, exit_process=False, **kwargs)
    os._exit(0)


def cli_main():
    fire.Fire(infer)
