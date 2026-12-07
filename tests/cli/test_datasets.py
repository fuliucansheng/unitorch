# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import json
from pathlib import Path

import torch

from unitorch.cli import Config, init_registered_module, registered_dataset
from unitorch.cli.datasets.hf import ASTDatasets, ASTHFIterableDatasets
from unitorch.datasets.hf import HFDatasets, HFIterableDatasets


def _write_sample_files(tmp_path: Path):
    tsv_path = tmp_path / "data.tsv"
    tsv_path.write_text(
        "hello\t1\n"
        "world\t0\n"
        "foo\t1\n"
        "bar\t0\n",
        encoding="utf-8",
    )

    csv_path = tmp_path / "data.csv"
    csv_path.write_text(
        "text,label\n"
        "alpha,1\n"
        "beta,0\n"
        "gamma,1\n",
        encoding="utf-8",
    )

    jsonl_path = tmp_path / "data.jsonl"
    rows = [
        {"text": "one", "label": 1, "feats": "1.0 2.0"},
        {"text": "two", "label": 0, "feats": "3.0 4.0"},
        {"text": "three", "label": 1, "feats": "5.0 6.0"},
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return tsv_path, csv_path, jsonl_path


def test_hf_datasets_local_tsv_csv_jsonl(tmp_path: Path):
    tsv_path, csv_path, jsonl_path = _write_sample_files(tmp_path)

    ds_tsv = HFDatasets.from_csv(
        data_files=str(tsv_path), names=["text", "label"], sep="\t"
    )
    assert ds_tsv is not None
    assert len(ds_tsv) == 4
    assert ds_tsv[0]["text"] == "hello"
    assert int(ds_tsv[0]["label"]) == 1

    ds_csv = HFDatasets.from_csv(data_files=str(csv_path), sep=",")
    assert ds_csv is not None
    assert len(ds_csv) == 3
    assert ds_csv[1]["text"] == "beta"

    ds_json = HFDatasets.from_json(data_files=str(jsonl_path))
    assert ds_json is not None
    assert len(ds_json) == 3
    assert ds_json[2]["text"] == "three"

    # Non-existent file returns None
    assert HFDatasets.from_csv(data_files=str(tmp_path / "missing.tsv")) is None
    assert HFDatasets.from_json(data_files=None) is None


def test_hf_iterable_datasets_and_skip_step(tmp_path: Path):
    _, _, jsonl_path = _write_sample_files(tmp_path)

    it_ds = HFIterableDatasets.from_json(data_files=str(jsonl_path))
    assert it_ds is not None
    first_two = [next(iter(it_ds)) for _ in range(2)]
    assert len(first_two) == 2

    ast_it = ASTHFIterableDatasets(
        dataset=it_ds.dataset,
        process_functions=[],
        enable_ddp_partition=False,
    )
    if hasattr(ast_it.dataset, "set_epoch"):
        ast_it.dataset.set_epoch(1)
    ast_it.set_skip_step(1)
    sample_inputs, sample_targets = next(iter(ast_it))
    assert sample_inputs is not None
    assert sample_targets is not None


def test_ast_datasets_preprocess_pipeline_from_config(tmp_path: Path):
    _, _, jsonl_path = _write_sample_files(tmp_path)

    ini = tmp_path / "ast_ds.ini"
    ini.write_text(
        "[core/dataset/ast]\n"
        "template = json\n"
        "\n"
        "[core/dataset/ast/train]\n"
        f"data_files = {jsonl_path}\n"
        "preprocess_functions = [\n"
        "    \"core/process/features(feats, sep=' ', dtype='float', key='features')\",\n"
        "    \"core/process/number(label, dtype='int', key='label')\",\n"
        "  ]\n",
        encoding="utf-8",
    )
    cfg = Config(str(ini))
    ast_bundle = init_registered_module("core/dataset/ast", cfg, registered_dataset)
    assert isinstance(ast_bundle, ASTDatasets)

    train_ds = ast_bundle.get("train")
    assert len(train_ds) == 3
    inputs, targets = train_ds[0]
    inp_dict = inputs.dict()
    assert "features" in inp_dict and "label" in inp_dict
    assert torch.allclose(inp_dict["features"], torch.tensor([1.0, 2.0]))
    assert inp_dict["label"].item() == 1
    assert targets is not None
