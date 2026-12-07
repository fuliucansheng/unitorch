# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from unitorch.cli import Config, init_registered_module, registered_writer
from unitorch.cli.writers import (
    GeneralCsvWriter,
    GeneralJsonlWriter,
    GeneralParquetWriter,
    WriterOutputs,
)


def _sample_chunks():
    df1 = pd.DataFrame({"id": [1, 2], "text": ["alpha", "beta"], "score": [0.1, 0.2]})
    df2 = pd.DataFrame({"id": [3, 4], "text": ["gamma", "delta"], "score": [0.3, 0.4]})
    return WriterOutputs(df1), WriterOutputs(df2)


def test_csv_writer_from_config_and_disk_output(tmp_path: Path):
    out_file = tmp_path / "out.tsv"
    ini = tmp_path / "csv.ini"
    ini.write_text(
        "[core/writer/csv]\n"
        "header = True\n"
        "sep = ,\n"
        "columns = ['id', 'text']\n",
        encoding="utf-8",
    )
    cfg = Config(str(ini))
    writer = init_registered_module(
        "core/writer/csv", cfg, registered_writer, output_file=str(out_file)
    )
    assert isinstance(writer, GeneralCsvWriter)

    chunk1, chunk2 = _sample_chunks()
    writer.process_start(chunk1)
    writer.process_chunk(chunk2)
    writer.process_end()

    loaded = pd.read_csv(out_file)
    assert list(loaded.columns) == ["id", "text"]
    assert loaded["id"].tolist() == [1, 2, 3, 4]
    assert loaded["text"].tolist() == ["alpha", "beta", "gamma", "delta"]


def test_jsonl_writer_from_config_and_disk_output(tmp_path: Path):
    out_file = tmp_path / "out.jsonl"
    ini = tmp_path / "jsonl.ini"
    ini.write_text(
        "[core/writer/jsonl]\n"
        "columns = ['id', 'score']\n",
        encoding="utf-8",
    )
    cfg = Config(str(ini))
    writer = init_registered_module(
        "core/writer/jsonl", cfg, registered_writer, output_file=str(out_file)
    )
    assert isinstance(writer, GeneralJsonlWriter)

    chunk1, chunk2 = _sample_chunks()
    writer.process_start(chunk1)
    writer.process_chunk(chunk2)
    writer.process_end()

    lines = [
        json.loads(line)
        for line in out_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 4
    assert [row["id"] for row in lines] == [1, 2, 3, 4]
    assert all(set(row.keys()) == {"id", "score"} for row in lines)


def test_parquet_writer_from_config_and_disk_output(tmp_path: Path):
    out_file = tmp_path / "out.parquet"
    ini = tmp_path / "parquet.ini"
    ini.write_text(
        "[core/writer/parquet]\n"
        "compression = snappy\n",
        encoding="utf-8",
    )
    cfg = Config(str(ini))
    writer = init_registered_module(
        "core/writer/parquet", cfg, registered_writer, output_file=str(out_file)
    )
    assert isinstance(writer, GeneralParquetWriter)

    chunk1, chunk2 = _sample_chunks()
    writer.process_start(chunk1)
    writer.process_chunk(chunk2)
    writer.process_end()

    table = pq.read_table(str(out_file))
    df = table.to_pandas()
    assert len(df) == 4
    assert df["id"].tolist() == [1, 2, 3, 4]
    assert df["text"].tolist() == ["alpha", "beta", "gamma", "delta"]
