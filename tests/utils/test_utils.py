# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch
from PIL import Image
from torch.multiprocessing import Queue
from torch.utils.data import TensorDataset
from transformers import AddedToken

from unitorch.utils.cache import cached_path, is_remote_url, url_to_filename
from unitorch.utils.decorators import replace, retry
from unitorch.utils.image_utils import (
    image_list_to_tensor,
    make_grid,
    numpy_to_pil,
    resize_shortest_edge,
)
from unitorch.utils.io import (
    GENERATE_FINISHED,
    GenericWriter,
    IOProcess,
    PostProcess,
)
from unitorch.utils.torch_utils import (
    RandomSkipSampler,
    SequentialSkipSampler,
    get_local_rank,
)
from unitorch.utils.video_utils import tensor2vid
from unitorch.utils.weights import (
    get_added_token,
    load_weight,
    read_file,
    read_json_file,
    remap_state_dict_key,
)


# ---------------------------------------------------------------------------
# utils/decorators.py
# ---------------------------------------------------------------------------


def test_retry_succeeds_on_nth_attempt():
    attempts = {"count": 0}

    @retry(times=4, base_delay=0.001, max_delay=0.002, jitter=False)
    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("transient error")
        return "ok"

    assert flaky() == "ok"
    assert attempts["count"] == 3


def test_retry_raises_after_max_attempts():
    attempts = {"count": 0}

    @retry(
        times=3,
        base_delay=0.001,
        max_delay=0.002,
        exceptions=(ValueError,),
        jitter=False,
    )
    def always_fail():
        attempts["count"] += 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        always_fail()
    assert attempts["count"] == 3


def test_replace_decorator_replaces_reference_and_base_class():
    mod_name = "_unitorch_test_replace_dummy_mod"
    dummy_mod = types.ModuleType(mod_name)

    class OriginalTarget:
        def whoami(self):
            return "original"

    class ChildOfTarget(OriginalTarget):
        pass

    dummy_mod.OriginalTarget = OriginalTarget
    dummy_mod.ChildOfTarget = ChildOfTarget
    sys.modules[mod_name] = dummy_mod

    try:
        @replace(OriginalTarget)
        class ReplacementTarget(OriginalTarget):
            def whoami(self):
                return "replaced"

        assert dummy_mod.OriginalTarget is ReplacementTarget
        assert ReplacementTarget in dummy_mod.ChildOfTarget.__bases__
        assert dummy_mod.ChildOfTarget().whoami() == "replaced"
        assert getattr(ReplacementTarget, "__replaced_class__") is OriginalTarget
    finally:
        sys.modules.pop(mod_name, None)


# ---------------------------------------------------------------------------
# utils/image_utils.py
# ---------------------------------------------------------------------------


def test_resize_shortest_edge():
    img = Image.new("RGB", (40, 20), color=(128, 64, 32))
    resized = resize_shortest_edge(img, short_size=[10, 10], max_size=100)
    assert resized.size == (20, 10)

    # max_size cap kicks in when requested short_size exceeds max_size
    capped = resize_shortest_edge(img, short_size=[50, 50], max_size=30)
    assert min(capped.size) == 30


def test_numpy_to_pil_single_and_batch():
    single_rgb = np.full((8, 10, 3), 0.5, dtype=np.float32)
    pil_single = numpy_to_pil(single_rgb)
    assert isinstance(pil_single, Image.Image)
    assert pil_single.size == (10, 8)
    assert pil_single.mode == "RGB"

    single_gray = np.full((8, 10, 1), 0.5, dtype=np.float32)
    pil_gray = numpy_to_pil(single_gray)
    assert isinstance(pil_gray, Image.Image)
    assert pil_gray.mode == "L"

    batch_rgb = np.zeros((3, 6, 8, 3), dtype=np.float32)
    pil_batch = numpy_to_pil(batch_rgb)
    assert isinstance(pil_batch, list) and len(pil_batch) == 3
    assert all(isinstance(im, Image.Image) and im.size == (8, 6) for im in pil_batch)


def test_make_grid():
    imgs = [Image.new("RGB", (8, 6), color=(i * 40, 0, 0)) for i in range(4)]
    grid = make_grid(imgs, rows=2, cols=2)
    assert isinstance(grid, Image.Image)
    assert grid.size == (16, 12)

    with pytest.raises(AssertionError):
        make_grid(imgs[:3], rows=2, cols=2)


def test_image_list_to_tensor():
    img1 = torch.ones(3, 5, 6)
    img2 = torch.full((3, 7, 4), 2.0)
    batched = image_list_to_tensor([img1, img2], size_divisibility=4, pad_value=-1.0)
    # max_size=(3,7,6) rounded up to multiple of 4 -> (4, 8, 8)
    assert batched.shape == (2, 4, 8, 8)
    assert torch.allclose(batched[0, :3, :5, :6], img1)
    assert torch.allclose(batched[1, :3, :7, :4], img2)
    assert batched[0, 0, 7, 7].item() == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# utils/video_utils.py
# ---------------------------------------------------------------------------


def test_tensor2vid():
    # Shape: (batch=2, frames=3, channels=3, height=4, width=5)
    video = torch.linspace(0.0, 1.0, steps=2 * 3 * 3 * 4 * 5).reshape(2, 3, 3, 4, 5)
    frames = tensor2vid(video)
    assert isinstance(frames, list)
    assert len(frames) == 3
    for frame in frames:
        assert isinstance(frame, np.ndarray)
        assert frame.dtype == np.uint8
        assert frame.shape == (4, 2 * 5, 3)


# ---------------------------------------------------------------------------
# utils/io.py
# ---------------------------------------------------------------------------


class _FileLineWriter(GenericWriter):
    def __init__(self, out_path: str):
        self.out_path = out_path
        self._fh = None

    def process_start(self, chunk):
        self._fh = open(self.out_path, "w", encoding="utf-8")
        self._fh.write(f"START:{chunk}\n")
        self._fh.flush()

    def process_chunk(self, chunk):
        self._fh.write(f"CHUNK:{chunk}\n")
        self._fh.flush()

    def process_end(self):
        if self._fh is not None:
            self._fh.write("END\n")
            self._fh.close()


def _double_postprocess(x):
    return f"val={x * 2}"


def test_io_and_postprocess_streaming_end_to_end(tmp_path: Path):
    out_file = tmp_path / "stream.txt"
    data_queue = Queue(maxsize=16)
    msg_queue = Queue(maxsize=16)

    post_proc = PostProcess(_double_postprocess, data_queue, msg_queue)
    io_proc = IOProcess(msg_queue, writer=_FileLineWriter(str(out_file)))

    post_proc.start()
    io_proc.start()

    # Submit out-of-order indices to verify IOProcess reorders them sequentially.
    data_queue.put((2, 30))
    data_queue.put((0, 10))
    data_queue.put((1, 20))
    data_queue.put((-1, GENERATE_FINISHED))

    post_proc.join(timeout=15)
    assert post_proc.exitcode == 0

    msg_queue.put((-1, GENERATE_FINISHED))
    io_proc.join(timeout=15)
    assert io_proc.exitcode == 0

    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "START:val=20",
        "CHUNK:val=40",
        "CHUNK:val=60",
        "END",
    ]


# ---------------------------------------------------------------------------
# utils/torch_utils.py
# ---------------------------------------------------------------------------


def test_sequential_and_random_skip_samplers(monkeypatch):
    ds = TensorDataset(torch.arange(10))

    seq = SequentialSkipSampler(ds, skip_step=3)
    assert list(seq) == [3, 4, 5, 6, 7, 8, 9]
    seq.set_skip_step(7)
    assert list(seq) == [7, 8, 9]

    torch.manual_seed(42)
    rand1 = RandomSkipSampler(ds, skip_step=4)
    out1 = list(rand1)
    assert len(out1) == 6
    assert len(set(out1)) == 6

    torch.manual_seed(42)
    rand2 = RandomSkipSampler(ds, skip_step=4)
    out2 = list(rand2)
    assert out1 == out2

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert get_local_rank() == -1
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert get_local_rank() == 2


# ---------------------------------------------------------------------------
# utils/weights.py
# ---------------------------------------------------------------------------


def test_weights_helpers(tmp_path: Path):
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("line1\nline2\n", encoding="utf-8")
    assert read_file(str(txt_file)) == "line1\nline2\n"
    assert read_file(str(txt_file), lines=True) == ["line1", "line2"]

    json_file = tmp_path / "sample.json"
    json_file.write_text(json.dumps({"a": 1, "b": [2, 3]}), encoding="utf-8")
    assert read_json_file(str(json_file)) == {"a": 1, "b": [2, 3]}

    remapped = remap_state_dict_key(
        "encoder.layer.0.weight",
        prefix_keys={r"^encoder\.": "model."},
        replace_keys={r"layer\.0": "block.0"},
    )
    assert remapped == "model.encoder.block.0.weight"

    bin_path = tmp_path / "weights.bin"
    st_path = tmp_path / "weights.safetensors"
    torch.save({"a.weight": torch.tensor([1.0, 2.0])}, str(bin_path))
    safetensors.torch.save_file({"b.weight": torch.tensor([3.0, 4.0])}, str(st_path))

    loaded_bin = load_weight(
        str(bin_path),
        prefix_keys={r"^a\.": "net."},
        replace_keys={r"weight$": "w"},
    )
    assert "net.a.w" in loaded_bin
    assert torch.allclose(loaded_bin["net.a.w"], torch.tensor([1.0, 2.0]))

    loaded_both = load_weight([str(bin_path), str(st_path)])
    assert set(loaded_both.keys()) == {"a.weight", "b.weight"}
    assert load_weight(None) == {}

    tok_str = get_added_token("<extra>")
    assert isinstance(tok_str, AddedToken)
    assert tok_str.content == "<extra>"

    tok_dict = get_added_token({"content": "<special>", "special": True, "lstrip": True})
    assert isinstance(tok_dict, AddedToken)
    assert tok_dict.content == "<special>"
    assert tok_dict.special is True
    assert tok_dict.lstrip is True

    with pytest.raises(ValueError):
        get_added_token(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# utils/cache.py
# ---------------------------------------------------------------------------


def test_cache_utils_local_and_errors(tmp_path: Path):
    assert is_remote_url("https://example.com/a.bin") is True
    assert is_remote_url("http://example.com/a.bin") is True
    assert is_remote_url(str(tmp_path / "a.bin")) is False

    fn1 = url_to_filename("https://example.com/file.bin")
    fn2 = url_to_filename("https://example.com/file.bin", etag="etag-1")
    assert fn1 != fn2
    assert fn2.startswith(fn1 + ".")

    local_file = tmp_path / "existing.bin"
    local_file.write_bytes(b"hello")
    assert cached_path(str(local_file)) == str(local_file)

    with pytest.raises(EnvironmentError):
        cached_path(str(tmp_path / "does_not_exist.bin"))
