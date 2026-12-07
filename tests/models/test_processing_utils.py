# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import torch
from PIL import Image

from unitorch.models.processing_utils import (
    HfImageClassificationProcessor,
    HfLlmProcessor,
    HfTextClassificationProcessor,
    HfTextGenerationProcessor,
)


class _DummyTokenizer:
    """Minimal offline whitespace tokenizer matching PreTrainedTokenizer methods."""

    def __init__(self) -> None:
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.cls_token = "<cls>"
        self.sep_token = "<sep>"
        self.mask_token = "<mask>"
        self.unk_token = "<unk>"
        self._vocab = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<cls>": 3,
            "<sep>": 4,
            "<mask>": 5,
            "<unk>": 6,
            "hello": 7,
            "world": 8,
            "foo": 9,
            "bar": 10,
            "baz": 11,
            "qux": 12,
            "user": 13,
            "assistant": 14,
        }
        self._id_to_token = {v: k for k, v in self._vocab.items()}
        self.pad_token_id = self._vocab[self.pad_token]
        self._special_ids = {0, 1, 2, 3, 4, 5}

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._vocab)

    def tokenize(self, text: str) -> List[str]:
        return [tok for tok in text.strip().split() if tok]

    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        return [self._vocab.get(t, self._vocab[self.unk_token]) for t in tokens]

    def batch_decode(
        self, sequences: torch.Tensor, skip_special_tokens: bool = True
    ) -> List[str]:
        results = []
        for row in sequences.tolist():
            toks = []
            for tid in row:
                if skip_special_tokens and tid in self._special_ids:
                    continue
                toks.append(self._id_to_token.get(tid, self.unk_token))
            results.append(" ".join(toks))
        return results

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        parts = [f"{m['role']} {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("assistant")
        return " ".join(parts)


class _DummyVisionProcessor:
    def preprocess(self, image: Image.Image, return_tensors: str = "pt"):
        w, h = image.size
        tensor = torch.zeros((1, 3, h, w), dtype=torch.float32)
        return SimpleNamespace(pixel_values=tensor)


def test_hf_text_generation_processor():
    tok = _DummyTokenizer()
    proc = HfTextGenerationProcessor(tok, max_seq_length=8, max_gen_seq_length=6)

    inp = proc.generation_inputs("hello world")
    assert inp.input_ids.shape == (8,)
    assert inp.attention_mask.shape == (8,)
    assert inp.input_ids[0].item() == tok._vocab["<bos>"]
    assert inp.attention_mask.sum().item() == 4  # <bos>, hello, world, <eos>

    lbl = proc.generation_labels("foo bar")
    assert lbl.input_ids.shape == (6,)
    assert lbl.attention_mask.shape == (6,)
    assert lbl.input_ids[0].item() == tok._vocab["foo"]

    pair = proc.generation("hello world", "foo bar")
    assert pair.input_ids.shape == (8,)
    assert pair.input_ids_pair.shape == (6,)
    assert pair.input_ids_label.shape == (6,)

    # Detokenize 2D
    seqs_2d = torch.tensor([[1, 7, 8, 2, 0], [1, 9, 10, 2, 0]])
    assert proc.detokenize(seqs_2d, skip_special_tokens=True) == [
        "hello world",
        "foo bar",
    ]

    # Detokenize 3D (batch=2, num_return_sequences=2, seq_len=4)
    seqs_3d = torch.tensor(
        [
            [[1, 7, 2, 0], [1, 8, 2, 0]],
            [[1, 9, 2, 0], [1, 10, 2, 0]],
        ]
    )
    assert proc.detokenize(seqs_3d, skip_special_tokens=True) == [
        ["hello", "world"],
        ["foo", "bar"],
    ]

    # Invalid dim raises ValueError
    with pytest.raises(ValueError):
        proc.detokenize(torch.tensor([1, 7, 8]))


def test_hf_llm_processor():
    tok = _DummyTokenizer()
    proc = HfLlmProcessor(tok, max_seq_length=8, max_gen_seq_length=6)

    cls_single = proc.classification("hello world")
    assert cls_single.input_ids.shape == (8,)
    assert cls_single.attention_mask.tolist() == [0, 0, 0, 0, 0, 0, 1, 1]

    cls_pair = proc.classification("hello world", text_pair="foo bar")
    assert cls_pair.input_ids.shape == (8,)
    assert cls_pair.attention_mask.sum().item() == 4

    gen_in = proc.generation_inputs("hello world")
    assert gen_in.input_ids.shape == (8,)
    assert gen_in.attention_mask.tolist() == [0, 0, 0, 0, 0, 1, 1, 1]

    gen_lbl = proc.generation_labels("foo bar")
    assert gen_lbl.input_ids.shape == (6,)
    assert gen_lbl.attention_mask.tolist() == [1, 1, 1, 0, 0, 0]

    gen_full = proc.generation("hello world", "foo bar")
    assert gen_full.input_ids.shape == (14,)
    assert gen_full.attention_mask.shape == (14,)
    assert gen_full.input_ids_label.shape == (14,)
    assert gen_full.attention_mask_label.shape == (14,)

    rendered = proc.chat_template([{"role": "user", "content": "hello"}])
    assert "user hello" in rendered

    decoded = proc.detokenize(torch.tensor([[1, 7, 8, 2]]))
    assert decoded == ["hello world"]


def test_hf_text_classification_processor():
    tok = _DummyTokenizer()
    proc = HfTextClassificationProcessor(tok, max_seq_length=10)

    single = proc.classification("hello world")
    assert single.input_ids.shape == (10,)
    assert single.token_type_ids.shape == (10,)
    assert single.attention_mask.shape == (10,)
    assert single.position_ids.shape == (10,)
    assert single.input_ids[0].item() == tok._vocab["<cls>"]
    assert single.attention_mask.sum().item() == 4

    pair = proc.classification("hello world", text_pair="foo bar")
    assert pair.input_ids.shape == (10,)
    assert pair.attention_mask.sum().item() == 7  # <cls> hello world <sep> foo bar <sep>
    assert pair.token_type_ids[0].item() == 0
    assert pair.token_type_ids[4].item() == 1


def test_hf_image_classification_processor(tmp_path):
    proc = HfImageClassificationProcessor(_DummyVisionProcessor())
    img = Image.new("RGB", (16, 12), color=(10, 20, 30))

    out_pil = proc.classification(img)
    assert out_pil.pixel_values.shape == (3, 12, 16)

    img_path = tmp_path / "tiny.png"
    img.save(str(img_path))
    out_path = proc.classification(str(img_path))
    assert out_path.pixel_values.shape == (3, 12, 16)
