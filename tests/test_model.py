import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from joint_matcher.model import Matcher, joint_input, product_text, verify_bundle


class Tokenizer:
    bos_token_id = 2
    eos_token_id = 1
    unk_token_id = 3

    def convert_tokens_to_ids(self, tokens):
        return [10, 11, 12]

    def encode(self, text, add_special_tokens=False):
        return [20 + i % 10 for i in range(len(text))]


def test_late_candidates_survive_truncation():
    features, positions = joint_input(Tokenizer(), "q" * 1000, ["c" * 1000] * 5, 492)
    ids = features["input_ids"]
    assert len(ids) == 489
    assert positions == [82, 163, 244, 325, 406, 487]
    assert [ids[position] for position in positions] == [11] * 5 + [12]
    assert features["attention_mask"] == [1] * len(ids)
    assert ids[-1] == Tokenizer.eos_token_id


def test_short_input_keeps_all_candidates_and_none():
    features, positions = joint_input(Tokenizer(), "q", ["c"] * 5, 492)
    assert len(features["input_ids"]) == 21
    assert len(positions) == 6
    with pytest.raises(ValueError):
        joint_input(Tokenizer(), "q", ["c"] * 4, 492)


def test_training_normalization_preserves_diacritics_and_missing_unit():
    assert product_text("  BU\u0301T   BI  ", None) == "Name: bút bi | Unit: [missing]"
    assert product_text("GIẤY A4", "  RAM ") == "Name: giấy a4 | Unit: ram"


def test_joint_head_gathers_six_contextual_positions_per_group():
    class Encoder(nn.Module):
        config = SimpleNamespace(hidden_size=2)

        def forward(self, input_ids, attention_mask):
            values = torch.arange(input_ids.shape[1]).float()[None, :, None]
            return SimpleNamespace(last_hidden_state=values.expand(len(input_ids), -1, 2))

    model = Matcher(Encoder())
    model.head = nn.Linear(2, 1, bias=False)
    model.head.weight.data[:] = torch.tensor([[1.0, 0.0]])
    positions = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 8]])
    actual = model(torch.ones((2, 10), dtype=torch.long), torch.ones((2, 10)), positions)
    assert torch.equal(actual, positions.float())


def test_bundle_verification_detects_tampering(tmp_path):
    files = ["config.json", "matcher.json", "matcher.pt", "teacher.json",
             "tokenizer.json", "tokenizer_config.json"]
    metadata = {"architecture": "joint_marker_pooling.v1", "task": "joint",
                "tuning_mode": "full", "joint_max_length": 492}
    manifest = {"architecture": "joint_marker_pooling.v1", "joint_max_length": 492, "files": {}}
    for name in files:
        content = json.dumps(metadata).encode() if name == "matcher.json" else b"fabricated fixture"
        (tmp_path / name).write_bytes(content)
        manifest["files"][name] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    (tmp_path / "model-manifest.json").write_text(json.dumps(manifest))
    assert verify_bundle(tmp_path)["architecture"] == "joint_marker_pooling.v1"
    (tmp_path / "matcher.pt").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="mismatch"):
        verify_bundle(tmp_path)
