"""The full-tuned joint_marker_pooling.v1 head and the original joint input budget."""

import hashlib
import json
import unicodedata
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

MARKERS = ["<query>", "<candidate>", "<none>"]


def normalize(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", value or "").casefold().split())


def product_text(name: str, unit: str | None = None) -> str:
    return f'Name: {normalize(name)} | Unit: {normalize(unit) or "[missing]"}'


def joint_input(tokenizer, query: str, candidates: list[str], max_length: int):
    if len(candidates) != 5 or max_length < 27:
        raise ValueError("Joint input requires five candidates and at least 27 tokens")
    budget = (max_length - 15) // 6
    marker_ids = tokenizer.convert_tokens_to_ids(MARKERS)
    if tokenizer.unk_token_id in marker_ids or len(set(marker_ids)) != 3:
        raise ValueError("Missing joint markers")
    ids = [tokenizer.bos_token_id, marker_ids[0]]
    ids += tokenizer.encode(query, add_special_tokens=False)[:budget]
    ids += [tokenizer.eos_token_id]
    positions = []
    for candidate in candidates:
        positions.append(len(ids))
        ids += [marker_ids[1]]
        ids += tokenizer.encode(candidate, add_special_tokens=False)[:budget]
        ids += [tokenizer.eos_token_id]
    positions.append(len(ids))
    ids += [marker_ids[2], tokenizer.eos_token_id]
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}, positions


class Matcher(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Dropout(0.1), nn.Linear(hidden, 1),
        )
        # Present in the training class for its other tasks; NOT the joint NONE score.
        self.none_logit = nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, input_ids, attention_mask, candidate_positions):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        markers = hidden[
            torch.arange(len(hidden), device=hidden.device)[:, None], candidate_positions
        ]
        return self.head(markers).squeeze(-1)


def verify_bundle(directory: Path) -> dict:
    manifest = json.loads((directory / "model-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("architecture") != "joint_marker_pooling.v1":
        raise ValueError("Unsupported checkpoint architecture")
    required = {
        "config.json", "matcher.json", "matcher.pt", "teacher.json",
        "tokenizer.json", "tokenizer_config.json",
    }
    if set(manifest.get("files", {})) != required:
        raise ValueError("Incomplete checkpoint manifest")
    for name, expected in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Checkpoint size mismatch: {name}")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    metadata = json.loads((directory / "matcher.json").read_text(encoding="utf-8"))
    if (metadata.get("architecture") != manifest["architecture"]
            or metadata.get("task") != "joint" or metadata.get("tuning_mode") != "full"
            or metadata.get("joint_max_length") != manifest.get("joint_max_length")):
        raise ValueError("Checkpoint metadata differs from manifest")
    return manifest


def load_model(directory: Path, device: str = "cpu"):
    manifest = verify_bundle(directory)
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    encoder = AutoModel.from_config(config, attn_implementation="eager")
    model = Matcher(encoder)
    model.load_state_dict(torch.load(
        directory / "matcher.pt", map_location="cpu", weights_only=True,
    ), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.convert_tokens_to_ids(MARKERS) != [256000, 256001, 256002]:
        raise ValueError("Checkpoint tokenizer marker mismatch")
    return model.to(device).eval(), tokenizer, manifest
