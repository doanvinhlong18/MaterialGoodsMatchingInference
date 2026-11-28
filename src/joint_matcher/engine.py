import time
from pathlib import Path

import torch

from .contract import Group
from .model import joint_input, load_model, product_text


class Engine:
    def __init__(self, directory: Path, threads: int = 6, batch_size: int = 2):
        torch.set_num_threads(threads)
        self.model, self.tokenizer, self.manifest = load_model(directory)
        self.batch_size = batch_size

    def predict(self, groups: list[Group], deadline: float) -> list[dict]:
        results = []
        for start in range(0, len(groups), self.batch_size):
            chunk = groups[start:start + self.batch_size]
            if time.monotonic() >= deadline:
                results.extend(self.failure(group, "deadline_exceeded") for group in chunk)
                continue
            features, positions = [], []
            for group in chunk:
                feature, position = joint_input(
                    self.tokenizer, product_text(group.query.name, group.query.unit),
                    [product_text(candidate.name, candidate.unit) for candidate in group.candidates],
                    self.manifest["joint_max_length"],
                )
                features.append(feature)
                positions.append(position)
            encoded = self.tokenizer.pad(features, padding=True, return_tensors="pt")
            encoded["candidate_positions"] = torch.tensor(positions)
            with torch.inference_mode():
                logits = self.model(**encoded).float()
                if logits.shape != (len(chunk), 6) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid model output")
                probabilities = logits.softmax(-1)
            for group, scores, probs in zip(chunk, logits.tolist(), probabilities.tolist()):
                winner = max(range(6), key=probs.__getitem__)
                results.append({
                    **self.identity(group), "logits": scores, "probabilities": probs,
                    "raw_decision": "NONE" if winner == 5 else "SELECT",
                    "selected_index": None if winner == 5 else winner, "failure_reason": None,
                })
        return results

    def identity(self, group):
        return {
            "query_id": group.query_id,
            "candidate_ids": [candidate.id for candidate in group.candidates],
            "model_id": self.manifest["model_id"],
            "checkpoint_sha256": self.manifest["files"]["matcher.pt"]["sha256"],
        }

    def failure(self, group, reason):
        return {**self.identity(group), "failure_reason": reason}

    def warmup(self):
        group = Group.model_validate({
            "query_id": "warmup", "query": {"name": "fabricated item"},
            "candidates": [{"id": str(i), "name": f"fabricated item {i}"} for i in range(5)],
        })
        self.predict([group], time.monotonic() + 120)
