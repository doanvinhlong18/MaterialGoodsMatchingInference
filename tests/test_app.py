import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from joint_matcher.app import PROJECT_ROOT, Settings, create_app


def payload():
    return {"groups": [{"query_id": "q1", "query": {"name": "fabricated query"},
                        "candidates": [{"id": str(i), "name": f"fabricated item {i}"}
                                       for i in range(5)]}]}


class FakeEngine:
    manifest: ClassVar = {"model_id": "fixture", "files": {"matcher.pt": {"sha256": "fixture-sha"}}}

    def warmup(self):
        pass

    def predict(self, groups, deadline):
        logits = [5, 0, 0, 0, 0, -1]
        denominator = sum(math.exp(value) for value in logits)
        return [{"query_id": group.query_id, "candidate_ids": [c.id for c in group.candidates],
                 "model_id": "fixture", "checkpoint_sha256": "fixture-sha", "logits": logits,
                 "probabilities": [math.exp(value) / denominator for value in logits],
                 "raw_decision": "SELECT", "selected_index": 0, "failure_reason": None}
                for group in groups]


def test_default_model_is_owned_by_the_python_project():
    assert Settings.environment().model_directory == PROJECT_ROOT / "models" / "mmbert_joint_full"


def test_health_and_batch_contract():
    with TestClient(create_app(engine_factory=FakeEngine)) as client:
        assert client.get("/health/ready").json()["model_id"] == "fixture"
        response = client.post("/v1/joint-match", json=payload())
        assert response.status_code == 200
        result = response.json()["results"][0]
        assert result["candidate_ids"] == [str(i) for i in range(5)]
        assert len(result["logits"]) == 6
        assert sum(result["probabilities"]) == pytest.approx(1)


def test_logs_show_model_ready_and_inference_without_product_text(caplog):
    with TestClient(create_app(engine_factory=FakeEngine)) as client:
        assert client.post("/v1/joint-match", json=payload()).status_code == 200
    events = [json.loads(record.message) for record in caplog.records
              if record.name == "joint_matcher"]
    assert [event["stage"] for event in events] == [
        "model_loading", "model_loaded", "model_ready", "joint_request", "joint",
    ]
    assert events[-1]["groups"] == 1
    assert events[-1]["selected"] == 1
    assert events[-1]["none"] == 0
    assert "fabricated" not in json.dumps(events)


@pytest.mark.parametrize("change", ["short", "duplicate", "duplicate_query", "extra"])
def test_invalid_request_never_echoes_product_text(change):
    body = payload()
    group = body["groups"][0]
    if change == "short":
        group["candidates"].pop()
    elif change == "duplicate":
        group["candidates"][1]["id"] = group["candidates"][0]["id"]
    elif change == "duplicate_query":
        body["groups"].append(group.copy())
    else:
        group["unexpected"] = "fabricated private text"
    with TestClient(create_app(engine_factory=FakeEngine)) as client:
        response = client.post("/v1/joint-match", json=body)
        assert response.status_code == 422
        assert "fabricated" not in response.text


@pytest.mark.parametrize("deadline", ["nan", "inf", "-1", "0", "invalid"])
def test_bad_deadline_is_rejected(deadline):
    with TestClient(create_app(engine_factory=FakeEngine)) as client:
        response = client.post("/v1/joint-match", json=payload(),
                               headers={"x-request-timeout-ms": deadline})
        assert response.status_code == 400


def test_timed_out_request_does_not_allow_concurrent_model_execution():
    class BlockingEngine(FakeEngine):
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()
            self.active = 0
            self.maximum_active = 0

        def predict(self, groups, deadline):
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            self.started.set()
            self.release.wait(3)
            self.active -= 1
            return super().predict(groups, deadline)

    engine = BlockingEngine()
    with TestClient(create_app(engine_factory=lambda: engine)) as client, ThreadPoolExecutor() as executor:
        first = executor.submit(client.post, "/v1/joint-match", json=payload(),
                                headers={"x-request-timeout-ms": "30"})
        assert engine.started.wait(2)
        assert first.result(timeout=2).status_code == 504
        timer = threading.Timer(0.05, engine.release.set)
        timer.start()
        try:
            assert client.post("/v1/joint-match", json=payload()).status_code == 200
        finally:
            engine.release.set()
            timer.join()
        assert engine.maximum_active == 1
