"""Check label/ID preservation and auto-fill risk, without loading any model."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_track1.py"
spec = importlib.util.spec_from_file_location("track1", SCRIPT)
track1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(track1)


def source(target=5):
    return {
        "group_id": "group-1",
        "query_text": "Name: bolt | Unit: piece",
        "candidate_texts": [f"Name: item {i} | Unit: [missing]" for i in range(5)],
        "canonical_ids": [f"c{i}" for i in range(5)],
        "target": target,
        "selection_mode": "hard",
        "label_source": "fixture",
        "query_ids": ["q1"],
        "company_ids": ["company1"],
        "pair_keys": ["p1"],
    }


def record(scores, probabilities=None):
    order = sorted(range(5), key=lambda i: (-scores[i], i))
    return {
        "scores": scores,
        "order": order,
        "elapsed_ms": 1.0,
        **({"probabilities": probabilities} if probabilities is not None else {}),
    }


def test_converter_preserves_none_units_and_candidate_order():
    row = track1.convert_row(source())
    assert row["target"] == 5
    assert row["query"]["unit"] == "piece"
    assert [c["id"] for c in row["candidates"]] == [f"c{i}" for i in range(5)]
    assert all(c["unit"] is None for c in row["candidates"])


@pytest.mark.parametrize("target", [-1, 6, True])
def test_converter_rejects_invalid_labels(target):
    with pytest.raises(ValueError, match="label"):
        track1.convert_row(source(target))


def test_converter_rejects_duplicate_candidates():
    row = source()
    row["canonical_ids"][4] = "c0"
    with pytest.raises(ValueError, match="distinct"):
        track1.convert_row(row)


def joint_response(row):
    import numpy as np

    logits = [0, 0, 0, 0, 0, 2]
    probs = np.exp(logits) / np.exp(logits).sum()
    return {
        "schema_version": "joint-match.v1",
        "results": [
            {
                "query_id": row["query_id"],
                "candidate_ids": [c["id"] for c in row["candidates"]],
                "checkpoint_sha256": track1.CHECKPOINT_SHA,
                "logits": logits,
                "probabilities": probs.tolist(),
                "raw_decision": "NONE",
                "selected_index": None,
                "failure_reason": None,
            }
        ],
    }


def test_joint_none_is_sixth_class_and_response_ids_must_match():
    row = track1.convert_row(source())
    response = joint_response(row)
    assert track1.validate_joint(response, row)["selected_index"] is None
    response["results"][0]["candidate_ids"].reverse()
    with pytest.raises(ValueError, match="identity"):
        track1.validate_joint(response, row)


def test_joint_rejects_silent_fallback_or_invalid_softmax():
    row = track1.convert_row(source())
    response = joint_response(row)
    response["results"][0]["failure_reason"] = "deadline_exceeded"
    with pytest.raises(ValueError, match="failure"):
        track1.validate_joint(response, row)
    response = joint_response(row)
    response["results"][0]["probabilities"] = [0.1] * 6
    with pytest.raises(ValueError, match="probabilities"):
        track1.validate_joint(response, row)


def test_reranker_uses_explicit_indices_instead_of_response_order():
    response = [{"index": i, "score": i / 10} for i in (4, 2, 0, 3, 1)]
    assert track1.validate_rerank(response) == [0, 0.1, 0.2, 0.3, 0.4]
    response[0]["index"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        track1.validate_rerank(response)


def test_wrong_fill_risk_is_not_divided_by_all_queries():
    rows = [track1.convert_row(source(t)) for t in (0, 5, 5)]
    records = [record([0.9, 0, 0, 0, 0]), record([0.8, 0, 0, 0, 0]), record([0.1, 0, 0, 0, 0])]
    result = track1.metrics(rows, records, {"raw": True, "none_threshold": 0.5}, bootstrap=0)
    assert result["wrong_auto_fill_per_query"] == pytest.approx(1 / 3)
    assert result["auto_fill_risk"] == 0.5
    assert result["coverage"] == pytest.approx(2 / 3)


def test_correct_none_is_not_counted_as_automated_fill():
    row = track1.convert_row(source())
    response = joint_response(row)["results"][0]
    r = record(response["logits"][:5], response["probabilities"])
    m = track1.metrics([row], [r], {"raw": True, "none_threshold": None}, bootstrap=0)
    assert m["decision_accuracy"] == 1
    assert m["coverage"] == 0
    assert m["auto_fill_risk"] is None


def test_precision_policy_does_not_break_score_ties_using_labels():
    rows = [track1.convert_row(source(t)) for t in (0, 1, 5)]
    records = [record([0.9, 0, 0, 0, 0]), record([0.9, 0, 0, 0, 0]), record([0.1, 0, 0, 0, 0])]
    policy = track1.calibrate(rows, records)["precision98"]
    assert policy["accept_threshold"] is None
    assert all(track1.accepted_prediction(r, policy) == 5 for r in records)


def test_candidate_overlap_alone_is_not_marked_label_leakage():
    train = track1.convert_row(source(0))
    other = source(0)
    other.update(
        group_id="other",
        query_text="Name: completely different | Unit: box",
        query_ids=["q2"],
        pair_keys=["p2"],
    )
    other["canonical_ids"][4] = "new-id"
    row = track1.convert_row(other)
    assert track1.overlap_flags(row, track1.leakage_index([train])) == []


def test_observed_98_percent_does_not_prove_lower_bound_98():
    assert track1.wilson95(294, 300)[0] < 0.96
    assert track1.wilson95(0, 0) is None


def test_atomic_writer_retries_transient_windows_lock(tmp_path, monkeypatch):
    import json

    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")
    replace = Path.replace
    attempts = []

    def locked_then_available(temporary, destination):
        attempts.append(1)
        if len(attempts) < 3:
            assert json.loads(path.read_text()) == {"old": True}
            raise PermissionError("temporary viewer lock")
        return replace(temporary, destination)

    monkeypatch.setattr(Path, "replace", locked_then_available)
    monkeypatch.setattr(track1.time, "sleep", lambda _: None)
    track1.write_json(path, {"complete": True})
    assert len(attempts) == 3
    assert json.loads(path.read_text()) == {"complete": True}


def test_progress_failure_cannot_abort_inference(tmp_path, monkeypatch):
    def locked(*args, **kwargs):
        raise PermissionError("viewer lock")

    runner = track1.Runner(tmp_path, None, ["with_units"], ["mmbert"])
    monkeypatch.setattr(track1, "write_json", locked)
    monkeypatch.setattr(Path, "write_text", locked)
    runner.checkpoint(stage="inference", completed_groups=410)
    assert runner.status["completed_groups"] == 410
    assert runner.status["status_write_warnings"] == 1


def test_progress_writes_are_throttled_but_phase_changes_are_not(tmp_path, monkeypatch):
    writes = []
    runner = track1.Runner(tmp_path, None, ["with_units"], ["mmbert"])
    monkeypatch.setattr(track1, "write_json", lambda path, value: writes.append(value.copy()))
    monkeypatch.setattr(track1.time, "monotonic", lambda: 100.0)
    runner.checkpoint(stage="inference", completed_groups=410)
    runner.checkpoint(completed_groups=411)
    runner.checkpoint(completed_groups=412)
    assert len(writes) == 1
    runner.checkpoint(stage="complete", complete=True)
    assert len(writes) == 2
    assert writes[1]["completed_groups"] == 412


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows file sharing regression")
def test_real_windows_reader_without_delete_sharing_does_not_kill_progress(tmp_path, monkeypatch):
    import ctypes
    import json
    from ctypes import wintypes

    path = tmp_path / "status.json"
    path.write_text("{}", encoding="utf-8")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x80000000, 1 | 2, None, 3, 0, None)
    assert handle != ctypes.c_void_p(-1).value
    try:
        runner = track1.Runner(tmp_path, None, ["with_units"], ["mmbert"])
        monkeypatch.setattr(track1.time, "sleep", lambda _: None)
        runner.checkpoint(stage="inference", completed_groups=410)
        assert json.loads(path.read_text())["completed_groups"] == 410
        assert runner.status["status_write_warnings"] == 1
    finally:
        kernel.CloseHandle(handle)


def test_frozen_policy_cannot_be_changed_on_resume(tmp_path):
    path = tmp_path / "policy.json"
    policy = {"calibrated_on": "dev", "policies": {"threshold": 0.9}}
    track1.freeze_policy(path, policy)
    before = path.read_bytes(), path.stat().st_mtime_ns
    track1.freeze_policy(path, policy)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    with pytest.raises(ValueError, match="frozen dev policy"):
        track1.freeze_policy(path, {"calibrated_on": "dev", "policies": {"threshold": 0.8}})


def test_io_recovery_requires_identical_models_and_scoring(tmp_path):
    original = tmp_path / "original.py"
    original.write_text(
        SCRIPT.read_text(encoding="utf-8") + "\n# prior IO revision\n", encoding="utf-8"
    )
    old_sha = track1.file_hash(original)
    previous = {"script_sha256": old_sha, "archive_sha256": "fixed", "services": {"model": "v1"}}
    current = {**previous, "script_sha256": track1.file_hash(SCRIPT)}
    assert track1.resume_identity(previous, current, original, old_sha)["scoring_unchanged"]
    with pytest.raises(ValueError, match="source data, model services"):
        track1.resume_identity(
            previous, {**current, "services": {"model": "v2"}}, original, old_sha
        )
    with pytest.raises(ValueError, match="identity differs"):
        track1.resume_identity(previous, current, original, None)
    original.write_text(
        original.read_text(encoding="utf-8")
        + "\ndef calibrate(rows, records, precision=0.98):\n    return {}\n",
        encoding="utf-8",
    )
    changed_sha = track1.file_hash(original)
    with pytest.raises(ValueError, match="scoring or evaluation"):
        track1.resume_identity(
            {**previous, "script_sha256": changed_sha}, current, original, changed_sha
        )
