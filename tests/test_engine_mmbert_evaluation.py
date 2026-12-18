import csv
import importlib.util
import json
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "engine_evaluation", Path(__file__).parents[1] / "scripts/evaluate_engine_mmbert.py"
)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def source(target, query_id="fixture", suite="test500"):
    return {
        "query_id": query_id,
        "suite": suite,
        "query": {"name": "product query", "unit": "cái"},
        "target": target,
        "candidates": [{"id": str(i), "name": f"product {i}", "unit": "cái"} for i in range(5)],
    }


def candidates(*ids):
    return [
        {"id": evaluation.canonical_id(str(i)), "name": f"product {i}", "unit": "cái"} for i in ids
    ]


def model_result(group, pool, index):
    logits = [-10.0] * 6
    logits[index] = 10.0
    weights = [math.exp(x - max(logits)) for x in logits]
    return {
        "query_id": group["query_id"],
        "candidate_ids": [c["id"] for c in pool],
        "model_id": evaluation.MODEL_ID,
        "checkpoint_sha256": evaluation.CHECKPOINT,
        "logits": logits,
        "probabilities": [x / sum(weights) for x in weights],
        "raw_decision": "NONE" if index == 5 else "SELECT",
        "selected_index": None if index == 5 else index,
    }


def prediction(group, pool, index):
    called = len(pool) == 5
    result = {
        "query_id": group["query_id"],
        "suite": group["suite"],
        "candidate_ids": [c["id"] for c in pool],
        "baseline": 0 if pool else 5,
        "mmbert": index,
        "model_called": called,
    }
    if called:
        result["model_result"] = model_result(group, pool, index)
    return result


def compared(target, pool, index):
    group = source(target)
    return evaluation.comparison_row(group, pool, prediction(group, pool, index))


def summary(rows):
    return evaluation.summarize(rows, {"summary": {"benchmarkValid": True}}, {}, True)


@pytest.mark.parametrize("index,correct,wrong,none", [(2, 1, 0, 0), (3, 0, 1, 0), (5, 0, 0, 1)])
def test_select_is_scored_by_original_id(index, correct, wrong, none):
    row = compared(2, candidates(0, 1, 2, 3, 4), index)
    metrics = summary([row])["suites"]["test500"]["primary_select"]["mmbert"]
    assert metrics["correct"] == correct
    assert metrics["wrong_selected"] == wrong
    assert metrics["returned_none"] == none
    assert metrics["accuracy_pct"] == correct * 100
    assert row["source_target"] == 2


def test_none_after_retrieval_miss_is_an_end_to_end_error():
    row = compared(2, candidates(0, 1, 3, 4, 9), 5)
    assert row["gold_id"] == evaluation.canonical_id("2")
    assert row["source_label"] == "SELECT" and row["source_target"] == 2
    assert row["gold_shortlist_index"] is None and row["gold_in_top5"] is False
    assert row["mmbert_correct"] is False
    assert row["mmbert_error_reason"] == "retrieval_miss"
    result = summary([row])["suites"]["test500"]
    assert result["primary_select"]["mmbert"]["accuracy_pct"] == 0
    assert result["retrieval"]["retrieval_misses"] == 1


def test_candidate_permutation_uses_ids_not_original_positions():
    row = compared(2, candidates(4, 2, 1, 0, 3), 1)
    assert row["gold_shortlist_index"] == 1
    assert row["mmbert_selected_id"] == evaluation.canonical_id("2")
    assert row["mmbert_correct"] is True


def test_unknown_none_is_retained_but_not_scored_for_either_branch():
    row = compared(5, candidates(0, 1, 2, 3, 9), 5)
    assert row["baseline_correct"] is None and row["mmbert_correct"] is None
    result = summary([row])
    suite = result["suites"]["test500"]
    assert suite["primary_select"]["mmbert"]["groups"] == 0
    assert suite["verified_shortlist_none"]["mmbert"]["groups"] == 0
    assert result["processed_groups"] == 1 and result["scored_groups"] == 0
    assert result["unscored_groups"] == 1 and result["full_test_label_coverage"] is False
    with pytest.raises(ValueError, match="Unjudged"):
        evaluation.measure([row], "mmbert")


def test_known_negative_labels_follow_ids_not_positions():
    row = compared(5, candidates(4, 3, 2, 1, 0), 5)
    result = summary([row])["suites"]["test500"]["verified_shortlist_none"]
    assert result["mmbert"]["correct"] == 1
    assert result["baseline"]["wrong_selected"] == 1
    assert result["mmbert"]["precision_select_pct"] is None


@pytest.mark.parametrize("pool,index", [(candidates(0, 1), 0), ([], 5)])
def test_under_five_keeps_baseline_and_records_no_call(pool, index):
    row = compared(2, pool, index)
    assert row["model_called"] is False
    assert row["model_skip_reason"] == "shortlist_under_five"
    assert row["mmbert_selected_id"] == row["baseline_selected_id"]
    assert row["mmbert_correct"] is False


def test_missing_shortlist_does_not_accept_a_claimed_model_call():
    group, pool = source(2), candidates(0, 1)
    raw = prediction(group, pool, 0)
    raw["model_called"] = True
    with pytest.raises(ValueError, match="routing"):
        evaluation.comparison_row(group, pool, raw)


def test_repaired_and_damaged_are_paired_on_source_select_only():
    rows = [
        compared(2, candidates(0, 1, 2, 3, 4), 2),
        compared(0, candidates(0, 1, 2, 3, 4), 5),
        compared(5, candidates(0, 1, 2, 3, 4), 5),
    ]
    changes = summary(rows)["suites"]["test500"]["paired_select_changes"]
    assert changes == {
        "repaired": 1,
        "damaged": 1,
        "both_correct": 0,
        "both_wrong": 0,
        "net_correct_change": 0,
        "accuracy_delta_pct": 0,
    }


def test_duplicate_candidate_ids_fail():
    with pytest.raises(ValueError, match="distinct"):
        evaluation.label_group(source(1), candidates(0, 1, 1, 3, 4))


@pytest.mark.parametrize(
    "field,value",
    [
        ("checkpoint_sha256", "different"),
        ("model_id", "different"),
        ("query_id", "different"),
        ("candidate_ids", ["different"] * 5),
    ],
)
def test_response_identity_mismatch_fails(field, value):
    group, pool = source(2), candidates(0, 1, 2, 3, 4)
    raw = prediction(group, pool, 2)
    raw["model_result"][field] = value
    with pytest.raises(ValueError, match="identity/order"):
        evaluation.comparison_row(group, pool, raw)


def test_non_finite_model_outputs_fail():
    group, pool = source(2), candidates(0, 1, 2, 3, 4)
    raw = prediction(group, pool, 2)
    raw["model_result"]["logits"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        evaluation.comparison_row(group, pool, raw)


def test_stored_prediction_cannot_override_logits():
    group, pool = source(2), candidates(0, 1, 2, 3, 4)
    raw = prediction(group, pool, 2)
    raw["mmbert"] = 3
    with pytest.raises(ValueError, match="validated model result"):
        evaluation.comparison_row(group, pool, raw)


@pytest.fixture
def cached_run(tmp_path):
    run = tmp_path / "source"
    run.mkdir()
    groups = [source(2, "select"), source(5, "none", "hard240")]
    pools = [candidates(0, 1, 3, 4, 5), candidates(4, 3, 2, 1, 0)]
    catalog = [
        {
            "id": evaluation.canonical_id(str(i)),
            "sourceCanonicalId": str(i),
            "materialGoodsName": f"product {i}",
            "unitName": "cái",
        }
        for i in range(6)
    ]
    evaluation.write(run / "catalog.json", catalog)
    evaluation.write(run / "source-groups.json", groups)
    evaluation.write(
        run / "queries.json",
        [{"queryId": g["query_id"], "rawDescription": g["query"]["name"]} for g in groups],
    )
    evaluation.write(run / "aliases.json", [])
    evaluation.write(
        run / "engine-shortlists.json",
        {
            "summary": {
                "complete": True,
                "benchmarkValid": True,
                "attributesEnabled": True,
                "rerankerEnabled": False,
                "embeddingProvider": "local-onnx",
                "embeddingModelId": "intfloat/multilingual-e5-small@919cfbe11fbf4f1b9bb321007c46c14feaf84227",
                "rrfK": 60,
                "attributeHardPenalty": 0.3,
                "queryUnitPolicy": "name-only, matching current Engine query API",
                "catalogSize": 6,
                "queryCount": 2,
            },
            "rows": [{"queryId": g["query_id"], "candidates": p} for g, p in zip(groups, pools)],
        },
    )
    protocol = {
        **evaluation.scoring_policy(),
        "schema": "engine-mmbert-paired.v1",
        "model_id": evaluation.MODEL_ID,
        "checkpoint_sha256": evaluation.CHECKPOINT,
        "query_count": 2,
        "catalog_count": 6,
        "source_hashes": {"runner": "legacy"},
        "input_hashes": {name: evaluation.digest(run / name) for name in evaluation.INPUT_FILES},
    }
    evaluation.write(run / "protocol.json", protocol)
    evaluation.write(
        run / "scoring-identity.json",
        {
            "capture_sha256": evaluation.digest(run / "engine-shortlists.json"),
            "protocol_sha256": evaluation.digest(run / "protocol.json"),
            "service": {
                "status": "READY",
                "model_id": evaluation.MODEL_ID,
                "checkpoint_sha256": evaluation.CHECKPOINT,
            },
        },
    )
    predictions = []
    for group, pool in zip(groups, pools):
        raw = prediction(group, pool, 5)
        raw["target"] = 5  # Legacy retrieval miss was relabeled as NONE.
        predictions.append(raw)
    (run / "predictions.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8"
    )
    return run


def test_rescore_is_offline_immutable_and_rebuilds_original_correctness(
    cached_run, tmp_path, monkeypatch
):
    def no_network(*_args, **_kwargs):
        pytest.fail("Offline rescore must not call inference")

    monkeypatch.setattr(evaluation, "http", no_network)
    snapshots = {p.name: p.read_bytes() for p in cached_run.iterdir()}
    output = tmp_path / "rescored"
    result = evaluation.rescore(cached_run, output)
    assert {p.name: p.read_bytes() for p in cached_run.iterdir()} == snapshots
    assert result["schema"] == evaluation.SCHEMA
    assert result["suites"]["test500"]["primary_select"]["mmbert"]["correct"] == 0
    assert result["test_counts"] == {
        "processed": 2,
        "primary_select": 1,
        "verified_shortlist_none": 1,
        "unscored": 0,
    }
    saved = [
        json.loads(line)
        for line in (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert saved[0]["source_target"] == 2 and "target" not in saved[0]
    assert saved[0]["mmbert_correct"] is False
    with (output / "test-query-comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    with pytest.raises(FileExistsError):
        evaluation.rescore(cached_run, output)


@pytest.mark.parametrize("name", ["catalog.json", "source-groups.json", "queries.json"])
def test_rescore_rejects_changed_input_checksum(cached_run, tmp_path, name):
    with (cached_run / name).open("a", encoding="utf-8") as stream:
        stream.write(" ")
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Prepared input"):
        evaluation.rescore(cached_run, output)
    assert not output.exists()


def test_rescore_rejects_capture_checksum_change(cached_run, tmp_path):
    with (cached_run / "engine-shortlists.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        evaluation.rescore(cached_run, tmp_path / "rejected")


def test_rescore_rejects_incomplete_prediction_log(cached_run, tmp_path):
    path = cached_run / "predictions.jsonl"
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cover all"):
        evaluation.rescore(cached_run, tmp_path / "rejected")


def test_score_resume_calls_every_eligible_group_and_keeps_name_only_input(
    cached_run, tmp_path, monkeypatch
):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    for name in (*evaluation.INPUT_FILES, "engine-shortlists.json"):
        (fresh / name).write_bytes((cached_run / name).read_bytes())
    capture = evaluation.read(fresh / "engine-shortlists.json")
    capture["rows"][0]["candidates"][0]["exact"] = True
    evaluation.write(fresh / "engine-shortlists.json", capture)
    protocol = evaluation.read(cached_run / "protocol.json")
    protocol.update(evaluation.scoring_policy())
    protocol["source_hashes"]["runner"] = evaluation.digest(Path(evaluation.__file__))
    evaluation.write(fresh / "protocol.json", protocol)
    requests = []
    interrupted = False

    def fake_http(_endpoint, route, payload=None):
        nonlocal interrupted
        if route == "/health/ready":
            return {
                "status": "READY",
                "model_id": evaluation.MODEL_ID,
                "checkpoint_sha256": evaluation.CHECKPOINT,
            }
        group = payload["groups"][0]
        assert group["query"] == {"name": "product query", "unit": None}
        assert len(group["candidates"]) == 5
        assert all(c["unit"] == "cái" for c in group["candidates"])
        requests.append(group["query_id"])
        if group["query_id"] == "none" and not interrupted:
            interrupted = True
            raise RuntimeError("simulated interrupted inference")
        return {
            "schema_version": "joint-match.v1",
            "results": [model_result(group, group["candidates"], 5)],
        }

    monkeypatch.setattr(evaluation, "http", fake_http)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluation.score(fresh, "http://localhost:8095")
    evaluation.score(fresh, "http://localhost:8095", resume=True)
    assert requests == ["select", "none", "none"]  # Completed query is not called twice.
    result = evaluation.read(fresh / "summary.json")
    assert result["complete"] is True and result["mmbert_calls"] == 2
    assert result["suites"]["test500"]["primary_select"]["mmbert"]["correct"] == 0


def test_v2_rescore_checks_saved_prediction_checksum(cached_run, tmp_path):
    output = tmp_path / "v2"
    evaluation.rescore(cached_run, output)
    with (output / "predictions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="artifact checksum"):
        evaluation.rescore(output, tmp_path / "rejected")
