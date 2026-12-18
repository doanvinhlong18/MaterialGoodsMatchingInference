"""Paired evaluation using actual Engine shortlists and explicitly adjudicated labels."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import time
import urllib.request
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

NAMESPACE = uuid.UUID("e16d36ed-7730-4e54-9547-0ede5e2ec89e")
CHECKPOINT = "666a27b3d48bffd3d9fc762b61579c76f818aafa5a13e043025d2790f708978c"
MODEL_ID = "mmbert-joint-full-epoch3"
SUITES = ("dev", "test500", "hard240")
TEST_SUITES = ("test500", "hard240")
SCHEMA = "engine-mmbert-paired.v2"
ROUTING = (
    "All valid five-candidate groups; no entropy/exact fast path; no added acceptance threshold"
)
UNIT_POLICY = (
    "null for mmBERT, matching current name-only Engine query API; candidate units retained"
)
INPUT_FILES = ("catalog.json", "queries.json", "aliases.json", "source-groups.json")


def scoring_policy():
    return {
        "schema": SCHEMA,
        "routing": ROUTING,
        "query_unit_policy": UNIT_POLICY,
        "label_policy": (
            "SELECT retains its original gold ID even when retrieval misses it. "
            "NONE is scored separately only when every retrieved ID is an original negative."
        ),
        "primary_population": "All source SELECT groups, using supplied single-positive reference IDs",
        "primary_metrics": "Correct gold-ID selections / all source SELECT queries",
        "secondary_metrics": "Wrong selections, returned NONE, SELECT precision/rate; verified shortlist NONE separately",
        "unknown_labels": "Unjudged groups keep predictions but never enter correctness denominators; no new labels",
    }


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_id(value):
    return str(uuid.uuid5(NAMESPACE, value))


def prepare(source, output, engine):
    if output.exists():
        raise FileExistsError("Use a new run directory; previous results are immutable")
    manifest = read(source / "dataset/manifest.json")
    groups, queries = [], []
    for suite in SUITES:
        path = source / f"dataset/groups-{suite}.json"
        if digest(path) != manifest["files"][path.name]:
            raise ValueError("Source groups differ from pinned Track 1 data")
        for group in read(path):
            group = dict(group, suite=suite)
            groups.append(group)
            queries.append({"queryId": group["query_id"], "rawDescription": group["query"]["name"]})
    if len({g["query_id"] for g in groups}) != len(groups):
        raise ValueError("Query IDs must be unique across suites")
    catalog = read(source / "dataset/catalog.json")
    if digest(source / "dataset/catalog.json") != manifest["files"]["catalog.json"]:
        raise ValueError("Source catalog checksum differs")
    rows = [
        {
            "id": canonical_id(c["id"]),
            "sourceCanonicalId": c["id"],
            "materialGoodsName": c["name"],
            "materialGoodsCode": "",
            "unitName": c["unit"],
            "active": True,
        }
        for c in sorted(catalog, key=lambda c: c["id"])
    ]
    if len({(c["materialGoodsName"], c["unitName"]) for c in rows}) != len(rows):
        raise ValueError("Duplicate observable catalog entities require adjudication")
    output.mkdir(parents=True)
    write(output / "source-groups.json", groups)
    write(output / "catalog.json", rows)
    write(output / "queries.json", queries)
    write(output / "aliases.json", [])
    protocol = {
        **scoring_policy(),
        "registered_at": datetime.now(UTC).isoformat(),
        "source_run": str(source),
        "source_archive_sha256": manifest["source_archive_sha256"],
        "catalog_count": len(rows),
        "query_count": len(groups),
        "catalog_scope": "Reconstructed union of original dev/test candidates; candidate tenant ownership unavailable",
        "baseline": "Actual Engine BM25 + local E5 vector + RRF + attributes, Top-1 suggestion",
        "treatment": "Identical captured Engine Top-5, mmBERT six-class argmax for every eligible group",
        "calibration": "No fitted parameters; raw Top-1 baseline and six-class argmax treatment fixed before test",
        "label_quality": "Test500 provisional LLM; Hard240 controlled synthetic; no human-production claim",
        "model_id": MODEL_ID,
        "checkpoint_sha256": CHECKPOINT,
        "input_hashes": {
            name: digest(output / name)
            for name in ("catalog.json", "queries.json", "aliases.json", "source-groups.json")
        },
        "source_hashes": {
            "engine_search": digest(
                engine
                / "src/main/java/vn/softdreams/materialmatchingservice/retrieval/es/HybridMaterialSearchService.java"
            ),
            "engine_capture": digest(
                engine
                / "src/test/java/vn/softdreams/materialmatchingservice/benchmark/CatalogRankingBenchmarkTest.java"
            ),
            "runner": digest(Path(__file__)),
        },
    }
    write(output / "protocol.json", protocol)
    print(
        json.dumps(
            {"prepared": str(output), "catalog_count": len(rows), "queries": len(groups)},
            ensure_ascii=False,
        ),
        flush=True,
    )


def label_group(source, candidates):
    ids = [c["id"] for c in candidates]
    if (
        len(set(ids)) != len(ids)
        or len(ids) > 5
        or any(not isinstance(value, str) or not value for value in ids)
    ):
        raise ValueError("Engine shortlist must contain up to five distinct IDs")
    target = source["target"]
    original_ids = [c["id"] for c in source["candidates"]]
    if (
        type(target) is not int
        or target not in range(6)
        or len(original_ids) != 5
        or len(set(original_ids)) != 5
    ):
        raise ValueError("Source requires five distinct candidates and target 0..5")
    if target < 5:
        gold = canonical_id(original_ids[target])
        return {
            "source_label": "SELECT",
            "source_target": target,
            "gold_id": gold,
            "gold_shortlist_index": ids.index(gold) if gold in ids else None,
            "gold_in_top5": gold in ids,
            "label_status": "known_positive_reference",
            "unscored_reason": None,
        }
    original = {canonical_id(c["id"]) for c in source["candidates"]}
    known = set(ids) <= original
    return {
        "source_label": "NONE",
        "source_target": target,
        "gold_id": None,
        "gold_shortlist_index": None,
        "gold_in_top5": None,
        "label_status": "known_negative_shortlist" if known else "unjudged_changed_none",
        "unscored_reason": None if known else "original_none_does_not_cover_retrieved_candidates",
    }


def http(endpoint, route, payload=None):
    if not endpoint.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("Only explicitly local inference endpoints are allowed")
    raw = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint.rstrip("/") + route,
        data=raw,
        headers={"Content-Type": "application/json", "X-Request-Timeout-Ms": "10000"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def validate_result(response, group):
    results = response.get("results", [])
    if response.get("schema_version") != "joint-match.v1" or len(results) != 1:
        raise ValueError("Invalid mmBERT response")
    result = results[0]
    if (
        result.get("query_id") != group["query_id"]
        or result.get("candidate_ids") != [c["id"] for c in group["candidates"]]
        or result.get("model_id") != MODEL_ID
        or result.get("checkpoint_sha256") != CHECKPOINT
    ):
        raise ValueError("Inference identity/order differs from frozen protocol")
    logits, probabilities = result.get("logits", []), result.get("probabilities", [])
    if (
        len(logits) != 6
        or len(probabilities) != 6
        or not all(math.isfinite(x) for x in logits + probabilities)
    ):
        raise ValueError("Expected six finite class outputs")
    weights = [math.exp(x - max(logits)) for x in logits]
    expected = [x / sum(weights) for x in weights]
    if any(abs(a - b) > 2e-5 for a, b in zip(expected, probabilities)):
        raise ValueError("Probabilities do not match six-class softmax")
    index = max(range(6), key=lambda i: probabilities[i])
    if result.get("raw_decision") != ("NONE" if index == 5 else "SELECT"):
        raise ValueError("Decision does not match argmax")
    if result.get("selected_index") != (None if index == 5 else index):
        raise ValueError("Selected index does not match argmax")
    return index, result


def percentage(value, total):
    return round(value * 100 / total, 4) if total else None


def decision_id(index, candidates):
    if type(index) is not int or (index != 5 and index not in range(len(candidates))):
        raise ValueError("Prediction must name an actual candidate index or NONE (5)")
    return None if index == 5 else candidates[index]["id"]


def comparison_row(source, candidates, prediction):
    """Rebuild correctness from source IDs, never from the legacy remapped target."""
    labels = label_group(source, candidates)
    ids = [c["id"] for c in candidates]
    baseline = 0 if candidates else 5
    called = len(candidates) == 5
    if (
        prediction.get("query_id") != source["query_id"]
        or prediction.get("suite") != source["suite"]
        or prediction.get("candidate_ids") != ids
        or prediction.get("baseline") != baseline
        or type(prediction.get("model_called")) is not bool
        or prediction["model_called"] != called
    ):
        raise ValueError("Prediction query, suite, candidate order or baseline/routing differs")
    if "gold_id" in prediction and prediction["gold_id"] != labels["gold_id"]:
        raise ValueError("Stored gold ID differs from original dataset")
    group = {
        "query_id": source["query_id"],
        "query": {"name": source["query"]["name"], "unit": None},
        "candidates": [{k: c[k] for k in ("id", "name", "unit")} for c in candidates],
    }
    if called:
        index, _ = validate_result(
            {"schema_version": "joint-match.v1", "results": [prediction.get("model_result", {})]},
            group,
        )
        if type(prediction.get("mmbert")) is not int or prediction["mmbert"] != index:
            raise ValueError("Stored mmBERT index differs from validated model result")
    else:
        index = baseline
        if prediction.get("mmbert") != baseline or prediction.get("model_result"):
            raise ValueError("Shortlist below five must retain baseline without a model call")
    elapsed = prediction.get("elapsed_ms", 0)
    if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid inference elapsed time")
    row = {
        "query_id": source["query_id"],
        "suite": source["suite"],
        "query": source["query"],
        "model_query": group["query"],
        **labels,
        "gold_name": (
            source["candidates"][source["target"]]["name"]
            if labels["source_label"] == "SELECT"
            else None
        ),
        "candidate_ids": ids,
        "baseline_shortlist": [dict(c, rank=i + 1) for i, c in enumerate(candidates)],
        "baseline": baseline,
        "mmbert": index,
        "model_called": called,
        "model_skip_reason": None if called else "shortlist_under_five",
        "elapsed_ms": elapsed,
    }
    if called:
        row["model_result"] = prediction["model_result"]
    for key, value in (("baseline", baseline), ("mmbert", index)):
        selected_id = decision_id(value, candidates)
        row[f"{key}_selected_id"] = selected_id
        row[f"{key}_selected_name"] = None if selected_id is None else candidates[value]["name"]
        row[f"{key}_decision"] = "NONE" if selected_id is None else "SELECT"
        if labels["source_label"] == "SELECT":
            correct = selected_id == labels["gold_id"]
        elif labels["label_status"] == "known_negative_shortlist":
            correct = selected_id is None
        else:
            correct = None
        row[f"{key}_correct"] = correct
        if correct is None:
            reason = row["unscored_reason"]
        elif correct:
            reason = None
        elif labels["source_label"] == "NONE":
            reason = "selected_known_negative"
        elif not labels["gold_in_top5"]:
            reason = "retrieval_miss"
        else:
            reason = (
                "rejected_available_gold" if selected_id is None else "selected_wrong_candidate"
            )
        row[f"{key}_error_reason"] = reason
    return row


def measure(rows, key):
    if any(r[f"{key}_correct"] is None for r in rows):
        raise ValueError("Unjudged rows must not enter correctness denominators")
    selected = [r for r in rows if r[f"{key}_selected_id"] is not None]
    correct = sum(r[f"{key}_correct"] for r in rows)
    correct_selected = sum(r[f"{key}_correct"] for r in selected)
    return {
        "groups": len(rows),
        "correct": correct,
        "accuracy_pct": percentage(correct, len(rows)),
        "selected": len(selected),
        "correct_selected": correct_selected,
        "wrong_selected": len(selected) - correct_selected,
        "returned_none": len(rows) - len(selected),
        "select_rate_pct": percentage(len(selected), len(rows)),
        "precision_select_pct": percentage(correct_selected, len(selected)),
    }


def summarize(rows, capture, protocol, complete):
    result = {
        "schema": SCHEMA,
        "complete": complete,
        "benchmark_valid": complete and capture["summary"]["benchmarkValid"],
        "processed_groups": len(rows),
        "scored_groups": sum(r["unscored_reason"] is None for r in rows),
        "unscored_groups": sum(r["unscored_reason"] is not None for r in rows),
        "retrieval": capture["summary"],
        "primary_metric": "Correct original gold-ID selections on source SELECT queries",
        "suites": {},
    }
    for suite in SUITES:
        all_rows = [r for r in rows if r["suite"] == suite]
        positive = [r for r in all_rows if r["label_status"] == "known_positive_reference"]
        negative = [r for r in all_rows if r["label_status"] == "known_negative_shortlist"]
        primary = {key: measure(positive, key) for key in ("baseline", "mmbert")}
        repaired = sum(not r["baseline_correct"] and r["mmbert_correct"] for r in positive)
        damaged = sum(r["baseline_correct"] and not r["mmbert_correct"] for r in positive)
        hits = sum(r["gold_in_top5"] for r in positive)
        result["suites"][suite] = {
            "processed": len(all_rows),
            "scored": len(positive) + len(negative),
            "unscored": len(all_rows) - len(positive) - len(negative),
            "labels": dict(Counter(r["label_status"] for r in all_rows)),
            "primary_select": primary,
            "retrieval": {
                "gold_in_top5": hits,
                "retrieval_misses": len(positive) - hits,
                "recall_at5_pct": percentage(hits, len(positive)),
            },
            "paired_select_changes": {
                "repaired": repaired,
                "damaged": damaged,
                "both_correct": sum(
                    r["baseline_correct"] and r["mmbert_correct"] for r in positive
                ),
                "both_wrong": sum(
                    not r["baseline_correct"] and not r["mmbert_correct"] for r in positive
                ),
                "net_correct_change": repaired - damaged,
                "accuracy_delta_pct": percentage(repaired - damaged, len(positive)),
            },
            "verified_shortlist_none": {
                key: measure(negative, key) for key in ("baseline", "mmbert")
            },
            "mmbert_calls": sum(r["model_called"] for r in all_rows),
            "model_skipped": sum(not r["model_called"] for r in all_rows),
            "mmbert_http_elapsed_ms": sum(r.get("elapsed_ms", 0) for r in all_rows),
        }
    tests = [r for r in rows if r["suite"] in TEST_SUITES]
    result["test_counts"] = {
        "processed": len(tests),
        "primary_select": sum(r["source_label"] == "SELECT" for r in tests),
        "verified_shortlist_none": sum(
            r["label_status"] == "known_negative_shortlist" for r in tests
        ),
        "unscored": sum(r["unscored_reason"] is not None for r in tests),
    }
    result["full_test_label_coverage"] = complete and not result["test_counts"]["unscored"]
    result["mmbert_calls"] = sum(r["model_called"] for r in rows)
    result["mmbert_http_elapsed_ms"] = sum(r.get("elapsed_ms", 0) for r in rows)
    return result


def report_text(summary):
    lines = [
        "# So sánh Engine baseline và Engine + mmBERT",
        "",
        "Hai nhánh dùng cùng Top-5 thực sự được Engine truy hồi bằng BM25 + E5 + RRF + kiểm tra thuộc tính. mmBERT dùng argmax sáu lớp, gọi cho mọi shortlist đủ năm ứng viên; không có gate entropy hoặc ngưỡng chọn thêm.",
        "",
        "Kết quả chính chấm bằng mã đích gốc trên các query SELECT. Chọn mã khác hoặc trả NONE đều sai, kể cả khi truy hồi bỏ sót mã đích. Dev không được gộp vào kết quả test.",
        "",
        "| Tập | Phương án | Đúng mã | Chọn sai mã | Trả NONE | Tỷ lệ đúng mã |",
        "|---|---|---:|---:|---:|---:|",
    ]
    fmt = lambda value: f"{value:.2f}%" if value is not None else "n/a"
    for suite in TEST_SUITES:
        for key, values in summary["suites"][suite]["primary_select"].items():
            lines.append(
                f"| {suite} | {key} | {values['correct']}/{values['groups']} | {values['wrong_selected']} | {values['returned_none']} | {fmt(values['accuracy_pct'])} |"
            )
    lines += ["", "## Truy hồi và thay đổi quyết định", ""]
    for suite in TEST_SUITES:
        values = summary["suites"][suite]
        changes = values["paired_select_changes"]
        lines.append(
            f"- {suite}: Recall@5 {fmt(values['retrieval']['recall_at5_pct'])}; "
            f"mmBERT sửa {changes['repaired']} ca và làm sai {changes['damaged']} ca baseline chọn đúng."
        )
    lines += [
        "",
        "## Phạm vi nhãn NONE",
        "",
        "Nhãn NONE chỉ phủ năm ứng viên gốc. Chỉ chấm riêng những query có mọi ứng viên mới nằm trong tập âm gốc. Query thiếu nhãn vẫn giữ dự đoán nhưng không vào mẫu số đúng/sai. Không tạo hoặc dùng nhãn AI bổ sung.",
        "",
    ]
    for suite in TEST_SUITES:
        values = summary["suites"][suite]
        known = values["verified_shortlist_none"]
        lines.append(
            f"- {suite}: xử lý {values['processed']}; SELECT chấm chính {values['primary_select']['baseline']['groups']}; "
            f"NONE đủ nhãn {known['baseline']['groups']} (baseline từ chối đúng {known['baseline']['correct']}, "
            f"mmBERT {known['mmbert']['correct']}); chưa đủ nhãn {values['unscored']}."
        )
    lines += [
        "",
        "## Chỉ số phụ trên query SELECT",
        "",
        "| Tập | Phương án | Precision SELECT | Tỷ lệ trả SELECT |",
        "|---|---|---:|---:|",
    ]
    for suite in TEST_SUITES:
        for key, values in summary["suites"][suite]["primary_select"].items():
            lines.append(
                f"| {suite} | {key} | {fmt(values['precision_select_pct'])} | {fmt(values['select_rate_pct'])} |"
            )
    lines += [
        "",
        "Catalog được tái dựng từ các ứng viên của bộ dữ liệu, dùng chung cho hai nhánh; chưa kiểm chứng tenant trên catalog nghiệp vụ. Test500 dùng nhãn LLM tạm thời, Hard240 là synthetic. Tên đơn vị query được bỏ ở cả hai nhánh theo API Engine hiện tại; đơn vị ứng viên được giữ.",
        "",
        "Thời gian retrieval và HTTP mmBERT được lưu riêng; chưa phải độ trễ production hoặc A/B latency độc lập. Không công bố accuracy chung cho toàn bộ 740 query khi nhãn chưa phủ đủ.",
        "",
        f"Hoàn tất: {summary['complete']}. Calls mmBERT: {summary['mmbert_calls']}.",
    ]
    return "\n".join(lines) + "\n"


def load_run(output):
    protocol = read(output / "protocol.json")
    if protocol["schema"] not in ("engine-mmbert-paired.v1", SCHEMA):
        raise ValueError("Unknown evaluation schema")
    if (
        protocol["model_id"] != MODEL_ID
        or protocol["checkpoint_sha256"] != CHECKPOINT
        or protocol["routing"] != ROUTING
        or protocol["query_unit_policy"] != UNIT_POLICY
        or set(protocol["input_hashes"]) != set(INPUT_FILES)
    ):
        raise ValueError(
            "Cached model, input policy or routing differs; prepare/capture/score a new run"
        )
    for name, expected in protocol["input_hashes"].items():
        if digest(output / name) != expected:
            raise ValueError("Prepared input differs from frozen protocol")
    capture = read(output / "engine-shortlists.json")
    metadata = capture["summary"]
    if (
        not metadata["complete"]
        or not metadata["benchmarkValid"]
        or metadata.get("embeddingFallbackCount", 0) != 0
        or metadata.get("vectorResponseFallbackCount", 0) != 0
    ):
        raise ValueError("Engine capture incomplete or contains fallback")
    if (
        not metadata["attributesEnabled"]
        or metadata["rerankerEnabled"]
        or metadata["embeddingProvider"] != "local-onnx"
        or metadata["embeddingModelId"]
        != "intfloat/multilingual-e5-small@919cfbe11fbf4f1b9bb321007c46c14feaf84227"
        or metadata["rrfK"] != 60
        or metadata["attributeHardPenalty"] != 0.3
        or metadata["queryUnitPolicy"] != "name-only, matching current Engine query API"
    ):
        raise ValueError("Capture does not use the registered baseline")
    groups = read(output / "source-groups.json")
    query_ids = [g["query_id"] for g in groups]
    if len(set(query_ids)) != len(groups) or len(groups) != protocol["query_count"]:
        raise ValueError("Source query count/IDs differ")
    queries = read(output / "queries.json")
    if queries != [
        {"queryId": g["query_id"], "rawDescription": g["query"]["name"]} for g in groups
    ]:
        raise ValueError("Engine query text differs from dataset query")
    catalog_rows = read(output / "catalog.json")
    catalog = {c["id"]: c for c in catalog_rows}
    if len(catalog) != len(catalog_rows) or len(catalog) != protocol["catalog_count"]:
        raise ValueError("Catalog count/IDs differ")
    if metadata["catalogSize"] != len(catalog) or metadata["queryCount"] != len(groups):
        raise ValueError("Capture catalog/query counts differ from prepared input")
    for item in catalog_rows:
        if item["id"] != canonical_id(item["sourceCanonicalId"]):
            raise ValueError("Catalog canonical ID mapping differs")
    for group in groups:
        label_group(group, [])
        if group["suite"] not in SUITES:
            raise ValueError("Unknown suite")
        for candidate in group["candidates"]:
            item = catalog.get(canonical_id(candidate["id"]))
            if not item or (item["materialGoodsName"], item["unitName"]) != (
                candidate["name"],
                candidate["unit"],
            ):
                raise ValueError("Source candidate differs from pinned catalog")
    captured = {r["queryId"]: r for r in capture["rows"]}
    if (
        len(capture["rows"]) != len(groups)
        or len(captured) != len(groups)
        or set(captured) != set(query_ids)
    ):
        raise ValueError("Capture does not cover every prepared query exactly once")
    for group in groups:
        candidates = captured[group["query_id"]]["candidates"]
        label_group(group, candidates)
        for candidate in candidates:
            item = catalog.get(candidate["id"])
            if not item or (candidate["name"], candidate["unit"]) != (
                item["materialGoodsName"],
                item["unitName"],
            ):
                raise ValueError("Captured candidate ID/text differs from pinned catalog")
    return protocol, capture, groups, captured


def check_identity(output, protocol):
    identity = read(output / "scoring-identity.json")
    if (
        identity["capture_sha256"] != digest(output / "engine-shortlists.json")
        or identity["protocol_sha256"] != digest(output / "protocol.json")
        or identity["service"].get("status") != "READY"
        or identity["service"].get("model_id") != MODEL_ID
        or identity["service"].get("checkpoint_sha256") != CHECKPOINT
        or protocol["checkpoint_sha256"] != CHECKPOINT
    ):
        raise ValueError("Cached capture/protocol checksum or model checkpoint differs")
    verification_path = output / "verification.json"
    if protocol["schema"] == SCHEMA and not verification_path.exists():
        raise ValueError("A v2 cached run requires its completed verification manifest")
    if verification_path.exists():
        hashes = read(verification_path).get("output_hashes", {})
        for name in ("protocol.json", "engine-shortlists.json", "predictions.jsonl"):
            if name in hashes and digest(output / name) != hashes[name]:
                raise ValueError("Cached artifact checksum differs from completed verification")
    return identity


def saved_rows(output, groups, captured, complete):
    path = output / "predictions.jsonl"
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = groups if complete else groups[: len(raw)]
    if len(raw) > len(groups) or (complete and len(raw) != len(groups)):
        raise ValueError("Prediction log does not cover all prepared queries")
    return [
        comparison_row(g, captured[g["query_id"]]["candidates"], p) for g, p in zip(expected, raw)
    ]


def write_results(output, rows, capture, protocol):
    summary = summarize(rows, capture, protocol, True)
    write(output / "summary.json", summary)
    (output / "README.md").write_text(report_text(summary), encoding="utf-8")
    fields = [
        "suite",
        "query_id",
        "query_name",
        "dataset_query_unit",
        "source_label",
        "gold_id",
        "gold_name",
        "gold_in_top5",
        "baseline_selected_id",
        "baseline_selected_name",
        "baseline_decision",
        "baseline_correct",
        "baseline_error_reason",
        "mmbert_selected_id",
        "mmbert_selected_name",
        "mmbert_decision",
        "mmbert_correct",
        "mmbert_error_reason",
        "model_called",
        "model_skip_reason",
        "label_status",
        "unscored_reason",
        "baseline_top5",
    ]
    with (output / "test-query-comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row["suite"] not in TEST_SUITES:
                continue
            value = {k: row.get(k) for k in fields}
            value.update(
                query_name=row["query"]["name"],
                dataset_query_unit=row["query"].get("unit"),
                baseline_top5=json.dumps(row["baseline_shortlist"], ensure_ascii=False),
            )
            writer.writerow(value)
    write(
        output / "unscored-test-queries.json",
        [r for r in rows if r["suite"] in TEST_SUITES and r["unscored_reason"]],
    )
    write(
        output / "verification.json",
        {
            "passed": True,
            "schema": SCHEMA,
            "test_counts": summary["test_counts"],
            "full_test_label_coverage": summary["full_test_label_coverage"],
            "original_gold_ids_preserved": True,
            "candidate_order_and_model_outputs_validated": True,
            "new_labels_used": False,
            "output_hashes": {
                name: digest(output / name)
                for name in (
                    "protocol.json",
                    "engine-shortlists.json",
                    "predictions.jsonl",
                    "summary.json",
                    "test-query-comparison.csv",
                )
            },
        },
    )
    return summary


def score(output, endpoint, resume=False):
    protocol, capture, groups, captured = load_run(output)
    if (
        protocol["schema"] != SCHEMA
        or digest(Path(__file__)) != protocol["source_hashes"]["runner"]
    ):
        raise ValueError("Scoring code/protocol differs; rescore cached predictions into a new run")
    ready = http(endpoint, "/health/ready")
    if (
        ready.get("status") != "READY"
        or ready.get("model_id") != MODEL_ID
        or ready.get("checkpoint_sha256") != CHECKPOINT
    ):
        raise ValueError("The pinned mmBERT model is not ready")
    identity = {
        "capture_sha256": digest(output / "engine-shortlists.json"),
        "protocol_sha256": digest(output / "protocol.json"),
        "service": ready,
    }
    identity_file = output / "scoring-identity.json"
    if identity_file.exists():
        if not resume or read(identity_file) != identity:
            raise ValueError("Resume identity differs")
    else:
        write(identity_file, identity)
    predictions = output / "predictions.jsonl"
    if predictions.exists() and not resume:
        raise FileExistsError("Predictions exist; use explicit resume")
    rows = saved_rows(output, groups, captured, False) if predictions.exists() else []
    with predictions.open("a", encoding="utf-8") as stream:
        for i in range(len(rows), len(groups)):
            source = groups[i]
            candidates = captured[source["query_id"]]["candidates"]
            group = {
                "query_id": source["query_id"],
                "query": {"name": source["query"]["name"], "unit": None},
                "candidates": [{k: c[k] for k in ("id", "name", "unit")} for c in candidates],
            }
            row = {
                "query_id": source["query_id"],
                "suite": source["suite"],
                "candidate_ids": [c["id"] for c in candidates],
                "baseline": 0 if candidates else 5,
                "model_called": len(candidates) == 5,
            }
            if row["model_called"]:
                started = time.perf_counter()
                response = http(
                    endpoint,
                    "/v1/joint-match",
                    {"schema_version": "joint-match.v1", "groups": [group]},
                )
                row["elapsed_ms"] = (time.perf_counter() - started) * 1000
                row["mmbert"], row["model_result"] = validate_result(response, group)
            else:
                row["mmbert"] = row["baseline"]
            row = comparison_row(source, candidates, row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
            if (i + 1) % 25 == 0 or i + 1 == len(groups):
                partial = summarize(rows, capture, protocol, False)
                write(output / "summary.json", partial)
                print(
                    json.dumps({"scored": i + 1, "total": len(groups), "suite": source["suite"]}),
                    flush=True,
                )
    summary = write_results(output, rows, capture, protocol)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def rescore(source, output):
    if output.exists():
        raise FileExistsError("Use a new run directory; previous results are immutable")
    protocol, capture, groups, captured = load_run(source)
    identity = check_identity(source, protocol)
    rows = saved_rows(source, groups, captured, True)
    parent_hashes = {
        name: digest(source / name)
        for name in (
            *INPUT_FILES,
            "protocol.json",
            "engine-shortlists.json",
            "scoring-identity.json",
            "predictions.jsonl",
        )
    }
    revised = dict(protocol)
    revised.update(scoring_policy())
    revised["registered_at"] = datetime.now(UTC).isoformat()
    revised["source_hashes"] = dict(protocol["source_hashes"], runner=digest(Path(__file__)))
    revised["reused_prediction_run"] = str(source)
    revised["reused_artifact_hashes"] = parent_hashes
    revised["model_inference_reused"] = True
    # All input and response validation finishes before creating the new run.
    output.mkdir(parents=True)
    for name in (*INPUT_FILES, "engine-shortlists.json"):
        shutil.copyfile(source / name, output / name)
    write(output / "protocol.json", revised)
    write(
        output / "scoring-identity.json",
        dict(identity, protocol_sha256=digest(output / "protocol.json")),
    )
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = write_results(output, rows, capture, revised)
    if any(digest(source / name) != value for name, value in parent_hashes.items()):
        raise ValueError("Source run changed during rescore")
    print(
        json.dumps(
            {"output": str(output), "test_counts": summary["test_counts"]}, ensure_ascii=False
        )
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score", "rescore"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--engine-root", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8095")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        if not args.source_run or not args.engine_root:
            parser.error("prepare requires --source-run and --engine-root")
        prepare(args.source_run.resolve(), args.output.resolve(), args.engine_root.resolve())
    elif args.stage == "rescore":
        if not args.source_run:
            parser.error("rescore requires --source-run")
        rescore(args.source_run.resolve(), args.output.resolve())
    else:
        score(args.output.resolve(), args.endpoint, args.resume)


if __name__ == "__main__":
    main()
