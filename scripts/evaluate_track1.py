# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow==26.0.1", "numpy>=2,<3"]
# ///
"""Frozen-shortlist evaluation. Reads source data; never trains or changes services."""

import argparse
import ast
import hashlib
import io
import json
import math
import os
import subprocess
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ARCHIVE_SHA = "cf0fc740e83fd5121cf25a44141cf2f017a505cebff5690c371f689c18b8c2ff"
CHECKPOINT_SHA = "666a27b3d48bffd3d9fc762b61579c76f818aafa5a13e043025d2790f708978c"
SOURCES = {
    "train": ("ssl_prepared/train.parquet", ("train",)),
    "dev": ("ssl_prepared/dev.parquet", ("dev",)),
    "test500": ("evaluation/test500/test.parquet", ("test", "easy")),
    "hard240": ("evaluation/hard240/test.parquet", ("test", "hard")),
}
MODEL_INFO = {
    "mmbert": ("http://127.0.0.1:8095", "/health/ready"),
    "e5": ("http://127.0.0.1:8093", "/info"),
    "gte": ("http://127.0.0.1:8094", "/info"),
}


def now():
    return datetime.now(UTC).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Editors and antivirus can briefly open Windows files without delete sharing.
    # Keep the previous valid file until the atomic replacement succeeds.
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.02 * 2**attempt)


def scoring_fingerprint(source):
    """IO-only recovery must leave data, scoring, calibration and metrics unchanged."""
    functions = {
        "normal",
        "parse_product",
        "product_text",
        "convert_row",
        "leakage_index",
        "overlap_flags",
        "prepare_archive",
        "http_json",
        "validate_joint",
        "validate_rerank",
        "raw_prediction",
        "selection_confidence",
        "tune_none",
        "accepted_prediction",
        "calibrate",
        "ratio",
        "wilson95",
        "metrics",
        "compare_paired",
        "export_attributes",
    }
    methods = {"vector", "score", "measure", "report"}
    selected = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "Runner":
            selected.extend(
                n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods
            )
        elif isinstance(node, ast.Assign) and any(
            isinstance(n, ast.Name)
            and n.id in {"ARCHIVE_SHA", "CHECKPOINT_SHA", "SOURCES", "MODEL_INFO"}
            for n in node.targets
        ):
            selected.append(node)
    return digest("\n".join(ast.dump(n, include_attributes=False) for n in selected).encode())


def resume_identity(previous, identity, original_script, recovery_sha):
    if previous == identity:
        return None
    if not recovery_sha or previous.get("script_sha256") != recovery_sha:
        raise ValueError("Resume identity differs from original run")
    original_script = Path(original_script)
    if not original_script.is_file() or file_hash(original_script) != recovery_sha:
        raise ValueError("IO recovery requires an intact, matching original script backup")
    if {k: v for k, v in previous.items() if k != "script_sha256"} != {
        k: v for k, v in identity.items() if k != "script_sha256"
    }:
        raise ValueError("IO recovery cannot change source data, model services or run options")
    fingerprint = scoring_fingerprint(original_script.read_text(encoding="utf-8"))
    if fingerprint != scoring_fingerprint(Path(__file__).read_text(encoding="utf-8")):
        raise ValueError("IO recovery cannot change scoring or evaluation logic")
    return {
        "at": now(),
        "reason": "Recover Windows metadata file replacement failure",
        "original_script_sha256": recovery_sha,
        "resumed_script_sha256": identity["script_sha256"],
        "scoring_fingerprint_sha256": fingerprint,
        "scoring_unchanged": True,
    }


def freeze_policy(path, value):
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != value:
            raise ValueError("Resume attempted to change a frozen dev policy")
        return
    write_json(path, value)


def normal(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def parse_product(text):
    if not isinstance(text, str) or not text.startswith("Name: "):
        raise ValueError("Expected prepared Name/Unit product text")
    name, separator, unit = text[6:].rpartition(" | Unit: ")
    if not separator or not name.strip():
        raise ValueError("Missing prepared product name/unit")
    return {"name": name, "unit": None if unit in ("", "[missing]") else unit}


def product_text(product):
    return f"Name: {normal(product['name'])} | Unit: {normal(product['unit'] or '') or '[missing]'}"


def convert_row(row):
    target = row["target"]
    ids, texts = row["canonical_ids"], row["candidate_texts"]
    if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target <= 5:
        raise ValueError("Invalid six-class label")
    if len(ids) != 5 or len(set(ids)) != 5 or len(texts) != 5:
        raise ValueError("Expected exactly five distinct candidates")
    return {
        "query_id": row["group_id"],
        "query": parse_product(row["query_text"]),
        "candidates": [dict(id=cid, **parse_product(text)) for cid, text in zip(ids, texts)],
        "target": target,
        "difficulty": row["selection_mode"],
        "label_source": row["label_source"],
        "component": row.get("component"),
        "family": row.get("family"),
        "changed_attribute": row.get("changed_attribute"),
        "source_query_ids": row["query_ids"],
        "source_company_ids": row["company_ids"],
        "pair_keys": row["pair_keys"],
        "source_query_text": row["query_text"],
        "source_candidate_texts": texts,
    }


def leakage_index(rows):
    return {
        "group_id": {r["query_id"] for r in rows},
        "query_name": {normal(r["query"]["name"]) for r in rows},
        "query_text": {normal(r["source_query_text"]) for r in rows},
        "source_query_id": {x for r in rows for x in r["source_query_ids"]},
        "pair_key": {x for r in rows for x in r["pair_keys"]},
        "candidate_set": {tuple(sorted(c["id"] for c in r["candidates"])) for r in rows},
        "candidate_id": {c["id"] for r in rows for c in r["candidates"]},
    }


def overlap_flags(row, index):
    checks = {
        "group_id": row["query_id"] in index["group_id"],
        "query_name": normal(row["query"]["name"]) in index["query_name"],
        "query_text": normal(row["source_query_text"]) in index["query_text"],
        "source_query_id": bool(set(row["source_query_ids"]) & index["source_query_id"]),
        "pair_key": bool(set(row["pair_keys"]) & index["pair_key"]),
        "candidate_set": tuple(sorted(c["id"] for c in row["candidates"]))
        in index["candidate_set"],
    }
    return [key for key, value in checks.items() if value]


def prepare_archive(archive, destination, expected_sha=ARCHIVE_SHA):
    import pyarrow.parquet as pq

    archive = Path(archive)
    archive_sha = file_hash(archive)
    if archive_sha != expected_sha:
        raise ValueError("Source ZIP differs from pinned evaluation archive")
    frames, info = {}, {}
    with zipfile.ZipFile(archive) as bundle:
        manifest_raw = bundle.read("manifest.json")
        manifest = json.loads(manifest_raw)
        for suite, (source_path, keys) in SOURCES.items():
            expected = manifest["datasets"]
            for key in keys:
                expected = expected[key]
            raw = bundle.read(source_path)
            if expected["path"] != source_path or digest(raw) != expected["sha256"]:
                raise ValueError(f"Source checksum mismatch: {suite}")
            rows = [convert_row(r) for r in pq.read_table(io.BytesIO(raw)).to_pylist()]
            if len(rows) != expected["groups"] or len({r["query_id"] for r in rows}) != len(rows):
                raise ValueError(f"Source group count/identity mismatch: {suite}")
            counts = Counter("none" if r["target"] == 5 else "select" for r in rows)
            if any(counts[key] != expected[key] for key in ("select", "none")):
                raise ValueError(f"Source SELECT/NONE count mismatch: {suite}")
            frames[suite] = rows
            info[suite] = {
                **expected,
                "difficulty_counts": dict(Counter(r["difficulty"] for r in rows)),
            }
    train_index = leakage_index(frames["train"])
    dev_index = leakage_index(frames["dev"])
    audit = {}
    catalog = {}
    for suite in ("dev", "test500", "hard240"):
        for row in frames[suite]:
            row["train_overlap"] = overlap_flags(row, train_index)
            row["dev_overlap"] = overlap_flags(row, dev_index) if suite != "dev" else []
            row["train_candidate_overlap_count"] = sum(
                c["id"] in train_index["candidate_id"] for c in row["candidates"]
            )
            for candidate in row["candidates"]:
                old = catalog.setdefault(candidate["id"], candidate)
                if old != candidate:
                    raise ValueError("Canonical candidate has conflicting observable text")
        rows = frames[suite]
        audit[suite] = {
            "groups": len(rows),
            "train_overlap_groups": sum(bool(r["train_overlap"]) for r in rows),
            "train_overlap_reasons": dict(Counter(x for r in rows for x in r["train_overlap"])),
            "dev_overlap_groups": sum(bool(r["dev_overlap"]) for r in rows),
            "candidate_overlap_is_informational_not_automatically_label_leakage": True,
        }
        write_json(destination / f"groups-{suite}.json", rows)
    write_json(destination / "catalog.json", list(catalog.values()))
    prepared = {
        "schema": "fixed-shortlist.groups.v2",
        "source_archive_sha256": archive_sha,
        "source_manifest_sha256": digest(manifest_raw),
        "source_manifest": manifest,
        "suites": info,
        "leakage_audit": audit,
        "scope": "Original five candidates, including NONE; not full-catalog end-to-end gold.",
        "files": {
            p.name: file_hash(p) for p in destination.glob("*.json") if p.name != "manifest.json"
        },
    }
    write_json(destination / "manifest.json", prepared)
    return frames, prepared


def http_json(base, path, payload=None, timeout=60):
    if not base.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("This runner only sends data to explicitly local services")
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "X-Request-Timeout-Ms": "10000"}
    with urllib.request.urlopen(
        urllib.request.Request(base + path, data=data, headers=headers), timeout=timeout
    ) as response:
        return json.load(response)


def validate_joint(response, row, checkpoint=CHECKPOINT_SHA):
    if response.get("schema_version") != "joint-match.v1" or len(response.get("results", [])) != 1:
        raise ValueError("Invalid joint response shape")
    result = response["results"][0]
    if (
        result.get("query_id") != row["query_id"]
        or result.get("candidate_ids") != [c["id"] for c in row["candidates"]]
        or result.get("failure_reason")
        or result.get("checkpoint_sha256") != checkpoint
    ):
        raise ValueError("Joint identity, checkpoint, or inference failure")
    scores = np.asarray(result.get("logits", []), dtype=float)
    probs = np.asarray(result.get("probabilities", []), dtype=float)
    if (
        scores.shape != (6,)
        or probs.shape != (6,)
        or not np.isfinite(scores).all()
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or not np.isclose(probs.sum(), 1, atol=1e-5)
    ):
        raise ValueError("Invalid joint scores/probabilities")
    expected = np.exp(scores - scores.max())
    expected /= expected.sum()
    if not np.allclose(probs, expected, atol=1e-5):
        raise ValueError("Joint probabilities differ from softmax logits")
    winner = int(probs.argmax())
    if result.get("raw_decision") != ("NONE" if winner == 5 else "SELECT") or result.get(
        "selected_index"
    ) != (None if winner == 5 else winner):
        raise ValueError("Joint decision differs from six-class argmax")
    return result


def validate_rerank(response):
    if not isinstance(response, list) or len(response) != 5:
        raise ValueError("Invalid reranker response count")
    scores = [None] * 5
    for item in response:
        index, score = item["index"], item["score"]
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < 5
            or scores[index] is not None
            or not math.isfinite(score)
        ):
            raise ValueError("Invalid or duplicate reranker index")
        scores[index] = float(score)
    return scores


def raw_prediction(record, threshold=None):
    if "probabilities" in record:
        return int(np.argmax(record["probabilities"]))
    best = record.get("order", list(np.argsort(-np.asarray(record["scores"]), kind="stable")))[0]
    return int(best) if threshold is not None and record["scores"][best] >= threshold else 5


def selection_confidence(record):
    if "probabilities" in record:
        return float(max(record["probabilities"][:5]))
    return float(record["scores"][record["order"][0]])


def tune_none(rows, records):
    y = np.asarray([r["target"] for r in rows])
    best = np.asarray([r["order"][0] for r in records])
    confidence = np.asarray([selection_confidence(r) for r in records])
    options = [None, *sorted(set(confidence.tolist()))]

    def objective(threshold):
        pred = (
            np.where(confidence >= threshold, best, 5)
            if threshold is not None
            else np.full(len(y), 5)
        )
        correct = pred == y
        balanced = (correct[y < 5].mean() + correct[y == 5].mean()) / 2
        # Conservative, deterministic tie-break; no test data is available here.
        return float(balanced), float(correct.mean()), float(np.mean(pred == 5))

    return max(options, key=objective)


def accepted_prediction(record, policy):
    pred = raw_prediction(record, policy["none_threshold"])
    threshold = policy["accept_threshold"]
    return (
        pred
        if pred < 5 and threshold is not None and selection_confidence(record) >= threshold
        else 5
    )


def calibrate(rows, records, precision=0.98):
    none_threshold = None if "probabilities" in records[0] else tune_none(rows, records)
    pred = [raw_prediction(r, none_threshold) for r in records]
    confidence = [selection_confidence(r) for r in records]
    eligible = [i for i, value in enumerate(pred) if value < 5]
    options = []
    for threshold in sorted({confidence[i] for i in eligible}):
        selected = [i for i in eligible if confidence[i] >= threshold]
        correct = sum(pred[i] == rows[i]["target"] for i in selected)
        if correct / len(selected) >= precision:
            options.append((len(selected), threshold))
    risk_threshold = max(options)[1] if options else None
    result = {
        "raw": {"none_threshold": none_threshold, "accept_threshold": None},
        "precision98": {
            "none_threshold": none_threshold,
            "accept_threshold": risk_threshold,
            "dev_precision_target": precision,
        },
    }
    for coverage in (0.10, 0.25, 0.50):
        # Take complete score ties; never break ties using correctness labels.
        options = []
        for threshold in sorted({confidence[i] for i in eligible}):
            count = sum(confidence[i] >= threshold for i in eligible)
            options.append((abs(count / len(rows) - coverage), count, threshold))
        threshold = min(options)[2] if options else None
        result[f"coverage{int(coverage * 100)}"] = {
            "none_threshold": none_threshold,
            "accept_threshold": threshold,
            "dev_coverage_target": coverage,
        }
    return result


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def wilson95(correct, total):
    if not total:
        return None
    z = 1.959963984540054
    p = correct / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / scale
    return [max(0.0, center - half), min(1.0, center + half)]


def metrics(rows, records, policy=None, bootstrap=500):
    y = np.asarray([r["target"] for r in rows])
    if policy is None:
        raise ValueError("Metrics require a dev-frozen policy")
    pred = np.asarray(
        [
            raw_prediction(r, policy["none_threshold"])
            if policy.get("raw")
            else accepted_prediction(r, policy)
            for r in records
        ]
    )
    selected, positive, correct = pred < 5, y < 5, pred == y
    wrong = selected & ~correct
    confusion = np.zeros((6, 6), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    answer = {
        "groups": len(rows),
        "select_groups": int(positive.sum()),
        "none_groups": int((~positive).sum()),
        "auto_fill_count": int(selected.sum()),
        "correct_auto_fill_count": int((selected & correct).sum()),
        "wrong_auto_fill_count": int(wrong.sum()),
        "wrong_select_on_select_count": int((wrong & positive).sum()),
        "auto_fill_on_none_count": int((selected & ~positive).sum()),
        "review_on_select_count": int((~selected & positive).sum()),
        "correct_rejection_on_none_count": int((~selected & ~positive).sum()),
        "coverage": float(selected.mean()),
        "wrong_auto_fill_per_query": float(wrong.mean()),
        "auto_fill_risk": ratio(wrong.sum(), selected.sum()),
        "auto_fill_precision": ratio((selected & correct).sum(), selected.sum()),
        "auto_fill_precision_wilson95": wilson95(
            int((selected & correct).sum()), int(selected.sum())
        ),
        "wilson_assumes_independent_trials": True,
        "decision_accuracy": float(correct.mean()),
        "select_accuracy_with_abstention": ratio((positive & correct).sum(), positive.sum()),
        "none_recall": ratio((~positive & ~selected).sum(), (~positive).sum()),
        "none_precision": ratio((~positive & ~selected).sum(), (~selected).sum()),
        "confusion_true_rows": confusion.tolist(),
    }
    reciprocal, top1 = [], []
    for row, record in zip(rows, records):
        if row["target"] < 5:
            rank = record["order"].index(row["target"]) + 1
            reciprocal.append(1 / rank)
            top1.append(rank == 1)
    answer["candidate_hits_at1_on_select_ignoring_none"] = float(np.mean(top1)) if top1 else None
    answer["candidate_mrr_on_select_ignoring_none"] = (
        float(np.mean(reciprocal)) if reciprocal else None
    )
    if "probabilities" in records[0] and policy.get("raw"):
        probs = np.asarray([r["probabilities"] for r in records])
        conf = probs.max(1)
        answer["six_class_nll"] = float(-np.log(probs[np.arange(len(y)), y].clip(1e-12)).mean())
        ece = 0.0
        for low in np.arange(10) / 10:
            mask = (conf >= low) & (conf <= 1 if low == 0.9 else conf < low + 0.1)
            if mask.any():
                ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
        answer["six_class_ece"] = float(ece)
        answer["ece_is_not_auto_fill_risk"] = True
    if bootstrap:
        rng = np.random.default_rng(20261210)
        cluster_keys = [r.get("component") or r["query_id"] for r in rows]
        cluster_values = list(dict.fromkeys(cluster_keys))
        members = {key: np.where(np.asarray(cluster_keys) == key)[0] for key in cluster_values}
        samples = {k: [] for k in ("decision_accuracy", "coverage", "auto_fill_risk")}
        for _ in range(bootstrap):
            keys = rng.integers(0, len(cluster_values), len(cluster_values))
            ix = np.concatenate([members[cluster_values[i]] for i in keys])
            samples["decision_accuracy"].append(float(correct[ix].mean()))
            samples["coverage"].append(float(selected[ix].mean()))
            if selected[ix].sum():
                samples["auto_fill_risk"].append(float(wrong[ix].sum() / selected[ix].sum()))
        answer["cluster_bootstrap95"] = {
            "cluster": "source component; query_id when absent",
            "clusters": len(cluster_values),
            "replicates": bootstrap,
            **{
                k: np.quantile(v, [0.025, 0.975]).tolist() if v else None
                for k, v in samples.items()
            },
        }
    return answer


def compare_paired(rows, left, right, left_policy, right_policy):
    a = np.asarray([raw_prediction(r, left_policy["none_threshold"]) for r in left])
    b = np.asarray([raw_prediction(r, right_policy["none_threshold"]) for r in right])
    y = np.asarray([r["target"] for r in rows])
    gains = int(((a != y) & (b == y)).sum())
    losses = int(((a == y) & (b != y)).sum())
    n = gains + losses
    p = (
        min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
        if n
        else 1.0
    )
    return {
        "right_gains": gains,
        "right_losses": losses,
        "mcnemar_exact_p": p,
        "scope": "raw six-class correctness; descriptive, not a test of risk ratios",
        "dependence_warning": "McNemar assumes independent groups; use clustered CI for related cases.",
    }


def export_attributes(engine_root, output, groups):
    classes = engine_root / "target/classes"
    names = [
        "query/AttributeExtractor",
        "query/MaterialAttributes",
        "query/QueryNormalizer",
        "query/QueryFeatures",
        "ranking/MaterialAttributeValidator",
        "ranking/AttributeValidationResult",
        "retrieval/es/MaterialSearchProperties",
        "retrieval/es/MaterialSearchDocument",
        "retrieval/es/MaterialSearchUnit",
    ]
    hashes = {}
    for name in names:
        relative = "vn/softdreams/materialmatchingservice/" + name
        compiled, source = (
            classes / (relative + ".class"),
            engine_root / "src/main/java" / (relative + ".java"),
        )
        if not compiled.exists() or compiled.stat().st_mtime < source.stat().st_mtime:
            raise ValueError(f"Engine class missing or stale; compile Engine first: {name}")
        hashes[name] = file_hash(compiled)
        for nested in compiled.parent.glob(compiled.stem + "$*.class"):
            hashes[name + nested.name[len(compiled.stem) :]] = file_hash(nested)
    jars = [
        Path.home()
        / ".m2/repository/com/fasterxml/jackson/core"
        / name
        / "2.12.5"
        / f"{name}-2.12.5.jar"
        for name in ("jackson-databind", "jackson-core", "jackson-annotations")
    ]
    if not all(p.exists() for p in jars):
        raise ValueError("Pinned Jackson helper dependencies are not cached")
    java_output = output / "java"
    java_output.mkdir(exist_ok=True)
    cp = ";".join(str(p) for p in [classes, *jars])
    helper = Path(__file__).with_name("ShortlistAttributes.java")
    subprocess.run(
        ["javac", "-encoding", "UTF-8", "-cp", cp, "-d", str(java_output), str(helper)],
        check=True,
        capture_output=True,
        text=True,
    )
    inputs = output / "attribute-input.json"
    write_json(inputs, groups)
    destination = output / "attribute-penalties.json"
    subprocess.run(
        [
            "java",
            "-cp",
            str(java_output) + ";" + cp,
            "ShortlistAttributes",
            str(inputs),
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    write_json(
        output / "attribute-engine-identity.json",
        {
            "class_sha256": hashes,
            "helper_dependencies_sha256": {p.name: file_hash(p) for p in jars},
            "helper_sha256": file_hash(helper),
            "baseline": "E5 cosine plus Engine validator penalties/exact protection on supplied shortlist; not full BM25/RRF pipeline",
        },
    )
    return json.loads(destination.read_text(encoding="utf-8"))


class Runner:
    def __init__(self, output, prepared, variants, models):
        self.output, self.prepared = output, prepared
        self.status = {
            "started_at": now(),
            "pid": os.getpid(),
            "updated_at": now(),
            "complete": False,
            "benchmark_valid": False,
            "fallback_count": 0,
            "failed_requests": 0,
            "variants": variants,
            "models": models,
            "requests_completed": 0,
        }
        self.embedding_cache = {}
        self.attributes = {}
        self._status_written_at = 0.0
        self._status_signature = None
        previous_status = output / "status.json"
        if previous_status.exists():
            previous = json.loads(previous_status.read_text(encoding="utf-8"))
            self.status["started_at"] = previous.get("started_at", self.status["started_at"])
            self.status["resumed_at"] = now()
            self.status["requests_completed"] = sum(
                sum(bool(line.strip()) for line in p.read_text(encoding="utf-8").splitlines())
                for p in output.glob("*/*.jsonl")
            )

    def checkpoint(self, **values):
        self.status.update(values)
        self.status["updated_at"] = now()
        signature = tuple(
            self.status.get(key) for key in ("stage", "variant", "suite", "model", "complete")
        )
        current = time.monotonic()
        if signature == self._status_signature and current - self._status_written_at < 1.0:
            return
        self._status_written_at, self._status_signature = current, signature
        status_path = self.output / "status.json"
        try:
            write_json(status_path, self.status)
        except OSError as error:
            # Progress is telemetry. A locked viewer must never kill inference or
            # hide the original model error; predictions still flush independently.
            self.status["status_write_warnings"] = self.status.get("status_write_warnings", 0) + 1
            self.status["last_status_write_error"] = type(error).__name__
            try:
                status_path.write_text(json.dumps(self.status, indent=2) + "\n", encoding="utf-8")
            except OSError:
                try:
                    write_json(self.output / "status-latest.json", self.status)
                except OSError:
                    pass
            if self.status["status_write_warnings"] == 1:
                print(f"{now()} WARNING: progress file locked; inference continues", flush=True)

    def vector(self, text):
        if text not in self.embedding_cache:
            result = np.asarray(
                http_json(MODEL_INFO["e5"][0], "/embed", {"inputs": [text], "truncate": True}),
                dtype=float,
            )
            if (
                result.shape != (1, 384)
                or not np.isfinite(result).all()
                or np.linalg.norm(result) <= 0
            ):
                raise ValueError("Invalid E5 embedding")
            self.embedding_cache[text] = result[0] / np.linalg.norm(result[0])
        return self.embedding_cache[text]

    def score(self, row, model, variant):
        query = dict(row["query"])
        if variant == "query_unit_missing":
            query["unit"] = None
        started = time.perf_counter()
        record = {"query_id": row["query_id"], "target": row["target"]}
        if model == "mmbert":
            group = {"query_id": row["query_id"], "query": query, "candidates": row["candidates"]}
            response = http_json(
                MODEL_INFO["mmbert"][0],
                "/v1/joint-match",
                {"schema_version": "joint-match.v1", "groups": [group]},
            )
            result = validate_joint(response, row)
            record.update(
                scores=result["logits"][:5],
                probabilities=result["probabilities"],
                logits=result["logits"],
                service_timings=response.get("timings"),
            )
        elif model == "gte":
            record["scores"] = validate_rerank(
                http_json(
                    MODEL_INFO["gte"][0],
                    "/rerank",
                    {
                        "query": product_text(query),
                        "texts": [product_text(c) for c in row["candidates"]],
                        "raw_scores": True,
                        "return_text": False,
                        "truncate": True,
                    },
                )
            )
        else:
            q = self.vector("query: " + product_text(query))
            record["scores"] = [
                float(q @ self.vector("passage: " + product_text(c))) for c in row["candidates"]
            ]
        record["order"] = [int(i) for i in np.argsort(-np.asarray(record["scores"]), kind="stable")]
        record["elapsed_ms"] = (time.perf_counter() - started) * 1000
        return record

    def measure(self, rows, suite, model, variant):
        destination = self.output / variant / f"{suite}-{model}.jsonl"
        destination.parent.mkdir(exist_ok=True)
        records = []
        if destination.exists():
            records = [
                json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()
            ]
            if [r["query_id"] for r in records] != [r["query_id"] for r in rows[: len(records)]]:
                raise ValueError("Checkpoint query order/identity mismatch")
        with destination.open("a", encoding="utf-8") as stream:
            for index in range(len(records), len(rows)):
                self.checkpoint(
                    stage="inference",
                    variant=variant,
                    suite=suite,
                    model=model,
                    completed_groups=index,
                    total_groups=len(rows),
                )
                record = self.score(rows[index], model, variant)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                records.append(record)
                self.status["requests_completed"] += 1
                self.checkpoint(completed_groups=index + 1)
                if index == 0 or (index + 1) % 25 == 0:
                    print(f"{now()} {variant} {suite} {model} {index + 1}/{len(rows)}", flush=True)
        return records

    def report(self, rows, records, policies):
        result = {}
        for name, policy in policies.items():
            effective = {**policy, "raw": name == "raw"}
            value = metrics(rows, records, effective)
            value["by_difficulty"] = {}
            for difficulty in sorted({r["difficulty"] for r in rows}):
                ix = [i for i, r in enumerate(rows) if r["difficulty"] == difficulty]
                value["by_difficulty"][difficulty] = metrics(
                    [rows[i] for i in ix], [records[i] for i in ix], effective, bootstrap=0
                )
            clean = [
                i for i, r in enumerate(rows) if not r["train_overlap"] and not r["dev_overlap"]
            ]
            value["clean_of_measured_train_and_dev_overlap"] = (
                metrics(
                    [rows[i] for i in clean], [records[i] for i in clean], effective, bootstrap=0
                )
                if clean
                else None
            )
            value["latency_ms"] = {
                "p50": float(np.quantile([r["elapsed_ms"] for r in records], 0.5)),
                "p95": float(np.quantile([r["elapsed_ms"] for r in records], 0.95)),
                "scope": "sequential HTTP scoring; E5 cached embeddings; not production SLA",
            }
            result[name] = value
        return result


def write_readme(output, summary):
    lines = [
        "# Track 1: fixed five-candidate evaluation",
        "",
        "NONE refers to the supplied shortlist, not absence from the full company catalog.",
        "Test500 labels are provisional LLM labels; Hard240 is controlled synthetic data.",
        "All decision/acceptance thresholds are chosen on dev only, then frozen.",
        "Coverage and risk use actual accepted SELECT predictions; correct NONE is not auto-fill.",
        "",
        "| Input | Suite | Model/policy | Accuracy | Coverage | Auto-fill precision |",
        "|---|---|---|---:|---:|---:|",
    ]

    def pct(value):
        return "n/a" if value is None else f"{value * 100:.2f}%"

    for variant, suites in summary.get("results", {}).items():
        for suite, models in suites.items():
            for model, policies in models.items():
                for policy in ("raw", "precision98"):
                    m = policies[policy]
                    lines.append(
                        f"| {variant} | {suite} | {model}/{policy} | "
                        f"{pct(m['decision_accuracy'])} | {pct(m['coverage'])} | "
                        f"{pct(m['auto_fill_precision'])} |"
                    )
    lines += [
        "",
        f"Complete: {summary.get('complete', False)}.",
        "Read status.json for live progress; per-query JSONL files are flushed after each group.",
        "E5 + attributes uses actual Engine validator penalties on E5 scores, not full BM25/RRF retrieval.",
        "Do not interpret empirical dev precision98 as proof of production precision >=98%.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-root", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--recover-io-from-script-sha256")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["with_units", "query_unit_missing"],
        choices=["with_units", "query_unit_missing"],
    )
    parser.add_argument(
        "--models", nargs="+", default=["mmbert", "e5", "gte"], choices=["mmbert", "e5", "gte"]
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and not args.resume:
        parser.error("Output exists; choose a new directory or explicitly --resume")
    if args.recover_io_from_script_sha256 and not args.resume:
        parser.error("IO recovery requires --resume")
    output.mkdir(parents=True, exist_ok=True)
    prepared_dir = output / "dataset"
    prepared_dir.mkdir(exist_ok=True)
    runner = Runner(output, None, args.variants, args.models)
    try:
        runner.checkpoint(stage="preparing")
        frames, prepared = prepare_archive(args.archive, prepared_dir)
        runner.prepared = prepared
        summary = {
            "schema": "fixed-shortlist.track1.v1",
            "started_at": now(),
            "complete": False,
            "benchmark_valid": False,
            "prepared": prepared,
            "script_sha256": file_hash(__file__),
            "variants": args.variants,
            "models": args.models,
            "results": {},
            "policy_calibration_split": "dev",
            "model_identity": {},
            "paired_raw_comparisons": {},
        }
        if args.prepare_only:
            write_json(output / "summary.json", summary)
            runner.checkpoint(stage="prepared", dataset_ready=True)
            print(json.dumps(prepared["leakage_audit"], indent=2), flush=True)
            return
        for model in set(args.models) | ({"e5"} if args.engine_root else set()):
            base, route = MODEL_INFO[model]
            info = http_json(base, route)
            if model == "mmbert" and info.get("checkpoint_sha256") != CHECKPOINT_SHA:
                raise ValueError("Live mmBERT checkpoint differs from pinned model")
            if (
                model == "e5"
                and info.get("model_sha") != "919cfbe11fbf4f1b9bb321007c46c14feaf84227"
            ):
                raise ValueError("Live E5 revision differs from pinned model")
            if (
                model == "gte"
                and info.get("model_sha") != "8215cf04918ba6f7b6a62bb44238ce2953d8831c"
            ):
                raise ValueError("Live GTE revision differs from pinned model")
            summary["model_identity"][model] = info
        previous = output / "run-identity.json"
        identity = {
            "archive_sha256": prepared["source_archive_sha256"],
            "script_sha256": summary["script_sha256"],
            "variants": args.variants,
            "models": args.models,
            "services": summary["model_identity"],
        }
        recovery = None
        if previous.exists():
            recovery = resume_identity(
                json.loads(previous.read_text(encoding="utf-8")),
                identity,
                output / "recovery-io/evaluate_track1-original.py",
                args.recover_io_from_script_sha256,
            )
        if recovery:
            write_json(output / "io-recovery.json", recovery)
            summary["io_recovery"] = recovery
            print(
                f"{now()} IO recovery verified: scoring and model identities unchanged", flush=True
            )
        write_json(previous, identity)
        if args.engine_root:
            runner.checkpoint(stage="exporting_engine_attributes")
            runner.attributes = export_attributes(
                args.engine_root,
                output,
                [r for suite in ("dev", "test500", "hard240") for r in frames[suite]],
            )
        write_json(output / "summary.json", summary)
        write_readme(output, summary)
        for variant in args.variants:
            summary["results"][variant] = {}
            records_by_suite = {key: {} for key in ("dev", "test500", "hard240")}
            policies_by_model = {}
            for model in args.models:
                for suite in ("dev", "test500", "hard240"):
                    records = runner.measure(frames[suite], suite, model, variant)
                    records_by_suite[suite][model] = records
                    if suite == "dev":
                        policies_by_model[model] = calibrate(frames[suite], records)
                        freeze_policy(
                            output / variant / f"policy-{model}.json",
                            {
                                "calibrated_on": "dev",
                                "dev_sha256": prepared["suites"]["dev"]["sha256"],
                                "policies": policies_by_model[model],
                                "note": "Coverage targets are dev targets; actual held-out coverage can differ.",
                            },
                        )
                    summary["results"][variant].setdefault(suite, {})[model] = runner.report(
                        frames[suite], records, policies_by_model[model]
                    )
                    if model == "e5" and runner.attributes:
                        derived = []
                        for row, record in zip(frames[suite], records):
                            attributes = runner.attributes[row["query_id"]]
                            scores = [
                                score if a["exact"] else max(0.0, min(1.0, score - a["penalty"]))
                                for score, a in zip(record["scores"], attributes)
                            ]
                            order = sorted(
                                range(5), key=lambda i: (not attributes[i]["exact"], -scores[i], i)
                            )
                            derived.append(
                                {
                                    **record,
                                    "scores": scores,
                                    "order": order,
                                    "attribute_details": attributes,
                                }
                            )
                        if suite == "dev":
                            policies_by_model["e5_attributes"] = calibrate(frames[suite], derived)
                            freeze_policy(
                                output / variant / "policy-e5_attributes.json",
                                {
                                    "calibrated_on": "dev",
                                    "policies": policies_by_model["e5_attributes"],
                                },
                            )
                        records_by_suite[suite]["e5_attributes"] = derived
                        write_json(output / variant / f"{suite}-e5_attributes.json", derived)
                        summary["results"][variant][suite]["e5_attributes"] = runner.report(
                            frames[suite], derived, policies_by_model["e5_attributes"]
                        )
                    write_json(output / "summary.json", summary)
                    write_readme(output, summary)
            for suite in ("test500", "hard240"):
                comparisons = {}
                for baseline in ("e5", "e5_attributes", "gte"):
                    if baseline in records_by_suite[suite] and "mmbert" in records_by_suite[suite]:
                        comparisons[f"{baseline}_vs_mmbert"] = compare_paired(
                            frames[suite],
                            records_by_suite[suite][baseline],
                            records_by_suite[suite]["mmbert"],
                            policies_by_model[baseline]["raw"],
                            policies_by_model["mmbert"]["raw"],
                        )
                summary["paired_raw_comparisons"].setdefault(variant, {})[suite] = comparisons
        for model, original in summary["model_identity"].items():
            live = http_json(*MODEL_INFO[model])
            if live != original:
                raise ValueError("Model service identity changed during benchmark")
        summary.update(complete=True, benchmark_valid=True, finished_at=now())
        write_json(output / "summary.json", summary)
        write_readme(output, summary)
        runner.checkpoint(stage="complete", complete=True, benchmark_valid=True)
        print(f"COMPLETE {output}", flush=True)
    except BaseException as error:
        runner.checkpoint(
            stage="failed",
            error_type=type(error).__name__,
            error=str(error),
            failed_requests=runner.status["failed_requests"] + 1,
        )
        raise


if __name__ == "__main__":
    main()
