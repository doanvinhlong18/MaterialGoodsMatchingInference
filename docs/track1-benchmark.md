# Track 1 benchmark

`scripts/evaluate_track1.py` evaluates the original five-candidate groups in the pinned
`materialgoods-mmbert-self-training.zip`, preserving SELECT and NONE. The source ZIP,
each source Parquet file, and each served model identity are checked. No model is trained.

The default comparison calls the local mmBERT, E5, and GTE services sequentially.
With `--engine-root`, an additional baseline applies the actual compiled Engine attribute
validator's penalties and exact protection to E5 cosine scores on the same shortlist.
This baseline is **not** the full BM25/vector/RRF production pipeline. Track 2 is separate.

```powershell
uv run --locked --with pyarrow==26.0.1 python scripts/evaluate_track1.py --archive "$env:USERPROFILE\Downloads\materialgoods-mmbert-self-training.zip" --output reports/track1-<run> --engine-root D:/Work/MaterialGoodsMatchingEngine
```

The runner evaluates both full query units and missing query units. Candidate units remain
available in both variants. E5 uses `query:`/`passage:` prefixes; GTE receives raw scores;
mmBERT uses its six-class softmax with the served checkpoint's original preprocessing.

For each model/variant, NONE and acceptance thresholds are fitted only on dev and saved
before scoring either test suite. `precision98` maximizes dev coverage subject to observed
dev SELECT precision >=98%; it does not establish a production precision guarantee.
Coverage10/25/50 thresholds also come from dev; actual held-out coverage may differ.
At fixed thresholds, NONE/REVIEW are abstentions. Correct NONE is not counted as auto-fill.

Reports include raw six-class decision accuracy, conditional candidate ranking, SELECT
precision, auto-fill risk, wrong fills per query, coverage, NONE recall/precision, difficulty
slices, measured train/dev overlap exclusions, source-component clustered bootstrap CIs,
and Wilson intervals (which assume independent trials). McNemar results are descriptive
paired tests on raw correctness; they are not tests on selective-risk ratios.

`status.json` reports progress; JSONL results flush after every group. `summary.json`
and `README.md` are checkpointed as suites finish. A run is complete only when both
`complete` and `benchmark_valid` are true. HTTP/model errors fail the run, rather than
silently substituting another model. To resume a stopped run, repeat the same command
with `--resume`; source, script, options and service identities must match.

Latency is sequential scoring time, with a shared E5 embedding cache. It does not measure
production throughput, full API latency, or the attribute export's CPU cost. Test500 labels
are provisional LLM labels and Hard240 is synthetic; human-reviewed production gold is
still needed for rollout decisions.

Use `--prepare-only` to verify and export data without querying models. All generated
datasets, predictions and logs belong under the Git-ignored `reports/` directory.

Windows metadata writes retry transient sharing locks. Progress updates are throttled;
if atomic status replacement remains blocked, the runner updates the existing status
file or `status-latest.json` without aborting inference. Prediction checkpoints and
result manifests remain strict writes.

An IO-only runner repair can resume an older checkpoint with
`--recover-io-from-script-sha256 <original-sha>` together with `--resume`. This requires
the matching original script at `recovery-io/evaluate_track1-original.py`; an AST
fingerprint verifies unchanged data conversion, scoring, calibration, metrics and
measurement methods. Dataset, model identities and run options must still match.
The recovery is recorded in `io-recovery.json`. Existing dev policies cannot be changed.
