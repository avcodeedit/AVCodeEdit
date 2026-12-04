# Evaluation inputs and results

Run the examples from the repository root. The scorers share this layout:

```text
inputs/
  <sample_id>/
    task.json
    instruction.txt
    checklist_if.json
    checklist_fp.json
    source.mp4
generated/
  <model>/<sample_id>/
    final.mp4
    usage.json          # optional, provider-reported usage
    run.json            # optional, runtime and tool-call counts
results/
  <metric>/<model>/<sample_id>/result.json
```

[prepare_inputs.py](tools/prepare_inputs.py) reads the IF (`edit_qa`) and FP
(`preservation_qa`) checklists from a local Parquet or JSONL task table, preserving
question text, IDs, metadata, and order. With `--source-root`, it links either
`<source-root>/<sample_id>.mp4` or `<source-root>/<sample_id>/source.mp4`.

```bash
python evaluation/tools/prepare_inputs.py --table /path/to/tasks.parquet \
  --inputs inputs --source-root /path/to/source_videos
```

Select one task table: `all` contains the full dataset, and `test` contains the
fixed evaluation subset. The prepared inputs define the evaluation population,
including attempted tasks with missing outputs.

All entry points accept `--inputs`, `--outputs`, `--results`, `--models`,
`--samples`, and `--limit`. The limit selects that many task directories in
sample-ID order, per model. Commands default to planning only. `--execute`
starts scoring; `--retry-errors` explicitly retries cached scoring errors.
Results are cached by input content and scoring configuration. Individual
records are stored under `records/`.

## Generation records

`usage.json` may contain a provider's raw usage object or a normalized object:

```json
{
  "normalized": {
    "input_tokens": 10000,
    "cached_input_tokens": 8000,
    "cache_write_tokens": null,
    "output_tokens": 2000,
    "thinking_tokens": 500,
    "total_tokens": 12000,
    "thinking_included_in_output": true
  }
}
```

Generation usage is reported per run. Output tokens include thinking once;
unreported counters are `null`. For runs with several API requests, normalize
each request and sum its counters. Judge usage is stored with the judge responses.

An optional `run.json` can contain:

```json
{"runtime_seconds": 3600, "tool_calls": 80, "source_reuse_confirmed": false}
```

Set `source_reuse_confirmed` to `true` for a confirmed source-media reuse
violation. Quality and checklist scores are then zero; token, tool-call, and
runtime records retain their measured values.

## Aggregation

```bash
python evaluation/tools/aggregate_results.py --inputs inputs --models my_model
```

The checklist judge writes both groups to `results/IF_FP/<model>/<sample_id>/result.json`. Aggregation uses one current result per model/task pair. Model means average
numeric task scores with equal weight. Checklist scores average questions
within each task, then tasks within each model. AQA, VQA, and AVQA are also
reported separately, averaging tasks with applicable questions. VOR, IF and
FP are reported as percentages. Overall audiovisual quality is the unweighted
mean of VP, SI, DQ, AQ and AVT for each video, averaged across tasks.

Valid zeros are included in means. Not-applicable values are excluded; missing,
error, and stale records are counted in `coverage.csv`. The output files are
`per_sample.csv`, `model_means.csv`, `coverage.csv`, and `summary.json`.

Objective inference can run in different Python environments, one metric per
process. Direct results to distinct metric folders when running in parallel.
