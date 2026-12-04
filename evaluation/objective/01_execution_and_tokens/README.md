# Execution and token records

VOR checks video-output availability. TC, runtime, and tool calls are read from the generation records.

Run from the repository root:

```bash
python evaluation/objective/01_execution_and_tokens/run.py --models my_model --execute
```

Omit `--execute` to preview the selected tasks. Results are saved to
`results/operational/<model>/<sample_id>/result.json` and `scores.csv`.
See the [full protocol](../README.md#scoring-protocols) and
[shared input layout](../../README.md).
