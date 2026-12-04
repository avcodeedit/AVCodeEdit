# Technical Quality (TQ)

DOVER++ technical head, full-timeline 1 FPS, 32-frame blocks and duration-weighted raw aggregation.

Install `requirements.txt` and prepare the model resources listed in
[setup](../SETUP.md).

Run from the repository root:

```bash
python evaluation/objective/02_technical_quality/run.py --models my_model --config evaluation/configs/objective.json --device cuda:0 --execute
```

Omit `--execute` to preview the selected tasks. Results are saved to
`results/tq/<model>/<sample_id>/result.json` and `scores.csv`.
See the [full protocol](../README.md#scoring-protocols) and
[shared input layout](../../README.md).
