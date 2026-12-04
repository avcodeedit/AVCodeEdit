# Visual Aesthetics (VA)

Aesthetic Predictor V2.5, full-timeline 1 FPS and the mean frame score.

Install `requirements.txt` and prepare the model resources listed in
[setup](../SETUP.md).

Run from the repository root:

```bash
python evaluation/objective/03_visual_aesthetics/run.py --models my_model --config evaluation/configs/objective.json --device cuda:0 --execute
```

Omit `--execute` to preview the selected tasks. Results are saved to
`results/v_aes/<model>/<sample_id>/result.json` and `scores.csv`.
See the [full protocol](../README.md#scoring-protocols) and
[shared input layout](../../README.md).
