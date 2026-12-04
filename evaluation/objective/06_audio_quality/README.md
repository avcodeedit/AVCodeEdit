# Audio Quality (PQ and CU)

Audiobox Aesthetics on the mixed soundtrack. PQ and CU are separate columns, each duration-weighted over 10-second chunks.

Install `requirements.txt` and prepare the model resources listed in
[setup](../SETUP.md).

Run from the repository root:

```bash
python evaluation/objective/06_audio_quality/run.py --models my_model --config evaluation/configs/objective.json --device cuda:0 --execute
```

Omit `--execute` to preview the selected tasks. Results are saved to
`results/audiobox/<model>/<sample_id>/result.json` and `scores.csv`.
See the [full protocol](../README.md#scoring-protocols) and
[shared input layout](../../README.md).
