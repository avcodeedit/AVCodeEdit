# Speech Quality (SQ)

UTMOSv2 on applicable post-edit speech, with real-speech-duration weights and no overlapping chunks.

Install `requirements.txt` and prepare the model resources listed in
[setup](../SETUP.md).

Run from the repository root:

```bash
python evaluation/objective/07_speech_naturalness/run.py --models my_model --config evaluation/configs/objective.json --device cuda:0 --execute
```

Omit `--execute` to preview the selected tasks. Results are saved to
`results/utmos/<model>/<sample_id>/result.json` and `scores.csv`.
See the [full protocol](../README.md#scoring-protocols) and
[shared input layout](../../README.md).
