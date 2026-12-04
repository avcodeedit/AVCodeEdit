# Audiovisual Correspondence (AVC)

ImageBind-Huge raw audio/vision cosine similarity over the full timeline, duration-weighted across two-second clips.

Install `requirements.txt` and prepare the model resources listed in
[setup](../SETUP.md).

Run from the repository root:

```bash
python evaluation/objective/09_audiovisual_correspondence/run.py --models my_model --config evaluation/configs/objective.json --device cuda:0 --execute
```

Omit `--execute` to preview the selected tasks. Results are saved to
`results/av_alignment/<model>/<sample_id>/result.json` and `scores.csv`.
See the [full protocol](../README.md#scoring-protocols) and
[shared input layout](../../README.md).
