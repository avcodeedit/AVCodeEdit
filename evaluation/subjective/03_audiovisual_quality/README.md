# Audiovisual Quality

Rates VP, SI, DQ, AQ, and AVT from the edited video and soundtrack, using the editing instruction for context. The rubric from supplementary Section C.3 is in
[prompt.md](prompt.md). See [setup](../README.md) for judge configuration
and video inputs.

```bash
python evaluation/subjective/03_audiovisual_quality/run.py --models my_model --execute
```

Omit `--execute` to preview the selected tasks. Results are saved under
`results/quality/`.
