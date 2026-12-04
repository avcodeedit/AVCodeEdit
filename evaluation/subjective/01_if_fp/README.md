# IF and FP Judge

The [prompt from supplementary Section C.2](prompt.md) compares the source and edited videos against the editing instruction. One call scores the edit and preservation checklists. The result retains both groups and their modality breakdowns.

```bash
python evaluation/subjective/01_if_fp/run.py --models my_model --execute
```

Omit `--execute` to preview the jobs. Results are saved under `results/IF_FP/`. See the [setup guide](../README.md) for configuration.
