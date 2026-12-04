# Subjective scoring

| Judge | Input | Output |
|---|---|---|
| [IF and FP Judge (C.2)](01_if_fp/prompt.md) | Source and edited videos with sound, editing instruction, both checklists | Yes/No for each question, separate IF and FP scores |
| [Audiovisual Quality Judge (C.3)](03_audiovisual_quality/prompt.md) | Edited video with sound and editing instruction | VP, SI, DQ, AQ, AVT |

The checklist judge receives `checklist_if.json` as `edit_qa` and `checklist_fp.json` as `preservation_qa` in a single request. Its response contains both groups in the original question order. Each group's score is the fraction of Yes answers, reported as a percentage in the aggregate. An empty group has no score. AQA, VQA, and AVQA denote the audio, visual, and audiovisual subsets of each checklist.

The quality judge rates Visual Presentation, Structural Integrity, Dynamic Quality, Audio Quality, and Audio-Video Timing. Overall audiovisual quality is their arithmetic mean. Missing audio or a fully silent result gives zero for AQ and AVT.

## Setup

The paper uses Gemini 4 Argon as the primary evaluation judge.
The transport uses the Gemini-compatible `streamGenerateContent` endpoint.
Copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `JUDGE_MODEL`.
`GEMINI_API_BASE` selects the API root. Use the same judge configuration across
the model outputs being compared.

Videos are submitted as MP4, requesting 2 FPS with the full audio track. The
default settings are temperature 0, 24,000 maximum output tokens, `medium`
thinking level, and a 600-second socket read timeout. Set the thinking level to
a value supported by the judge model.

```bash
python evaluation/subjective/01_if_fp/run.py --models my_model --execute
python evaluation/subjective/03_audiovisual_quality/run.py --models my_model --execute
```

Omit `--execute` to preview the jobs. The judges write per-task records under `results/IF_FP/` and `results/quality/`. Run `python evaluation/tools/aggregate_results.py --inputs inputs --models my_model` to build the summary tables.

`--concurrency` controls parallel requests; its default is 4. The plan reports
the selected tasks and candidate requests. Completed records are cached, and
`--retry-errors` resubmits error records.

## Media and records

Upload preparation uses cached H.264/AAC copies when needed to meet size limits.
Copies retain the full timeline, frame rate, and dimensions, with up to one
padding pixel for odd dimensions. The defaults are 30 MB per video and 35 MB
for a video pair. Set these limits with `--max-video-bytes` and
`--max-total-video-bytes` to match the endpoint. Compression details are saved
with each request.

Each request saves the assembled prompt, generation parameters, raw response
events, parsed answers, and reported usage. Checklist responses must contain
all question IDs in the supplied order, with Yes or No answers.

Missing or invalid outputs receive zero scores on applicable metrics. Scoring and API errors are recorded with
a null score. To evaluate a source-video baseline, place the source at the
result path and run the checklist judge.
