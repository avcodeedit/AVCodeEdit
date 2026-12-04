<p align="center">
  <img src="assets/avcodeedit.svg" width="400" alt="AVCodeEdit logo">
</p>

<h1 align="center">Benchmarking Coding Agents on Audio-Video Editing</h1>
<p align="center">Zhenghan Chen, Zekai Shao, Leting Cheng, Xin Lin, and Siming Chen</p>
<p align="center">
  <a href="https://avcodeedit.github.io"><img src="https://img.shields.io/badge/Homepage-AVCodeEdit-16837c.svg?style=flat-square" alt="Homepage: AVCodeEdit"></a>
  <a href="https://github.com/avcodeedit/AVCodeEdit"><img src="https://img.shields.io/badge/GitHub-AVCodeEdit-181717.svg?style=flat-square&amp;logo=github&amp;logoColor=white" alt="GitHub: AVCodeEdit"></a>
  <a href="https://huggingface.co/datasets/avcodeedit/AVCodeEdit"><img src="https://img.shields.io/badge/Hugging%20Face-AVCodeEdit-ffd21f.svg?style=flat-square&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face: AVCodeEdit"></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20license-Apache--2.0-337ab7.svg?style=flat-square" alt="Code license: Apache-2.0"></a>
  <a href="DATA_LICENSE"><img src="https://img.shields.io/badge/Data%20license-CC%20BY--NC%204.0-337ab7.svg?style=flat-square" alt="Data license: CC BY-NC 4.0"></a>
</p>

## 🎉 What's New

- [2026.12] 📣 AVCodeEdit [dataset](https://huggingface.co/datasets/avcodeedit/AVCodeEdit) and [codebase](https://github.com/avcodeedit/AVCodeEdit) are released.
- [2026.11] 🎉 The AVCodeEdit paper is now on [arXiv](https://arxiv.org/abs/2611.41298)!

## 🎏 Introduction

AVCodeEdit evaluates coding agents on audio-video editing. Each task provides a
source video and an editing instruction. The agent writes a program that
reconstructs the full timeline, applies the requested changes, and preserves
unedited subjects, actions, camera behavior, speech, music, and sound effects.

<p align="center">
  <a href="assets/figures/editing-cases.jpg"><img src="assets/figures/editing-cases.jpg" width="100%" alt="Ten AVCodeEdit examples pairing source frames, editing instructions, and rendered results"></a>
</p>
<p align="center"><sub>Representative edits across attributes, replacement, scene, visual effects, style, addition, removal, action, information, and camera behavior.</sub></p>

- **1,026 tasks**, **3,024 editing goals**, and **35,048 checklist questions**: **9,619 IF** and **25,429 FP**.
- **11 source categories** and **28 subtypes**, covering motion graphics, animation, 3D scenes, and real-world footage.
- **38 editing operations** across joint audio-video, video-only, non-speech audio, and speech editing.
- **205 fixed evaluation tasks**, with objective metrics and subjective scoring.

The **evaluation code and scoring prompts** are provided here. See
[Hugging Face](https://huggingface.co/datasets/avcodeedit/AVCodeEdit) for the task
tables and the [project homepage](https://avcodeedit.github.io) for
examples and results.

## 📚 Dataset

| Task set | Tasks | Checklist questions |
|---|---:|---:|
| `all` | 1,026 | 35,048 |
| `test` | 205 | 6,612 |

`test` is a fixed subset of `all`. Both tables have 26 columns, including the
editing instruction, source URLs, audiovisual event annotations, complexity
labels, goals, and separate IF (`edit_qa`) and FP (`preservation_qa`) checklists.
Use `test` for the fixed evaluation.

<p align="center">
  <a href="assets/figures/data-construction.jpg"><img src="assets/figures/data-construction.jpg" width="100%" alt="AVCodeEdit data construction from source collection and event annotation to editing instructions and checklists"></a>
</p>
<p align="center"><sub>Source videos are collected and annotated with visual and sound events. Editing instructions and checklists cover the requested changes and content that should remain unchanged.</sub></p>

### Editing coverage

<p align="center">
  <a href="assets/figures/edit_taxonomy.jpg"><img src="assets/figures/edit_taxonomy.jpg" width="70%" alt="Taxonomy of 38 joint audio-video, video-only, non-speech audio, and speech editing operations"></a>
</p>

Tasks combine local and global changes and can include multiple editing goals.
The taxonomy covers changes to appearance, scene, motion, camera behavior,
timing, speech, sound, and audiovisual relationships.

### Source diversity

<p align="center">
  <a href="assets/figures/data.jpg"><img src="assets/figures/data.jpg" width="100%" alt="Task and source distributions across complexity, categories, editing goals, styles, subjects, sound, motion, events, and duration"></a>
</p>

Source annotations describe five reconstruction complexity axes: construction,
dynamic animation, state dependency, audio reconstruction, and audio-video
relationships. Editing difficulty is annotated separately.

## 🧭 Evaluation

The code is organized into two parts:

| Part | Contents |
|---|---|
| [Objective metrics](evaluation/objective/README.md) | Execution and tokens, visual quality, motion, appearance stability, audio quality, speech naturalness, audiovisual synchronization and correspondence |
| [Subjective scoring](evaluation/subjective/README.md) | Instruction Following (IF), Fidelity Preservation (FP), and five audiovisual quality ratings |

The two subjective judges follow supplementary Sections C.2 and C.3. The first scores both checklists in one call and reports IF and FP separately. The second rates the edited video and its soundtrack.

The workflow is:

1. Load the task table and prepare its source videos using the supplied URLs.
2. Run a coding agent with each source and editing instruction. Keep its complete rendered result and generation usage records.
3. Prepare the [local input layout](evaluation/README.md) using the dataset's `sample_id`. Include attempted tasks without an output.
4. Run the objective metrics and subjective scorers, then aggregate the per-task scores.

### Objective metrics

| Entry | Metric(s) | Model / input |
|---|---|---|
| [01 · Execution and tokens](evaluation/objective/01_execution_and_tokens/README.md) | VOR, TC, runtime, tool calls | Rendered outputs and generation records |
| [02 · Technical quality](evaluation/objective/02_technical_quality/README.md) | TQ | DOVER++ technical head |
| [03 · Visual aesthetics](evaluation/objective/03_visual_aesthetics/README.md) | VA | Aesthetic Predictor V2.5 |
| [04 · Motion smoothness](evaluation/objective/04_motion_quality/README.md) | MS | AMT-S |
| [05 · Appearance stability](evaluation/objective/05_appearance_stability/README.md) | AS | DINOv3, excluding pairs across hard cuts |
| [06 · Audio quality](evaluation/objective/06_audio_quality/README.md) | PQ, CU | Audiobox Aesthetics |
| [07 · Speech quality](evaluation/objective/07_speech_naturalness/README.md) | SQ | UTMOSv2 |
| [08 · Audiovisual synchronization](evaluation/objective/08_audiovisual_synchronization/README.md) | AVS | SyncReward Stage 2 |
| [09 · Audiovisual correspondence](evaluation/objective/09_audiovisual_correspondence/README.md) | AVC | ImageBind-Huge |

### Subjective scoring

| Judge prompt | Inputs | Scores |
|---|---|---|
| [C.2 · IF and FP Judge](evaluation/subjective/01_if_fp/prompt.md) | Editing instruction, source video, edited video, both checklists | IF and FP, each split by audio, visual, and audiovisual questions |
| [C.3 · Audiovisual Quality Judge](evaluation/subjective/03_audiovisual_quality/prompt.md) | Editing instruction and edited video with its soundtrack | VP, SI, DQ, AQ, AVT |

See the [judge setup guide](evaluation/subjective/README.md) for commands and result files.

## 🚀 Quick Start

Use Linux, Python 3.10 or newer, and FFmpeg/ffprobe. Install the shared input
dependencies from the repository root. Each objective metric documents its own
model dependencies.

```bash
python -m pip install -r requirements.txt
python evaluation/tools/prepare_inputs.py \
  --table /path/to/test/tasks/data-00000-of-00001.parquet \
  --source-root /path/to/source_videos
```

Place each generated result at `generated/<model>/<sample_id>/final.mp4`.
Prepare the task population and generation records using the
[input layout](evaluation/README.md).

```bash
# Inspect the planned jobs without scoring.
python evaluation/objective/02_technical_quality/run.py --models my_model
python evaluation/subjective/01_if_fp/run.py --models my_model
python evaluation/subjective/03_audiovisual_quality/run.py --models my_model
```

Add `--execute` to run scoring. Configure the judge model and API credentials
for subjective scoring as described in the [setup guide](evaluation/subjective/README.md).

```bash
python evaluation/tools/aggregate_results.py --inputs inputs --models my_model
```

Per-task scores, model means, and coverage counts are saved to `results/summary/`.

The [protocols](evaluation/objective/README.md#scoring-protocols),
[judge setup](evaluation/subjective/README.md), and
[third-party sources](THIRD_PARTY.md) describe the models and aggregation rules.

## Citation

If you find AVCodeEdit useful, please consider citing our work:

```bibtex
@misc{chen2026avcodeeditbenchmarkingcodingagents,
  title = {AVCodeEdit: Benchmarking Coding Agents on Audio-Video Editing},
  author = {Zhenghan Chen and Zekai Shao and Leting Cheng and Xin Lin and Siming Chen},
  year = {2026},
  eprint = {2611.41298},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2611.41298}
}
```

## 💬 Contact

For questions about AVCodeEdit, contact
[chenzh26@m.fudan.edu.cn](mailto:chenzh26@m.fudan.edu.cn).

## 📌 License

The evaluation code is licensed under [Apache-2.0](LICENSE). Dataset annotations
and checklists are licensed under [CC BY-NC 4.0](DATA_LICENSE).
Source videos, third-party software, and model weights retain their respective
rights and licenses.

## Third-party Resources

Metric software and weights follow their respective upstream licenses. See
[third-party sources](THIRD_PARTY.md) for the models used by the evaluation code.
