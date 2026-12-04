# Objective metrics

| Entry | Reported scores | Model |
|---|---|---|
| [01](01_execution_and_tokens/README.md) | VOR, TC, input/cache/thinking tokens, tool calls, runtime | Local output and generation records |
| [02](02_technical_quality/README.md) | TQ | DOVER++ technical head |
| [03](03_visual_aesthetics/README.md) | VA | Aesthetic Predictor V2.5 |
| [04](04_motion_quality/README.md) | MS | AMT-S |
| [05](05_appearance_stability/README.md) | AS | DINOv3 ViT-B/16 |
| [06](06_audio_quality/README.md) | PQ, CU | Audiobox Aesthetics |
| [07](07_speech_naturalness/README.md) | SQ | UTMOSv2 |
| [08](08_audiovisual_synchronization/README.md) | AVS | SyncReward Stage 2 |
| [09](09_audiovisual_correspondence/README.md) | AVC | ImageBind-Huge |

See the [setup guide](SETUP.md) for dependencies and checkpoints. From the repository root,
make a local copy of the [example configuration](../configs/objective.example.json).

```bash
cp evaluation/configs/objective.example.json evaluation/configs/objective.json
```

Edit the model paths in `evaluation/configs/objective.json` before scoring.
Relative model paths resolve from the repository root.

```bash
python evaluation/objective/02_technical_quality/run.py \
  --models my_model --config evaluation/configs/objective.json --device cuda:0
python evaluation/objective/02_technical_quality/run.py \
  --models my_model --config evaluation/configs/objective.json --device cuda:0 --execute
```

Each command runs one metric sequentially over the selected tasks. Independent
metrics can use separate processes and GPUs. Shared hard-cut and silence caches
are keyed by output content. Objective metrics use the original rendered videos.

## Scoring protocols

| Metric | Sampling and aggregation within a video |
|---|---|
| TQ | Nearest real frames at 0, 1, 2, … seconds over the full timeline, without a frame cap. Evaluate 32-frame blocks; repeat only the last frame to pad the final block. Average block raw scores by real duration, then apply `sigmoid((raw - 0.1107) / 0.07355)`. |
| VA | The same full-timeline 1 FPS sampling; mean frame scores. |
| MS | Nearest real frames at 12 FPS; downsize short side to at most 512, without upscaling. Interpolate alternate interior frames using AMT-S. Exclude targets crossing detected hard cuts. Score `1 - mean_RGB_uint8_MAE / 255`. |
| AS | DINOv3 embeddings at full-timeline 1 FPS. Average adjacent cosine similarities, excluding pairs where `left_frame < cut_frame <= right_frame`. Uses the same hard-cut detector and saved cuts as MS. |
| PQ, CU | Mono 16 kHz mixed soundtrack, nonoverlapping 10-second chunks including the short tail. Duration-weighted mean of each axis, reported separately. CE and PC are retained in detailed records. |
| SQ | Expected post-edit speech only. Detected speech is split into nonoverlapping chunks up to 3 seconds, including tails. Short chunks are repeat-padded for inference but weighted by real speech duration. |
| AVS | Full timeline with 4.75-second windows, 2.375-second hop, and a final tail-aligned window. Native video FPS. Each inference uses 18 half-second segments with 0.25-second stride. Mean window scores. |
| AVC | Full timeline in nonoverlapping 2-second clips, including the tail. One real visual sample per started second; repeat a lone tail frame only for model padding. Mono 16 kHz audio is padded to the two-second model input. Duration-weighted raw audio/vision cosine similarity over nonsilent clips. |

Hard cuts use PySceneDetect `ContentDetector`, threshold 27 and minimum scene
length 15 original frames. AS measures within-shot appearance consistency, MS
measures interpolation-based motion quality, and FP assesses reconstruction
fidelity. MS is not applicable below 12 FPS or when no interpolation targets
remain. AS is not applicable when no within-shot frame pairs remain.

TQ uses the specified 1 FPS sampler with the fixed sigmoid parameters 0.1107
and 0.07355. Its spatial-fragment RNG seed is derived from the output path.
Set `seed_key` in `task.json` to that path string when reproducing a run after
relocating media.

## Speech applicability

For SQ, speech-addition operation `S01` is applicable. Otherwise source speech
is detected using packaged Silero VAD, unless `expected_speech` is explicitly set
in `task.json`. Speech-removal operation `S02` needs an explicit post-edit
applicability decision. Optional `speech_windows` specify retained output
intervals; each must be no longer than three seconds. These intervals refer to
the edited result's timeline.

VAD uses threshold 0.6, minimum speech 500 ms, minimum silence 400 ms and 120 ms
context padding. VAD selects speech intervals, and SQ scores their naturalness.
Expected speech missing from the output receives zero; tasks without expected
speech are not applicable.

## Missing media and aggregation

Missing or unreadable outputs receive explicit zero scores for applicable
metrics. No audio track or exact all-channel silence gives zero for PQ, CU,
AVS and AVC. SQ uses its speech applicability rule. ImageBind skips individual
numerically silent clips (RMS at most `1e-7`); wholly silent results receive zero
before inference. Inference and setup errors are recorded with a null score.

Each model mean gives equal weight to applicable tasks, including valid zeros.
Not-applicable values are excluded; uncomputed and error entries are counted
separately. Frame/clip duration weights apply within a video, not across videos.

VOR is 1 when the output passes the ffprobe metadata check and has no confirmed
source-media reuse; otherwise it is 0. TC reports generation output tokens,
including thinking once. Unreported token counters are null.
