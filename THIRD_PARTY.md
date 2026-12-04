# Third-party models and software

AVCodeEdit's original evaluation code is licensed under Apache-2.0. Third-party
software, model weights, and compatibility patches retain their upstream
licenses. Dataset annotations and checklists use CC BY-NC 4.0.

The evaluation adapters use DOVER++, Aesthetic Predictor V2.5, AMT-S through
VBench, DINOv3, Audiobox Aesthetics, UTMOSv2, SyncReward and ImageBind.
Repository revisions and checkpoint sources are listed in
[metric setup](evaluation/objective/SETUP.md).

Install the metric libraries and obtain their weights from the sources listed
in the setup guide. Each resource follows its upstream license and access terms.

The included ImageBind compatibility patch follows ImageBind's
[CC BY-NC-SA 4.0 license](https://github.com/facebookresearch/ImageBind/blob/53680b02d7e37b19b124fa37bae4b6c98c38f5be/LICENSE).
The TQ and MS adapters are adapted from the
[Code2Video-Compass evaluation implementation](https://github.com/code2video-compass/Code2Video-Compass),
licensed under Apache-2.0. The sampling and aggregation used here are specified
in the [metric protocols](evaluation/objective/README.md#scoring-protocols).

This code also uses FFmpeg, PyTorch, OpenCV, PySceneDetect, Pillow, PyArrow and
the model libraries named in the per-metric requirements. Consult their original
projects for license terms and citations when using the corresponding metrics.
