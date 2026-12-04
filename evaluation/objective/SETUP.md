# Metric dependencies and checkpoints

Install the shared input dependencies from the root `requirements.txt`, then
install each metric's dependencies in a suitable environment. Use a
CUDA-compatible PyTorch build. FFmpeg and ffprobe must be on `PATH`, or set
`FFMPEG` and `FFPROBE` explicitly.

Place third-party repositories under `third_party/` and weights under
`checkpoints/`, or edit their paths in your objective configuration. The example
configuration records checkpoint hashes; the runner checks those hashes when
the corresponding file is present. Prepare the repositories, weights, and auxiliary
backbones before scoring, including UTMOSv2's SSL backbones.

| Metric | Python dependencies | Repository / weight source |
|---|---|---|
| TQ | PyTorch, torchvision, NumPy, OpenCV, PyYAML and DOVER dependencies | [DOVER](https://github.com/VQAssessment/DOVER), commit `f1ddc96215bc7fbcf8f315c65d47905f339c3419`; `DOVER_plus_plus.pth` and `dover.yml` |
| VA | `aesthetic-predictor-v2-5==2024.12.18.1` and its dependencies | [Aesthetic Predictor V2.5](https://github.com/discus0434/aesthetic-predictor-v2-5); predictor checkpoint and local [SigLIP SO400M/14-384](https://huggingface.co/google/siglip-so400m-patch14-384) encoder |
| MS | PyTorch, OpenCV, PyYAML, SciPy, einops, PySceneDetect and VBench AMT dependencies | [VBench](https://github.com/Vchitect/VBench), commit `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`; [AMT-S checkpoint](https://huggingface.co/lalala125/AMT/resolve/31d0420ef7788f6dc22aad3445148705007141bb/amt-s.pth) |
| AS | PyTorch, torchvision, `timm>=1.0.27`, safetensors, OpenCV, PySceneDetect | [DINOv3 ViT-B/16](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m), revision `c6a5fb7d12bbd3cf3b0079253141c3332aaed7da`; keep `config.json` and `model.safetensors` together |
| PQ, CU | `audiobox-aesthetics==0.0.4`, PyTorch, torchaudio, soundfile | [Audiobox Aesthetics](https://huggingface.co/facebook/audiobox-aesthetics), revision `9b1dd8e5df9af7216e836a98974fe3b82c56ded6`; `checkpoint.pt` |
| SQ | `utmosv2==1.3.0`, soundfile, faster-whisper with packaged Silero VAD | [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2), commit `14a281c6072d6fad2bf31f992ed2e60304400075`; [weights](https://huggingface.co/sarulab-speech/UTMOSv2), revision `506474f2b33dc77c234d668cc419be1861899cad`, `fusion_stage3/fold0_s42_best_model.pth`; provision its SSL backbones too |
| AVS | A dedicated environment matching [SyncReward requirements](https://github.com/WeChatCV/SyncReward/blob/f29fbdc2bb2dd3d59644ffd3c60d207dd3e62615/requirements.txt): torch/torchaudio 2.6.0, torchcodec 0.2.1, transformers 5.1.0 | [SyncReward](https://github.com/WeChatCV/SyncReward), commit `f29fbdc2bb2dd3d59644ffd3c60d207dd3e62615`; [Stage 2 weights](https://huggingface.co/Guan123/SyncReward), revision `04bc7701da8d8466c7b3aa2dec22a2a5051e6f0a`, subdirectory `syncreward-stage2`; local [PE-AV-Large](https://huggingface.co/facebook/pe-av-large) |
| AVC | PyTorch, torchvision, torchaudio, pytorchvideo, iopath, einops, timm and ImageBind dependencies | [ImageBind](https://github.com/facebookresearch/ImageBind), commit `53680b02d7e37b19b124fa37bae4b6c98c38f5be`; [ImageBind-Huge checkpoint](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth) |

Install each upstream project's own requirements or package as appropriate; a
per-metric `requirements.txt` lists the adapter's direct dependencies. Use a
consistent environment across models for any given metric.

## ImageBind compatibility patch

Apply the included patch to the pinned repository before using the memory-efficient
meta-device loader:

```bash
git -C third_party/ImageBind apply \
  ../../evaluation/objective/patches/imagebind_compatibility.patch
```

The patch enables lazy imports and constructs the drop-path schedule on CPU
for meta-device model loading.

## Reproducibility

Results record content hashes of configured checkpoints, source code and relevant
installed package versions in their cache identity. Keep the model configuration,
environment and original media with your evaluation. Use local model paths;
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` can help detect missing auxiliary
resources before a fully offline run.
