"""Local metric models using the benchmark's frame and audio sampling."""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time
from evaluation.common.io import read, write
from evaluation.common.media import FFMPEG, frame_indices, sample_frames

_MODELS = {}


def model_key(name, settings, device):
    return name, json.dumps(settings, sort_keys=True), str(device)


def cuts(video, cache):
    if cache.exists():
        return read(cache)['source_frames']
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector
    import fcntl
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix('.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if cache.exists():
            return read(cache)['source_frames']
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=27, min_scene_len=15))
        manager.detect_scenes(open_video(str(video)), show_progress=False)
        values = sorted({int(start.frame_num) for start, _ in manager.get_scene_list()[1:]})
        from importlib.metadata import version
        write(cache, dict(source_frames=values, detector='ContentDetector', threshold=27, min_scene_len=15,
                          scenedetect_version=version('scenedetect')))
        return values


def aesthetic(video, meta, settings, device):
    import numpy as np
    import torch
    from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip
    key = model_key('aesthetic', settings, device)
    if key not in _MODELS:
        model, processor = convert_v2_5_from_siglip(predictor_name_or_path=settings['checkpoint'],
            encoder_model_name=settings['encoder'], low_cpu_mem_usage=True, trust_remote_code=True)
        _MODELS[key] = model.to(device).eval(), processor
    model, processor = _MODELS[key]
    indices, values = frame_indices(meta), []
    images = iter(sample_frames(video, indices, meta))
    while batch := list(itertools.islice(images, 32)):
        x = processor(images=batch, return_tensors='pt').pixel_values.to(device)
        with torch.inference_mode():
            values.extend(model(x).logits.flatten().float().cpu().tolist())
    return dict(value=float(np.mean(values)), frame_indices=indices, frame_scores=values,
                sampling_fps=1, aggregation='frame mean')


def stability(video, meta, settings, device, cut_cache):
    import numpy as np
    import timm
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from .dino_cut_filter import filter_pairs
    indices = frame_indices(meta)
    if len(indices) < 2:
        return dict(status='not_applicable', value=None, reason='Fewer than two sampled frames')
    key = model_key('dino', settings, device)
    if key not in _MODELS:
        config = read(settings['config'])
        model = timm.create_model(config['architecture'], pretrained=False, num_classes=0,
                                  global_pool=config.get('global_pool', 'avg'))
        model.load_state_dict(load_file(settings['checkpoint']), strict=True)
        cfg = config['pretrained_cfg']
        transform = timm.data.create_transform(input_size=cfg['input_size'], interpolation=cfg['interpolation'],
            mean=cfg['mean'], std=cfg['std'], crop_pct=cfg['crop_pct'], crop_mode=cfg['crop_mode'], is_training=False)
        _MODELS[key] = model.to(device).eval(), transform
    model, transform = _MODELS[key]
    features = []
    images = iter(sample_frames(video, indices, meta))
    while batch := list(itertools.islice(images, 64)):
        x = torch.stack([transform(im) for im in batch]).to(device)
        with torch.inference_mode():
            features.append(F.normalize(model(x).float(), dim=-1).cpu())
    f = torch.cat(features)
    values = (f[1:] * f[:-1]).sum(-1).tolist()
    cut_frames = cuts(video, cut_cache)
    result = filter_pairs(indices, values, cut_frames)
    return dict(result, frame_indices=indices, adjacent_cosines=values,
                cut_frames=cut_frames, sampling_fps=1)


def motion(video, meta, settings, device, cut_cache):
    from . import motion as engine
    key = model_key('motion', settings, device)
    if key not in _MODELS:
        engine.configure(settings)
        _MODELS[key] = engine.load_model(device)
    original = engine.detect_hard_cuts
    engine.detect_hard_cuts = lambda path: (cuts(path, cut_cache), 0.)
    try:
        result = engine.score_video(_MODELS[key], Path(video), device, batch_size=8, target_fps=12, short_side=512)
    except ValueError as error:
        if 'no valid interpolation targets' in str(error) or 'below requested' in str(error):
            return dict(status='not_applicable', value=None, reason=str(error))
        raise
    finally:
        engine.detect_hard_cuts = original
    return dict(result, value=result['motion_smoothness'])


def audiobox(audio_path, settings, device):
    import numpy as np
    import soundfile as sf
    import torch
    from audiobox_aesthetics.infer import initialize_predictor
    key = model_key('audiobox', settings, device)
    if key not in _MODELS:
        predictor = initialize_predictor(settings['checkpoint'])
        predictor.device = torch.device(device)
        predictor.model = predictor.model.to(device)
        _MODELS[key] = predictor
    predictor = _MODELS[key]
    audio, sr = sf.read(audio_path, dtype='float32')
    windows, weights = [], []
    for start in range(0, len(audio), 10 * sr):
        chunk = audio[start:start + 10 * sr]
        windows.append({'path': torch.from_numpy(chunk).unsqueeze(0), 'sample_rate': sr})
        weights.append(len(chunk) / sr)
    if not windows:
        return dict(status='not_applicable', value=None, reason='Empty audio')
    predictions = []
    for start in range(0, len(windows), 4):
        predictions.extend(predictor.forward(windows[start:start + 4]))
    axes = {axis: float(np.average([v[axis] for v in predictions], weights=weights))
            for axis in ('CE', 'CU', 'PC', 'PQ')}
    return dict(axes=axes, value=None, window_scores=predictions, window_durations_s=weights,
                aggregation='duration-weighted mean', columns={'PQ': axes['PQ'], 'CU': axes['CU']})


def utmos(audio_path, windows, settings, device, work):
    import soundfile as sf
    import torch
    import numpy as np
    import utmosv2
    from .speech_windows import prepare_crop, duration_weighted_mean
    key = model_key('utmos', settings, device)
    if key not in _MODELS:
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        _MODELS[key] = utmosv2.create_model(pretrained=True, config='fusion_stage3', fold=0,
            checkpoint_path=Path(settings['checkpoint']), device=device)
    model = _MODELS[key]
    audio, sr = sf.read(audio_path, dtype='float32')
    scores, durations = [], []
    for i, window in enumerate(windows):
        crop, detail = prepare_crop(audio, sr, window)
        path = work / ('speech_' + str(i) + '.wav')
        sf.write(path, crop, sr, subtype='FLOAT')
        value = float(model.predict(input_path=str(path), num_workers=0, num_repetitions=1,
                                    remove_silent_section=False, verbose=False))
        scores.append(dict(window, **detail, value=value))
        durations.append(detail['valid_duration_s'])
    return dict(value=duration_weighted_mean([s['value'] for s in scores], durations),
                speech_windows=scores, aggregation='detected-speech-duration-weighted mean')


def sync_windows(duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid duration')
    if duration <= 4.75:
        return [dict(start_s=0., end_s=duration)]
    starts, current = [], 0.
    while current <= duration - 4.75 + 1e-6:
        starts.append(current)
        current += 2.375
    if starts[-1] < duration - 4.75 - 1e-5:
        starts.append(duration - 4.75)
    return [dict(start_s=left, end_s=min(duration, left + 4.75)) for left in starts]


def synchronization(video, meta, settings, device, work):
    import subprocess
    import numpy as np
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, settings['repo'])
    from syncreward.data import load_av
    from syncreward.model import build_reward_model, load_processor, prepare_inputs, processor_sample_rate
    key = model_key('sync', settings, device)
    if key not in _MODELS:
        processor = load_processor(settings['encoder'])
        model = build_reward_model(settings['encoder'], checkpoint=settings['checkpoint'], num_segments=18)
        _MODELS[key] = model.to(device).eval(), processor
    model, processor = _MODELS[key]
    sr = processor_sample_rate(processor)
    cfg = SimpleNamespace(num_segments=18, segment_duration=.5, segment_stride=.25)
    values = []
    for i, window in enumerate(sync_windows(meta['duration_s'])):
        crop = work / ('sync_' + str(i) + '.mkv')
        subprocess.run([FFMPEG, '-v', 'error', '-nostdin', '-y', '-ss', str(window['start_s']),
            '-i', str(video), '-t', str(window['end_s'] - window['start_s']),
            '-map', '0:v:0', '-map', '0:a:0', '-c:v', 'libx264', '-preset', 'ultrafast',
            '-crf', '0', '-threads', '2', '-c:a', 'pcm_f32le', str(crop)], capture_output=True, check=True)
        frames, fps, audio = load_av(str(crop), sr)
        inputs = prepare_inputs(processor, {'video': [frames], 'audio': [audio], 'fps': [fps]}, cfg, 'center', device)
        context = torch.autocast('cuda', dtype=torch.bfloat16) if str(device).startswith('cuda') else __import__('contextlib').nullcontext()
        with torch.inference_mode(), context:
            value = float(model(inputs).float()[0])
        values.append(dict(window, value=value, padded_short_window=window['end_s'] - window['start_s'] < 4.75))
        crop.unlink(missing_ok=True)
        del inputs, frames, audio
    return dict(value=float(np.mean([v['value'] for v in values])), window_scores=values,
                aggregation='window mean', window_s=4.75, window_hop_s=2.375)
