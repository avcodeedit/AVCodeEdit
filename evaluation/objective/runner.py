"""Run one objective metric over the declared task/model population."""
from __future__ import annotations
import argparse
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time
from evaluation.common.dataset import jobs
from evaluation.common.io import digest, file_digest, read, write, write_csv
from evaluation.common.media import probe, decode_audio, exact_silence
from evaluation.common.usage import normalize
from evaluation.common.policy import source_reuse_confirmed

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = {'tq': 'dover', 'v_aes': 'aesthetic', 'motion': 'motion', 'stability': 'dinov3',
            'audiobox': 'audiobox', 'utmos': 'utmos', 'av_sync': 'syncreward', 'av_alignment': 'imagebind'}


def load_settings(path):
    raw = read(path)
    result = {}
    for key, entry in raw.items():
        result[key] = dict(entry)
        for field in ('repo', 'config', 'checkpoint', 'encoder'):
            if field in entry:
                p = Path(os.path.expandvars(entry[field])).expanduser()
                result[key][field] = str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    return result


def model_fingerprint(settings):
    paths = set()
    for name in ('checkpoint', 'config', 'encoder'):
        if name not in settings:
            continue
        p = Path(settings[name])
        if p.is_file():
            paths.add(p)
        elif p.is_dir():
            paths.update(q for q in p.rglob('*') if q.is_file()
                         and q.suffix in ('.json', '.yaml', '.yml', '.pth', '.pt', '.bin', '.safetensors'))
    return {str(p): file_digest(p) for p in sorted(paths)}


def code_manifest():
    paths = list((ROOT / 'evaluation/objective').rglob('*.py')) + list((ROOT / 'evaluation/common').glob('*.py'))
    packages = {}
    for name in ('torch', 'torchvision', 'timm', 'numpy', 'opencv-python', 'scenedetect', 'transformers',
                 'aesthetic-predictor-v2-5', 'audiobox-aesthetics', 'utmosv2', 'faster-whisper'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(code={str(p.relative_to(ROOT)): file_digest(p) for p in paths}, packages=packages)


def vad_for(video, cache):
    from evaluation.objective.engines.speech_detection import detect
    if cache.exists():
        return read(cache)
    meta = probe(video)
    if not meta['has_audio']:
        result = dict(speech_windows=[], speech_duration_s=0.)
    else:
        audio = decode_audio(video, cache.with_suffix('.wav'))
        result = detect(audio)
    write(cache, result)
    return result


def expected_speech(job, scratch):
    explicit = job['task'].get('expected_speech')
    if isinstance(explicit, bool):
        return explicit
    operations = {g.get('operation_id', g.get('primary_operation')) for g in job['task'].get('goals', [])}
    if 'S02' in operations:
        raise ValueError('Speech-removal tasks require explicit expected_speech in task.json; speech_windows are optional')
    if 'S01' in operations:
        return True
    if not job['source'].is_file():
        raise ValueError('UTMOS applicability requires the source video or explicit expected_speech')
    source_id = file_digest(job['source'])
    result = vad_for(job['source'], scratch / ('source_' + source_id + '.json'))
    return bool(result['speech_windows'])


def zero(metric, reason):
    result = dict(status='completed', value=0.0, measurement_performed=False, penalty=reason)
    if metric == 'audiobox':
        result.update(value=None, columns={'PQ': 0., 'CU': 0.})
    return result


def compute(metric, job, settings, args, scratch, shared):
    if metric == 'operational':
        usage = normalize(read(job['usage'])) if job['usage'].exists() else {}
        available = False
        if job['result'].is_file():
            try:
                probe(job['result'])
                available = not source_reuse_confirmed(job)
            except Exception:
                pass
        run = read(job['run']) if job['run'].exists() else {}
        return dict(status='completed', value=None, columns={'VOR': int(available), 'TC': usage.get('output_tokens')},
                    usage=usage, tool_calls=run.get('tool_calls'), runtime_seconds=run.get('runtime_seconds'),
                    output_exists=job['result'].is_file(), validation='ffprobe stream metadata')
    if source_reuse_confirmed(job):
        return zero(metric, 'confirmed_source_media_reuse')
    if metric == 'utmos':
        eligible = expected_speech(job, shared)
        if not eligible:
            return dict(status='not_applicable', value=None, reason='No speech is expected after the edit')
    if not job['result'].is_file():
        return zero(metric, 'missing_output')
    try:
        meta = probe(job['result'])
    except Exception as error:
        return dict(zero(metric, 'unreadable_output'), decode_error=str(error)[:500])
    if metric in ('audiobox', 'utmos', 'av_sync', 'av_alignment'):
        if not meta['has_audio']:
            return zero(metric, 'missing_audio')
        silence_file = shared / 'silence.json'
        if not silence_file.exists():
            write(silence_file, dict(exact_silence=exact_silence(job['result'])))
        if read(silence_file)['exact_silence']:
            return zero(metric, 'silent_audio')
    if metric == 'utmos':
        detected = vad_for(job['result'], shared / 'output_speech.json')
        windows = job['task'].get('speech_windows', detected['speech_windows'])
        if not windows:
            return zero(metric, 'expected_speech_not_detected')
    for field in ('checkpoint', 'config', 'repo', 'encoder'):
        if field in settings and not Path(settings[field]).exists():
            raise FileNotFoundError('Missing ' + field + ': ' + settings[field])
    import numpy as np
    import torch
    random.seed(4217)
    np.random.seed(4217)
    torch.manual_seed(4217)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.cuda.set_device(device)
    from evaluation.objective.engines import measure
    if metric == 'tq':
        from evaluation.objective.engines.technical import score
        return score(job['result'], meta, job['task'].get('seed_key', str(job['result'])), settings, device)
    if metric == 'v_aes':
        return measure.aesthetic(job['result'], meta, settings, device)
    if metric == 'motion':
        return measure.motion(job['result'], meta, settings, device, shared / 'hard_cuts.json')
    if metric == 'stability':
        return measure.stability(job['result'], meta, settings, device, shared / 'hard_cuts.json')
    if metric == 'audiobox':
        audio = decode_audio(job['result'], scratch / 'audio.wav')
        return measure.audiobox(audio, settings, device)
    if metric == 'utmos':
        audio = decode_audio(job['result'], scratch / 'audio.wav')
        return measure.utmos(audio, windows, settings, device, scratch)
    if metric == 'av_sync':
        return measure.synchronization(job['result'], meta, settings, device, scratch)
    if metric == 'av_alignment':
        from evaluation.objective.engines import imagebind
        imagebind.configure(settings)
        return imagebind.score_alignment(job['result'], [dict(start_s=0., end_s=meta['duration_s'])],
                                         meta['duration_s'], device, whole_timeline=True)
    raise ValueError('Unknown objective metric')


def main(metric):
    parser = argparse.ArgumentParser(description=f'{metric}: local objective scoring')
    parser.add_argument('--inputs', type=Path, default=Path('inputs'))
    parser.add_argument('--outputs', type=Path, default=Path('generated'))
    parser.add_argument('--results', type=Path, default=Path('results') / metric)
    parser.add_argument('--cache', type=Path, default=Path('results/_media_cache'))
    parser.add_argument('--config', type=Path, default=ROOT / 'evaluation/configs/objective.example.json')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--samples', nargs='+')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry-errors', action='store_true')
    args = parser.parse_args()
    if args.limit < 0 or args.execute and args.dry_run:
        parser.error('Invalid limit or execution flags')
    selected = list(jobs(args.inputs, args.outputs, args.models, args.samples, args.limit))
    plan = dict(metric=metric, jobs=len(selected), existing_outputs=sum(j['result'].is_file() for j in selected),
                execute=args.execute)
    write(args.results / 'plan.json', plan)
    print(json.dumps(plan), flush=True)
    if not args.execute:
        return
    guard = (args.results / '.run.lock').open('a')
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another writer is using this results directory')
    cfg = load_settings(args.config)
    settings = cfg.get(SETTINGS.get(metric), {})
    implementation = code_manifest()
    code_id = digest(implementation)
    # Shared media analysis must not be separated by metric-specific environments.
    media_id = digest({str(p.relative_to(ROOT)): file_digest(p) for p in (
        ROOT / 'evaluation/common/media.py', ROOT / 'evaluation/objective/engines/measure.py',
        ROOT / 'evaluation/objective/engines/speech_detection.py')})
    weights = model_fingerprint(settings)
    for name in ('checkpoint', 'config'):
        path = settings.get(name)
        expected = settings.get(name + '_sha256')
        if path and Path(path).is_file() and expected and weights.get(str(Path(path))) != expected:
            parser.error('Checksum mismatch for configured ' + name)
    write(args.results / 'protocol.json', dict(metric=metric, settings=settings, weights=weights,
                                               implementation=implementation, implementation_id=code_id))
    results = []
    for index, job in enumerate(selected):
        video_id = file_digest(job['result']) if job['result'].is_file() else 'missing'
        source_id = file_digest(job['source']) if metric == 'utmos' and job['source'].is_file() else None
        request_id = digest(dict(video=video_id, source=source_id, task=job['task'], metric=metric,
                                 settings=settings, weights=weights, implementation=code_id,
                                 run=read(job['run']) if job['run'].is_file() else None,
                                 usage=read(job['usage']) if metric == 'operational' and job['usage'].is_file() else None))
        directory = args.results / job['model'] / job['sample_id']
        record = directory / 'records' / (request_id + '.json')
        if record.exists() and (read(record)['status'] in ('completed', 'not_applicable') or not args.retry_errors):
            value = read(record)
        else:
            scratch = directory / 'scratch'
            scratch.mkdir(parents=True, exist_ok=True)
            shared = args.cache / video_id / media_id
            shared.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                value = compute(metric, job, settings, args, scratch, shared)
                value.setdefault('status', 'completed')
                value.setdefault('measurement_performed', value['status'] == 'completed')
            except Exception as error:
                value = dict(status='error', value=None, error_type=type(error).__name__, error=str(error)[:1000])
            value.update(metric=metric, model=job['model'], sample_id=job['sample_id'], identity=request_id,
                         elapsed_seconds=time.monotonic() - started)
            write(record, value)
        value.update(output_sha256=None if video_id == 'missing' else video_id, source_sha256=source_id)
        write(directory / 'result.json', value)
        results.append(value)
        print(json.dumps(dict(completed=index + 1, total=len(selected), sample_id=job['sample_id'],
                              status=value['status'])), flush=True)
        rows = [dict(model=r['model'], sample_id=r['sample_id'], status=r['status'], value=r.get('value'),
                     **r.get('columns', {}), error=r.get('error', '')) for r in results]
        write_csv(args.results / 'scores.csv', rows, ['model', 'sample_id', 'status', 'value', 'VOR', 'TC', 'PQ', 'CU', 'error'])
