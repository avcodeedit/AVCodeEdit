"""Score both checklists together and audiovisual quality in a separate request."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import time
from evaluation.common.dataset import GROUPS, jobs
from evaluation.common.io import digest, file_digest, read, write, write_csv
from evaluation.common.media import exact_silence, probe
from evaluation.common.policy import source_reuse_confirmed
from evaluation.subjective import client
from evaluation.subjective.media_prep import prepare
from evaluation.subjective.parsing import checklist_answer, checklist_score, quality_answer, DIMENSIONS

HERE = Path(__file__).resolve().parent
PROMPTS = {'IF_FP': HERE / '01_if_fp/prompt.md',
           'quality': HERE / '03_audiovisual_quality/prompt.md'}


def read_checklists(job):
    return {group: read(job['input_dir'] / f'checklist_{part.lower()}.json')
            for part, group in GROUPS.items()}


def input_fingerprint(job, part, checklists=None):
    data = dict(part=part, instruction=job['task']['instruction'],
                source_reuse_confirmed=source_reuse_confirmed(job),
                template=file_digest(PROMPTS[part]))
    if part == 'IF_FP':
        data['checklists'] = read_checklists(job) if checklists is None else checklists
    return digest(data)


def assemble(template, instruction, questions):
    replacements = {'editing_instruction': instruction,
                    'qa_checklist': json.dumps(questions, ensure_ascii=False, indent=2)}
    return re.sub(r'\{(editing_instruction|qa_checklist)\}', lambda m: replacements[m[1]], template)


def execute_job(job, part, args, config):
    questions = read_checklists(job) if part == 'IF_FP' else {}
    base = dict(model=job['model'], sample_id=job['sample_id'], part=part,
                output_sha256=file_digest(job['result']) if job['result'].is_file() else None,
                source_sha256=file_digest(job['source']) if part == 'IF_FP' and job['source'].is_file() else None,
                input_sha256=input_fingerprint(job, part, questions))
    directory = args.results / job['model'] / job['sample_id']

    def unscored(status, **details):
        value = dict(base, status=status, measurement_performed=False, **details)
        if part == 'IF_FP':
            value['scores'] = {metric: checklist_score(questions[group], status)
                               for metric, group in GROUPS.items()}
        elif status == 'policy_zero':
            value['dimension_scores'] = dict.fromkeys(DIMENSIONS, 0.0)
        return value

    if part == 'IF_FP' and not any(questions.values()):
        value = unscored('not_applicable')
        write(directory / 'result.json', value)
        return value
    violation = source_reuse_confirmed(job)
    decode_error, result_meta = None, None
    if job['result'].is_file() and not violation:
        try:
            result_meta = probe(job['result'])
        except Exception as error:
            decode_error = str(error)[:500]
    if not job['result'].is_file() or violation or decode_error:
        penalty = ('confirmed_source_media_reuse' if violation else
                   'unreadable_output' if decode_error else 'missing_output')
        value = unscored('policy_zero', penalty=penalty)
        if decode_error:
            value['decode_error'] = decode_error
        write(directory / 'result.json', value)
        return value
    if part == 'IF_FP' and not job['source'].is_file():
        value = unscored('input_error', error='Source reference is missing')
        write(directory / 'result.json', value)
        return value
    prompt = assemble(PROMPTS[part].read_text(encoding='utf-8'), job['task']['instruction'], questions)
    key = digest(dict(base=base, config=config, max_video_bytes=args.max_video_bytes,
        max_total_video_bytes=args.max_total_video_bytes,
        implementation={p.name: file_digest(p) for p in HERE.glob('*.py')}))
    cache = directory / 'records' / key
    saved = cache / 'result.json'
    if saved.exists():
        old = read(saved)
        if old['status'] == 'completed' or not args.retry_errors:
            write(directory / 'result.json', old)
            return old
    cache.mkdir(parents=True, exist_ok=True)
    attempt = cache / ('attempt_' + str(1 + len(list(cache.glob('attempt_*')))))
    attempt.mkdir()
    started = time.monotonic()
    try:
        if part == 'quality':
            pair = [('EDITED RESULT', job['result'])]
        else:
            pair = [('VIDEO 1: SOURCE REFERENCE', job['source']), ('VIDEO 2: EDITED RESULT', job['result'])]
        limits = [p.stat().st_size for _, p in pair]
        compressed, prepared = [], []
        per_video = args.max_video_bytes
        if sum(limits) > args.max_total_video_bytes:
            per_video = min(per_video, args.max_total_video_bytes // len(pair))
        for label, path in pair:
            upload, details = prepare(path, args.results / 'upload_cache', per_video)
            prepared.append((label, upload))
            compressed.append(details)
        answer, usage, warnings = client.request(prompt, prepared, config, attempt)
        if part == 'quality':
            silent = not result_meta['has_audio'] or exact_silence(job['result'])
            result = quality_answer(answer, silent=silent)
            if silent:
                result['judge_dimension_scores'] = dict(result['dimension_scores'])
                result['dimension_scores'].update(AQ=0, AVT=0)
                result['silence_zero_policy'] = True
        else:
            result = checklist_answer(answer, questions)
        value = dict(base, status='completed', measurement_performed=True, identity=key,
                     **result, usage=usage, transport_warnings=warnings, upload_media=compressed,
                     elapsed_seconds=time.monotonic() - started)
    except Exception as error:
        value = unscored('error', identity=key,
                     error_type=type(error).__name__, error=str(error)[:1000],
                     elapsed_seconds=time.monotonic() - started)
        if (attempt / 'usage.json').exists():
            value['usage'] = read(attempt / 'usage.json')['normalized']
    write(saved, value)
    write(directory / 'result.json', value)
    return value


def main(part):
    parser = argparse.ArgumentParser(description=f'{part} scoring from local audiovisual outputs')
    parser.add_argument('--inputs', type=Path, default=Path('inputs'))
    parser.add_argument('--outputs', type=Path, default=Path('generated'))
    parser.add_argument('--results', type=Path, default=Path('results') / part)
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--samples', nargs='+')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--model', help='Judge API model identifier; defaults to JUDGE_MODEL')
    parser.add_argument('--max-video-bytes', type=int, default=30000000)
    parser.add_argument('--max-total-video-bytes', type=int, default=35000000)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true')
    action.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry-errors', action='store_true')
    args = parser.parse_args()
    if args.concurrency < 1 or args.limit < 0:
        parser.error('Invalid concurrency or sample limit')
    if args.max_video_bytes <= 0 or args.max_total_video_bytes <= 0:
        parser.error('Upload limits must be positive')
    client.load_env(Path(__file__).resolve().parents[2] / '.env')
    config = client.configuration(args.model)
    selected = list(jobs(args.inputs, args.outputs, args.models, args.samples, args.limit))
    plan = dict(part=part, task_pairs=len(selected), judge_model=config['model'], fps=config['fps'],
        potential_api_calls=sum(j['result'].is_file() and (part == 'quality' or j['source'].is_file())
                                and (part == 'quality' or any(read_checklists(j).values())) for j in selected),
        execute=args.execute, jobs=[dict(model=j['model'], sample_id=j['sample_id'],
            source_exists=j['source'].is_file(), result_exists=j['result'].is_file()) for j in selected])
    write(args.results / 'plan.json', plan)
    print(json.dumps({k: v for k, v in plan.items() if k != 'jobs'}), flush=True)
    if not args.execute:
        return
    if not config['model'] or not os.environ.get('GEMINI_API_KEY'):
        parser.error('Set JUDGE_MODEL and GEMINI_API_KEY before --execute')
    guard = (args.results / '.run.lock').open('a')
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another writer is using this results directory')
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda job: execute_job(job, part, args, config), selected))
    rows = []
    for r in results:
        row = dict(model=r['model'], sample_id=r['sample_id'], status=r['status'], error=r.get('error', ''))
        row.update(r.get('dimension_scores', {}))
        for metric, score in r.get('scores', {}).items():
            row[metric] = score['value']
            row[metric + '_status'] = score['status']
            row.update({metric + '_' + key: value for key, value in score['slices'].items()})
        rows.append(row)
    fields = list(DIMENSIONS) if part == 'quality' else [
        metric + suffix for metric in GROUPS for suffix in ('', '_status', '_AQA', '_VQA', '_AVQA')]
    write_csv(args.results / 'scores.csv', rows, ['model', 'sample_id', 'status', *fields, 'error'])
    write(args.results / 'summary.json', dict(part=part, jobs=len(results),
          status_counts={s: sum(r['status'] == s for r in results) for s in {r['status'] for r in results}}))
