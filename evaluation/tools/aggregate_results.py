#!/usr/bin/env python3
"""Collect one current score per declared task, preserving missing values."""
from __future__ import annotations
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.common.dataset import jobs
from evaluation.common.io import file_digest, read, write, write_csv
from evaluation.subjective.runner import input_fingerprint

SCORES = {
    'operational': {'VOR': ('columns', 'VOR'), 'TC': ('columns', 'TC'),
        'input_tokens': ('usage', 'input_tokens'), 'cached_input_tokens': ('usage', 'cached_input_tokens'),
        'cache_write_tokens': ('usage', 'cache_write_tokens'), 'thinking_tokens': ('usage', 'thinking_tokens'),
        'tool_calls': ('tool_calls',), 'runtime_seconds': ('runtime_seconds',)},
    'tq': {'TQ': ('value',)}, 'v_aes': {'VA': ('value',)},
    'motion': {'MS': ('value',)}, 'stability': {'AS': ('value',)},
    'audiobox': {'PQ': ('columns', 'PQ'), 'CU': ('columns', 'CU')},
    'utmos': {'SQ': ('value',)}, 'av_sync': {'AVS': ('value',)},
    'av_alignment': {'AVC': ('value',)},
    'IF_FP': {
        'IF': ('scores', 'IF', 'value'),
        'IF-AQA': ('scores', 'IF', 'slices', 'AQA'),
        'IF-VQA': ('scores', 'IF', 'slices', 'VQA'),
        'IF-AVQA': ('scores', 'IF', 'slices', 'AVQA'),
        'FP': ('scores', 'FP', 'value'),
        'FP-AQA': ('scores', 'FP', 'slices', 'AQA'),
        'FP-VQA': ('scores', 'FP', 'slices', 'VQA'),
        'FP-AVQA': ('scores', 'FP', 'slices', 'AVQA'),
    },
    'quality': {**{s: ('dimension_scores', s) for s in ('VP', 'SI', 'DQ', 'AQ', 'AVT')},
                'Overall': ('overall',)},
}


def select(record, path):
    if path == ('columns', 'VOR'):
        columns = (record or {}).get('columns', {})
        return columns.get('VOR', columns.get('ES'))
    if path == ('overall',):
        dimensions = (record or {}).get('dimension_scores', {})
        values = [dimensions.get(key) for key in ('VP', 'SI', 'DQ', 'AQ', 'AVT')]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool)
               and math.isfinite(value) for value in values):
            return sum(values) / 5
        return None
    value = record
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def summarize(values):
    numbers = [v for v, status in values if status == 'scored']
    counts = {s: sum(status == s for _, status in values)
              for s in ('scored', 'not_applicable', 'missing', 'error', 'stale')}
    return dict(mean=sum(numbers) / len(numbers) if numbers else None,
                tasks=len(values), zero_count=sum(v == 0 for v in numbers), **counts,
                complete=counts['missing'] == counts['error'] == counts['stale'] == 0)


def collect(inputs, outputs, results, models=None, samples=None, limit=0):
    sample_rows, buckets = [], defaultdict(list)
    for job in jobs(inputs, outputs, models, samples, limit):
        row = dict(model=job['model'], sample_id=job['sample_id'])
        video_sha = file_digest(job['result']) if job['result'].is_file() else None
        source_sha = None
        for metric, columns in SCORES.items():
            path = results / metric / job['model'] / job['sample_id'] / 'result.json'
            record = read(path) if path.is_file() else None
            status = record.get('status') if record else 'missing'
            if record and 'output_sha256' in record and record['output_sha256'] != video_sha:
                status = 'stale'
            if record and (metric == 'IF_FP' or record.get('source_sha256') is not None):
                if source_sha is None and job['source'].is_file():
                    source_sha = file_digest(job['source'])
                if source_sha != record.get('source_sha256'):
                    status = 'stale'
            if record and metric in ('IF_FP', 'quality') and status != 'stale':
                if record.get('part') != metric or record.get('input_sha256') != input_fingerprint(job, metric):
                    status = 'stale'
            for column, keys in columns.items():
                value, state = None, 'missing'
                column_status = status
                if metric == 'IF_FP' and record and status != 'stale':
                    group = record.get('scores', {}).get(keys[1], {})
                    column_status = group.get('status', 'error')
                candidate = select(record, keys) if record else None
                if column_status == 'not_applicable':
                    state = 'not_applicable'
                elif column_status == 'stale':
                    state = 'stale'
                elif column_status in ('error', 'input_error'):
                    state = 'error'
                elif column_status in ('completed', 'policy_zero', 'missing_output'):
                    if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and math.isfinite(candidate):
                        percentage = column == 'VOR' or metric == 'IF_FP'
                        value, state = candidate * (100 if percentage else 1), 'scored'
                    elif metric == 'IF_FP' and keys[2] == 'slices':
                        state = 'not_applicable'
                row[column] = value
                row[column + '_status'] = state
                buckets[(job['model'], column)].append((value, state))
        sample_rows.append(row)
    coverage, by_model = [], {}
    for (model, metric), values in buckets.items():
        stats = summarize(values)
        coverage.append(dict(model=model, metric=metric, **stats))
        by_model.setdefault(model, dict(model=model))[metric] = stats['mean']
    return sample_rows, list(by_model.values()), coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('inputs'))
    parser.add_argument('--outputs', type=Path, default=Path('generated'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--dest', type=Path)
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--samples', nargs='+')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    samples, models, coverage = collect(args.inputs, args.outputs, args.results,
                                       args.models, args.samples, args.limit)
    dest = args.dest or args.results / 'summary'
    columns = [c for values in SCORES.values() for c in values]
    write_csv(dest / 'per_sample.csv', samples, ['model', 'sample_id'] +
              [field for c in columns for field in (c, c + '_status')])
    write_csv(dest / 'model_means.csv', models, ['model'] + columns)
    write_csv(dest / 'coverage.csv', coverage,
              ['model', 'metric', 'mean', 'tasks', 'scored', 'zero_count', 'not_applicable',
               'missing', 'error', 'stale', 'complete'])
    write(dest / 'summary.json', dict(models=models, coverage=coverage))
    print(json.dumps(dict(model_count=len(models), task_pairs=len(samples), destination=str(dest))))


if __name__ == '__main__':
    main()
