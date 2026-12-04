"""Inputs shared by the objective metrics and subjective judges."""
from __future__ import annotations
import json
from pathlib import Path
from evaluation.common.io import read, safe_name, write

GROUPS = {'IF': 'edit_qa', 'FP': 'preservation_qa'}
MODALITIES = {'video': 'VQA', 'audio': 'AQA', 'audio_video': 'AVQA'}
QA_FIELDS = ('question_id', 'question', 'source_event_ids', 'source_audio_event_ids',
             'modality', 'goal_id', 'dimension', 'subdimension', 'content_category')


def question_fields(question):
    return {key: question[key] for key in QA_FIELDS if question.get(key) is not None}


def split_checklist(row):
    """Keep the exact question text, IDs, metadata and within-group ordering."""
    groups = {part: [] for part in GROUPS}
    if isinstance(row.get('qa'), list):
        for q in row['qa']:
            dimension = q['dimension']
            if dimension not in GROUPS or q.get('section') != GROUPS[dimension]:
                raise ValueError('Question section and dimension disagree')
            groups[dimension].append(question_fields(q))
    elif 'checklist' in row:
        for part, group in GROUPS.items():
            groups[part] = [dict(q) for q in row['checklist'][group]]
    else:
        for part, group in GROUPS.items():
            # A Parquet struct materializes absent optional fields as nulls.
            groups[part] = [question_fields(q) | {k: v for k, v in q.items() if k not in QA_FIELDS}
                            for q in row[group]]
    for part, questions in groups.items():
        ids = [q['question_id'] for q in questions]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate question IDs in ' + part)
        for q in questions:
            if q.get('dimension', part) != part or q.get('modality') not in MODALITIES:
                raise ValueError('Invalid checklist metadata')
            if not isinstance(q.get('question'), str) or not q['question'].strip():
                raise ValueError('Empty checklist question')
    return groups


def table_rows(path):
    path = Path(path)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    raise ValueError('Expected a local Parquet or JSONL task table')


def prepare(table, inputs, source_root=None, limit=0, overwrite=False):
    inputs = Path(inputs)
    rows = table_rows(table)
    if limit:
        rows = rows[:limit]
    count = {'samples': 0, 'IF': 0, 'FP': 0}
    selected = {}
    for row in rows:
        sid = safe_name(row['sample_id'])
        if sid in selected:
            raise ValueError('Duplicate task ' + sid)
        selected[sid] = row
    existing_ids = {path.parent.name for path in inputs.glob('*/task.json') if path.is_file()}
    extra = existing_ids - selected.keys()
    if extra:
        raise ValueError(f'{inputs} contains {len(extra)} prepared tasks outside the selected table; '
                         'use a new inputs directory')
    for sid, row in selected.items():
        folder = inputs / sid
        groups = split_checklist(row)
        task = {k: row[k] for k in ('sample_id', 'title', 'instruction', 'duration_s',
                'reference_urls', 'goals', 'editing_operations', 'expected_speech',
                'speech_windows', 'seed_key') if k in row}
        if 'source' in row:
            task.setdefault('reference_urls', row['source'].get('urls', []))
            task.setdefault('duration_s', row['source'].get('duration_s'))
        pending = {'task.json': task, 'checklist_if.json': groups['IF'], 'checklist_fp.json': groups['FP']}
        for name, value in pending.items():
            target = folder / name
            if target.exists() and read(target) != value and not overwrite:
                raise ValueError(f'Existing input differs: {target}; use a new inputs directory')
        for name, value in pending.items():
            write(folder / name, value)
        instruction = folder / 'instruction.txt'
        instruction.write_text(row['instruction'] + '\n', encoding='utf-8')
        if source_root is not None:
            base = Path(source_root).resolve()
            candidates = [base / sid / 'source.mp4', base / (sid + '.mp4')]
            source = next((p for p in candidates if p.is_file()), None)
            target = folder / 'source.mp4'
            if source is None:
                raise FileNotFoundError('No source video for ' + sid)
            if not target.exists():
                target.symlink_to(source)
            elif target.resolve() != source.resolve():
                raise ValueError('Existing source-video path differs: ' + sid)
        count['samples'] += 1
        for part in GROUPS:
            count[part] += len(groups[part])
    return count


def jobs(inputs, outputs, models=None, samples=None, limit=0):
    inputs, outputs = Path(inputs), Path(outputs)
    folders = [p for p in sorted(inputs.iterdir()) if p.is_dir() and (p / 'task.json').is_file()]
    if samples:
        wanted = set(samples)
        folders = [p for p in folders if p.name in wanted]
        if {p.name for p in folders} != wanted:
            raise ValueError('A selected task is missing from inputs')
    if limit:
        folders = folders[:limit]
    if models is None:
        models = [p.name for p in sorted(outputs.iterdir()) if p.is_dir()] if outputs.exists() else []
    models = [safe_name(m) for m in models]
    if not folders or not models:
        raise ValueError('No prepared tasks or model names; supply --models and --inputs')
    for model in models:
        for folder in folders:
            task = read(folder / 'task.json')
            sid = safe_name(task['sample_id'])
            if sid != folder.name:
                raise ValueError('Task ID differs from its directory')
            yield dict(sample_id=sid, model=model, task=task, input_dir=folder,
                       source=folder / 'source.mp4', result=outputs / model / sid / 'final.mp4',
                       usage=outputs / model / sid / 'usage.json',
                       run=outputs / model / sid / 'run.json')
