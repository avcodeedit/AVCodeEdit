"""Validate complete judge answers; missing questions are never guessed."""
import json
from evaluation.common.dataset import GROUPS, MODALITIES

DIMENSIONS = ('VP', 'SI', 'DQ', 'AQ', 'AVT')


def json_object(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        lines = text.splitlines()
        text = '\n'.join(lines[1:-1])
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError('Expected one JSON object')
    return obj


def checklist_score(questions, status, answers=None):
    """Summarize one checklist, including empty or unmeasured groups."""
    values = {name: [] for name in MODALITIES.values()}
    passed = []
    if answers is not None:
        if not isinstance(answers, list) or len(answers) != len(questions):
            raise ValueError('Judge omitted or added checklist questions')
        for answer, question in zip(answers, questions):
            if not isinstance(answer, dict) or set(answer) != {'question_id', 'answer'}:
                raise ValueError('Invalid checklist answer fields')
            if answer['question_id'] != question['question_id']:
                raise ValueError('Question IDs or order differ')
            if answer['answer'] not in ('Yes', 'No'):
                raise ValueError('Expected Yes or No')
            passed.append(answer['answer'] == 'Yes')
            values[MODALITIES[question['modality']]].append(passed[-1])
    elif status == 'policy_zero':
        for question in questions:
            passed.append(False)
            values[MODALITIES[question['modality']]].append(False)

    def mean(items):
        return sum(items) / len(items) if items else None

    score = dict(status=status if questions else 'not_applicable', value=mean(passed),
                 question_count=len(questions), slices={k: mean(v) for k, v in values.items()})
    if answers is not None:
        score['answers'] = answers
    return score


def checklist_answer(text, questions):
    obj = json_object(text)
    if set(obj) != {'qa'} or not isinstance(obj['qa'], dict) or set(obj['qa']) != set(GROUPS):
        raise ValueError('Expected one qa object with IF and FP arrays')
    if not all(isinstance(items, list) for items in obj['qa'].values()):
        raise ValueError('Expected a list for each checklist')
    scores = {part: checklist_score(questions[group], 'completed', obj['qa'][part])
              for part, group in GROUPS.items()}
    return {'scores': scores}


def quality_answer(text, *, silent=False):
    obj = json_object(text)
    if set(obj) != {'holistic'} or not isinstance(obj['holistic'], dict) or set(obj['holistic']) != set(DIMENSIONS):
        raise ValueError('Expected all five quality dimensions')
    scores = {}
    for dimension in DIMENSIONS:
        item = obj['holistic'][dimension]
        if not isinstance(item, dict) or set(item) != {'score', 'reason'}:
            raise ValueError('Invalid quality fields')
        value = item['score']
        minimum = 0 if silent and dimension in ('AQ', 'AVT') else 1
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= 5:
            raise ValueError('Invalid quality score')
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('A quality reason is missing')
        if len(item['reason'].split()) > 10:
            raise ValueError(dimension + ': reason exceeds ten words')
        scores[dimension] = value
    return dict(dimension_scores=scores, assessments=obj['holistic'], format_warnings=[])
