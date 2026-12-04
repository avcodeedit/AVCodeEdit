"""Offline checks of scoring rules, input integrity and reported usage."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from evaluation.common.dataset import split_checklist, prepare, jobs
from evaluation.common.io import read, write
from evaluation.common.media import frame_indices
from evaluation.common.usage import normalize
from evaluation.objective.engines.dino_cut_filter import filter_pairs
from evaluation.objective.engines.technical import plan_clips, aggregate_raw, sigmoid
from evaluation.objective.engines.imagebind import plan_clips as imagebind_clips
from evaluation.objective.engines.measure import sync_windows
from evaluation.objective.engines.speech_detection import split_speech_timestamps
from evaluation.objective.engines.speech_windows import prepare_crop, duration_weighted_mean
from evaluation.objective.runner import compute, expected_speech
from evaluation.subjective.parsing import checklist_answer, quality_answer, DIMENSIONS
from evaluation.subjective.runner import assemble, input_fingerprint
from evaluation.tools.aggregate_results import summarize, collect, select


def question(part, identifier, modality='video'):
    return {'section': 'edit_qa' if part == 'IF' else 'preservation_qa',
            'dimension': part, 'question_id': identifier, 'question': 'Is the object visible?',
            'source_event_ids': ['E1'], 'source_audio_event_ids': [], 'modality': modality}


class ChecklistTests(unittest.TestCase):
    def test_split_preserves_ids_wording_order_and_metadata(self):
        row = {'qa': [question('FP', 'P1'), question('IF', 'I1', 'audio'), question('FP', 'P2')]}
        groups = split_checklist(row)
        self.assertEqual([q['question_id'] for q in groups['FP']], ['P1', 'P2'])
        self.assertEqual(groups['IF'][0], {k: v for k, v in row['qa'][1].items() if k != 'section'})

    def test_separate_checklists_match_legacy_prepared_inputs(self):
        if_question = question('IF', 'I1', 'audio')
        fp_question = question('FP', 'P1')
        row = {'edit_qa': [{k: v for k, v in if_question.items() if k != 'section'}],
               'preservation_qa': [{k: v for k, v in fp_question.items() if k != 'section'}]}
        row['preservation_qa'][0]['goal_id'] = None
        self.assertEqual(json.dumps(split_checklist(row)),
                         json.dumps(split_checklist({'qa': [if_question, fp_question]})))

    def test_split_rejects_inconsistent_dimension(self):
        q = question('IF', 'I1')
        q['section'] = 'preservation_qa'
        with self.assertRaises(ValueError):
            split_checklist({'qa': [q]})

    def test_reject_incomplete_or_reordered_judge_answer(self):
        groups = {'edit_qa': [question('IF', 'I1'), question('IF', 'I2', 'audio')],
                  'preservation_qa': [question('FP', 'P1')]}
        if_answers = [{'question_id': 'I1', 'answer': 'No'}, {'question_id': 'I2', 'answer': 'Yes'}]
        fp_answers = [{'question_id': 'P1', 'answer': 'Yes'}]
        for answers in (if_answers[:1], list(reversed(if_answers))):
            with self.assertRaises(ValueError):
                checklist_answer(json.dumps({'qa': {'IF': answers, 'FP': fp_answers}}), groups)
        with self.assertRaises(ValueError):
            checklist_answer(json.dumps({'qa': {'IF': if_answers}}), groups)
        scores = checklist_answer(json.dumps({'qa': {'IF': if_answers, 'FP': fp_answers}}), groups)['scores']
        self.assertEqual(scores['IF']['value'], .5)
        self.assertEqual(scores['IF']['slices'], {'AQA': 1., 'VQA': 0., 'AVQA': None})
        self.assertEqual(scores['FP']['value'], 1.)

    def test_template_values_are_not_interpreted_as_placeholders(self):
        text = assemble('{editing_instruction}\n{qa_checklist}', 'Display {qa_checklist}', [])
        self.assertEqual(text, 'Display {qa_checklist}\n[]')

    def test_quality_scores_are_independent_and_strict(self):
        obj = {'holistic': {k: {'score': 3, 'reason': 'Opening shot: coherent presentation'} for k in DIMENSIONS}}
        obj['holistic']['AQ']['score'] = 0
        with self.assertRaises(ValueError):
            quality_answer(json.dumps(obj))
        self.assertEqual(quality_answer(json.dumps(obj), silent=True)['dimension_scores']['AQ'], 0)
        obj['holistic']['VP']['score'] = 0
        with self.assertRaises(ValueError):
            quality_answer(json.dumps(obj), silent=True)

    def test_prepare_keeps_all_tasks_including_missing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rows = [{'sample_id': sid, 'instruction': 'Change the color.', 'qa': [question('IF', 'I1')]}
                    for sid in ['second', 'first']]
            table = p / 'tasks.jsonl'
            table.write_text('\n'.join(json.dumps(r) for r in rows))
            totals = prepare(table, p / 'inputs')
            self.assertEqual(totals, {'samples': 2, 'IF': 2, 'FP': 0})
            selected = list(jobs(p / 'inputs', p / 'outputs', ['model']))
            self.assertEqual([j['sample_id'] for j in selected], ['first', 'second'])
            self.assertFalse(any(j['result'].exists() for j in selected))
            self.assertEqual(read(p / 'inputs/first/checklist_fp.json'), [])


class TemporalProtocolTests(unittest.TestCase):
    def test_full_timeline_sampling_and_tq_tail_weights(self):
        meta = dict(fps=24, duration_s=33.2, frame_count=797)
        self.assertEqual(frame_indices(meta), [i * 24 for i in range(34)])
        clips = plan_clips(meta)
        self.assertEqual([v['real_frame_count'] for v in clips], [32, 2])
        self.assertEqual(clips[-1]['repeated_padding_frames'], 30)
        clips[0]['raw_value'], clips[1]['raw_value'] = 0., 1.
        raw, value = aggregate_raw(clips)
        self.assertAlmostEqual(raw, 1.2 / 33.2)
        self.assertAlmostEqual(value, sigmoid(raw))
        self.assertEqual(frame_indices(dict(fps=.5, duration_s=6, frame_count=3)), [0, 1, 2])

    def test_hard_cut_at_right_endpoint_is_excluded(self):
        result = filter_pairs([0, 24, 48, 72], [.4, .8, .9], [24])
        self.assertEqual(result['excluded_pair_indices'], [0])
        self.assertAlmostEqual(result['value'], .85)
        self.assertEqual(filter_pairs([0, 24], [.4], [10])['status'], 'not_applicable')

    def test_syncreward_windows_cover_tail(self):
        windows = sync_windows(10)
        self.assertEqual(windows[0], dict(start_s=0., end_s=4.75))
        self.assertEqual(windows[-1], dict(start_s=5.25, end_s=10))
        self.assertEqual(sync_windows(1), [dict(start_s=0., end_s=1)])
        self.assertTrue(all(b['start_s'] <= a['end_s'] for a, b in zip(windows, windows[1:])))

    def test_imagebind_real_tail_frames_and_explicit_padding(self):
        event = imagebind_clips([dict(start_s=0., end_s=4.4)], 4.4, whole_timeline=True)[0]
        self.assertEqual(event['clips'][0]['frame_times_s'], [.5, 1.5])
        tail = event['clips'][-1]
        self.assertEqual(tail['repeated_padding_frames'], 1)
        self.assertAlmostEqual(tail['real_frame_times_s'][0], 4.2)
        self.assertAlmostEqual(tail['audio_padding_s'], 1.6)

    def test_utmos_duration_excludes_repeat_padding(self):
        import numpy as np
        windows = split_speech_timestamps([dict(start=0, end=7 * 16000)], 16000, 7 * 16000)
        self.assertEqual([w['valid_duration_s'] for w in windows], [3, 3, 1])
        audio, details = prepare_crop(np.ones(16000, dtype='float32'), 16000, windows[-1] | {'start_s': 0, 'end_s': 1})
        self.assertEqual(len(audio), 3 * 16000)
        self.assertEqual(details['valid_duration_s'], 1)
        self.assertEqual(duration_weighted_mean([1, 5], [3, 1]), 2)


class UsageTests(unittest.TestCase):
    def test_openai_reasoning_is_not_added_twice(self):
        result = normalize({'input_tokens': 1000, 'input_tokens_details': {'cached_tokens': 800},
            'output_tokens': 200, 'output_tokens_details': {'reasoning_tokens': 50}})
        self.assertEqual((result['output_tokens'], result['thinking_tokens'], result['total_tokens']), (200, 50, 1200))

    def test_anthropic_input_categories_are_additive(self):
        result = normalize({'input_tokens': 10, 'cache_creation_input_tokens': 90,
                            'cache_read_input_tokens': 400, 'output_tokens': 50,
                            'output_tokens_details': {'thinking_tokens': 20}})
        self.assertEqual((result['input_tokens'], result['output_tokens'], result['thinking_tokens']), (500, 50, 20))

    def test_chat_prompt_total_is_not_readded_to_cache(self):
        result = normalize({'prompt_tokens': 100, 'cache_read_input_tokens': 80, 'completion_tokens': 10})
        self.assertEqual(result['input_tokens'], 100)

    def test_unknown_counts_are_not_zero(self):
        self.assertIsNone(normalize({})['output_tokens'])
        self.assertEqual(normalize({'promptTokenCount': 100, 'candidatesTokenCount': 20,
            'thoughtsTokenCount': 30, 'totalTokenCount': 150})['output_tokens'], 50)


class PolicyTests(unittest.TestCase):
    def test_paper_aggregation_uses_percentages_and_equal_task_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, fraction in enumerate((1., 1/3)):
                sample = str(index)
                write(root/f'inputs/{sample}/task.json',
                      {'sample_id': sample, 'instruction': 'Edit.'})
                write(root/f'inputs/{sample}/checklist_if.json', [question('IF', 'I1')])
                write(root/f'inputs/{sample}/checklist_fp.json', [])
                job = next(jobs(root/'inputs', root/'generated', ['model'], [sample]))
                groups = {
                    'IF': {'status': 'completed', 'value': fraction, 'slices': {'AQA': None, 'VQA': fraction, 'AVQA': None}},
                    'FP': {'status': 'not_applicable', 'value': None},
                }
                write(root/f'results/IF_FP/model/{sample}/result.json',
                      {'part': 'IF_FP', 'status': 'completed', 'scores': groups,
                       'input_sha256': input_fingerprint(job, 'IF_FP')})
                # Both previous and current per-task validity records remain readable.
                validity = {'ES': 1} if index == 0 else {'VOR': 0}
                write(root/f'results/operational/model/{sample}/result.json',
                      {'status': 'completed', 'columns': validity})
                ratings = dict(zip(DIMENSIONS, (5, 4, 3, 0, 0))) if index == 0 else dict.fromkeys(DIMENSIONS, 5)
                write(root/f'results/quality/model/{sample}/result.json',
                      {'status': 'completed', 'dimension_scores': ratings, 'part': 'quality',
                       'input_sha256': input_fingerprint(job, 'quality')})
            samples, models, coverage = collect(root/'inputs', root/'generated', root/'results', ['model'])
            self.assertAlmostEqual(models[0]['IF'], 200/3)
            self.assertAlmostEqual(models[0]['IF-VQA'], 200/3)
            self.assertIsNone(models[0]['IF-AQA'])
            self.assertEqual(models[0]['VOR'], 50.)
            self.assertEqual(samples[0]['Overall'], 2.4)
            self.assertEqual(models[0]['Overall'], 3.7)
            self.assertTrue({'VA', 'MS', 'SQ'} <= set(models[0]))
            self.assertTrue({'ES', 'V-Aes', 'MQ', 'UTMOS'}.isdisjoint(models[0]))

    def test_overall_requires_all_five_quality_ratings(self):
        self.assertIsNone(select({'dimension_scores': {'VP': 5}}, ('overall',)))

    def test_missing_output_is_zero_without_loading_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            job = dict(result=p/'missing.mp4', run=p/'run.json', task={'expected_speech': True})
            value = compute('tq', job, {}, SimpleNamespace(), p, p)
            self.assertEqual(value['value'], 0)
            self.assertFalse(value['measurement_performed'])
            self.assertEqual(compute('audiobox', job, {}, SimpleNamespace(), p, p)['columns'], {'PQ': 0., 'CU': 0.})
            self.assertEqual(compute('utmos', job, {}, SimpleNamespace(), p, p)['value'], 0)

    def test_speech_addition_and_removal_need_correct_applicability(self):
        self.assertTrue(expected_speech({'task': {'goals': [{'operation_id': 'S01'}]}}, Path('.')))
        with self.assertRaises(ValueError):
            expected_speech({'task': {'goals': [{'operation_id': 'S02'}]}}, Path('.'))

    def test_valid_zero_is_averaged_and_missing_stays_missing(self):
        result = summarize([(0., 'scored'), (1., 'scored'), (None, 'missing'), (None, 'not_applicable')])
        self.assertEqual(result['mean'], .5)
        self.assertFalse(result['complete'])
        self.assertEqual(result['zero_count'], 1)

    def test_changed_media_invalidates_saved_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            write(p/'inputs/s/task.json', {'sample_id': 's', 'instruction': 'Edit.'})
            video = p/'generated/model/s/final.mp4'
            video.parent.mkdir(parents=True)
            video.write_bytes(b'changed bytes')
            write(p/'results/tq/model/s/result.json', {'status': 'completed', 'value': .8, 'output_sha256': 'old'})
            samples, models, coverage = collect(p/'inputs', p/'generated', p/'results', ['model'])
            self.assertEqual(samples[0]['TQ_status'], 'stale')
            self.assertIsNone(models[0]['TQ'])


if __name__ == '__main__':
    unittest.main()
