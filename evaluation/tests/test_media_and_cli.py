"""Small procedural fixtures and command-line smoke checks, without model weights."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from evaluation.common.dataset import jobs
from evaluation.common.io import read, write
from evaluation.common.media import probe, exact_silence, sample_frames
from evaluation.subjective import media_prep, runner
from evaluation.tools.aggregate_results import collect

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg is required')
class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.audible = cls.root/'audible.mkv'
        cls.silent = cls.root/'silent.mp4'
        for output, audio in [(cls.audible, 'sine=frequency=440:sample_rate=16000:duration=2'),
                              (cls.silent, 'anullsrc=r=16000:cl=stereo')]:
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y',
                '-f', 'lavfi', '-i', 'testsrc2=size=128x96:rate=4:duration=2',
                '-f', 'lavfi', '-i', audio, '-t', '2', '-c:v', 'libx264',
                '-threads', '1', '-filter_threads', '1', '-pix_fmt', 'yuv420p',
                '-c:a', 'aac', str(output)], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exact_silence_and_frame_decoding(self):
        self.assertTrue(exact_silence(self.silent))
        self.assertFalse(exact_silence(self.audible))
        meta = probe(self.audible)
        self.assertEqual(meta['frame_count'], 8)
        self.assertEqual(len(list(sample_frames(self.audible, [0, 4], meta))), 2)

    def test_upload_cache_encodes_once_when_shared(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(media_prep, 'encode', wraps=media_prep.encode) as encode:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(lambda _: media_prep.prepare(self.audible, Path(tmp), 1000000), range(2)))
            self.assertEqual(encode.call_count, 1)
            self.assertEqual(results[0][0], results[1][0])
            meta = probe(results[0][0])
            self.assertEqual(meta['fps'], 4)
            self.assertTrue(meta['has_audio'])
            original = probe(self.audible)
            self.assertAlmostEqual(meta['duration_s'], original['duration_s'],
                                   delta=max(.10, 1 / original['fps']))
            self.assertEqual(meta['frame_count'], original['frame_count'])

    def test_silent_quality_zero_policy_preserves_judge_assessment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = dict(model='model', sample_id='s', task={'instruction': 'Edit.'},
                result=self.silent, source=self.silent, run=root/'run.json')
            answer = {'holistic': {k: {'score': 4, 'reason': 'Opening shot: clear execution'} for k in runner.DIMENSIONS}}
            with patch.object(runner.client, 'request', return_value=(json.dumps(answer), {}, [])):
                result = runner.execute_job(job, 'quality', SimpleNamespace(results=root/'results',
                    max_video_bytes=1000000, max_total_video_bytes=2000000, retry_errors=False), {'model': 'offline'})
            self.assertEqual(result['dimension_scores'], {'VP': 4, 'SI': 4, 'DQ': 4, 'AQ': 0, 'AVT': 0})
            self.assertEqual(result['judge_dimension_scores']['AQ'], 4)

    def test_two_paper_judges_cache_and_aggregate_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root/'inputs/s'
            write(case/'task.json', {'sample_id': 's', 'instruction': 'Change the window color.'})
            questions = {'if': ('I1', 'audio', 'Is the new bell audible?'),
                         'fp': ('P1', 'video', 'Does the framing stay fixed?')}
            for part, (qid, modality, wording) in questions.items():
                write(case/f'checklist_{part}.json', [{'question_id': qid, 'modality': modality,
                                                      'question': wording, 'dimension': part.upper()}])
            (case/'source.mp4').symlink_to(self.silent)
            video = root/'generated/model/s/final.mp4'
            video.parent.mkdir(parents=True)
            video.symlink_to(self.audible)
            job = next(jobs(root/'inputs', root/'generated', ['model']))
            qa = {'qa': {'IF': [{'question_id': 'I1', 'answer': 'Yes'}],
                         'FP': [{'question_id': 'P1', 'answer': 'No'}]}}
            quality = {'holistic': {key: {'score': 4, 'reason': 'Opening shot: clear execution'}
                                    for key in runner.DIMENSIONS}}
            replies = [(json.dumps(x), {}, []) for x in (qa, quality)]
            with patch.object(runner.client, 'request', side_effect=replies) as request:
                for part in ('IF_FP', 'quality', 'IF_FP', 'quality'):
                    args = SimpleNamespace(results=root/'results'/part, max_video_bytes=1000000,
                                           max_total_video_bytes=2000000, retry_errors=False)
                    result = runner.execute_job(job, part, args, {'model': 'offline'})
                    self.assertEqual(result['status'], 'completed', result.get('error'))
            self.assertEqual(request.call_count, 2)
            (joint_prompt, joint_media, *_), _ = request.call_args_list[0]
            (quality_prompt, quality_media, *_), _ = request.call_args_list[1]
            self.assertEqual((len(joint_media), len(quality_media)), (2, 1))
            for text in (questions['if'][2], questions['fp'][2]):
                self.assertIn(text, joint_prompt)
                self.assertNotIn(text, quality_prompt)
            self.assertIn(job['task']['instruction'], joint_prompt)
            self.assertIn(job['task']['instruction'], quality_prompt)
            def aggregated():
                return collect(root/'inputs', root/'generated', root/'results', ['model'])[0][0]
            row = aggregated()
            self.assertEqual((row['IF'], row['FP'], row['Overall']), (100., 0., 4.))
            self.assertEqual((row['IF-AQA'], row['FP-VQA']), (100., 0.))
            self.assertEqual(row['IF-VQA_status'], 'not_applicable')
            self.assertEqual(row['FP-VQA_status'], 'scored')
            fp_questions = read(case/'checklist_fp.json')
            fp_questions[0]['question'] = 'Does the framing stay fixed after 10 seconds?'
            write(case/'checklist_fp.json', fp_questions)
            row = aggregated()
            self.assertEqual((row['IF_status'], row['FP_status'], row['Overall_status']),
                             ('stale', 'stale', 'scored'))
            write(case/'task.json', dict(job['task'], instruction='Change the door color.'))
            self.assertEqual(aggregated()['Overall_status'], 'stale')

    def test_joint_policy_zero_and_empty_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root/'inputs/s'
            write(case/'task.json', {'sample_id': 's', 'instruction': 'Edit.'})
            write(case/'checklist_if.json', [{'question_id': 'I1', 'dimension': 'IF',
                                              'modality': 'video', 'question': 'Is the door green?'}])
            write(case/'checklist_fp.json', [])
            job = next(jobs(root/'inputs', root/'generated', ['model']))
            args = SimpleNamespace(results=root/'results/IF_FP', max_video_bytes=1000000,
                                   max_total_video_bytes=2000000, retry_errors=False)
            with patch.object(runner.client, 'request') as request:
                result = runner.execute_job(job, 'IF_FP', args, {'model': 'offline'})
            self.assertEqual(result['status'], 'policy_zero')
            request.assert_not_called()
            row = collect(root/'inputs', root/'generated', root/'results', ['model'])[0][0]
            self.assertEqual((row['IF'], row['IF-VQA']), (0., 0.))
            self.assertEqual((row['FP_status'], row['FP-AQA_status']), ('not_applicable', 'not_applicable'))
            write(job['run'], {'source_reuse_confirmed': True})
            row = collect(root/'inputs', root/'generated', root/'results', ['model'])[0][0]
            self.assertEqual(row['IF_status'], 'stale')


class CliTests(unittest.TestCase):
    def test_every_entry_point_has_help_and_offline_plan(self):
        scripts = sorted((ROOT/'evaluation').glob('*/*/run.py'))
        self.assertEqual(len(scripts), 11)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            write(p/'inputs/s/task.json', {'sample_id': 's', 'instruction': 'Edit.'})
            write(p/'inputs/s/checklist_if.json', [])
            write(p/'inputs/s/checklist_fp.json', [])
            for index, script in enumerate(scripts):
                with self.subTest(script=script.parent.name):
                    subprocess.run([sys.executable, str(script), '--help'], cwd=p,
                        check=True, capture_output=True, timeout=20)
                    output = p/'plans'/str(index)
                    subprocess.run([sys.executable, str(script), '--inputs', str(p/'inputs'),
                        '--outputs', str(p/'generated'), '--models', 'model', '--results', str(output)],
                        cwd=p, check=True, capture_output=True, timeout=20)
                    self.assertFalse(read(output/'plan.json')['execute'])


if __name__ == '__main__':
    unittest.main()
