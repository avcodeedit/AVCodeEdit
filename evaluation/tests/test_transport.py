"""Mock-only transport tests; no API requests are sent."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.common.io import read
from evaluation.subjective.client import payload, request


class Response:
    headers = {'Content-Type': 'text/event-stream'}

    def __init__(self, events):
        self.lines = [line.encode() for event in events
                      for line in ['data: ' + json.dumps(event) + '\n', '\n']]
        self.exhausted = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        yield from self.lines
        self.exhausted = True


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(model='example-model', base_url='https://example.invalid/v1beta',
                        fps=2., temperature=0, max_output_tokens=1000, thinking_level='medium')

    def test_drains_after_stop_and_keeps_trailing_usage(self):
        response = Response([
            {'usageMetadata': {'promptTokenCount': 100, 'totalTokenCount': 110}},
            {'candidates': [{'content': {'parts': [{'text': '{"IF":[]}'},
                {'text': 'private thought', 'thought': True}]}, 'finishReason': 'STOP'}]},
            {'usageMetadata': {'promptTokenCount': 100, 'candidatesTokenCount': 20,
                               'thoughtsTokenCount': 30, 'totalTokenCount': 150}}
        ])
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, {'GEMINI_API_KEY': 'offline-test-key'}), \
             patch('evaluation.subjective.client.urlopen', return_value=response):
            text, usage, warnings = request('prompt', [], self.cfg, Path(tmp))
            self.assertTrue(response.exhausted)
            self.assertEqual(text, '{"IF":[]}')
            self.assertEqual(usage['output_tokens'], 50)
            self.assertEqual(usage['input_tokens'], 100)
            self.assertEqual(read(Path(tmp)/'usage.json')['raw']['totalTokenCount'], 150)
            self.assertNotIn('offline-test-key', (Path(tmp)/'request.json').read_text())

    def test_incomplete_stream_is_an_error_but_retains_received_usage(self):
        response = Response([{'usageMetadata': {'promptTokenCount': 100},
            'candidates': [{'content': {'parts': [{'text': 'partial'}]}}]}])
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, {'GEMINI_API_KEY': 'offline-test-key'}), \
             patch('evaluation.subjective.client.urlopen', return_value=response):
            with self.assertRaisesRegex(ValueError, 'did not finish'):
                request('prompt', [], self.cfg, Path(tmp))
            self.assertEqual((Path(tmp)/'answer.txt').read_text(), 'partial')
            self.assertEqual(read(Path(tmp)/'usage.json')['normalized']['input_tokens'], 100)

    def test_video_payload_requests_full_audio_and_two_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'video.mp4'
            path.write_bytes(b'test media bytes')
            body = payload('prompt', [('SOURCE', path)], self.cfg)
            part = body['contents'][0]['parts'][2]
            self.assertEqual(part['inlineData']['mimeType'], 'video/mp4')
            self.assertEqual(part['videoMetadata'], {'fps': 2.})
            self.assertEqual(body['generationConfig']['thinkingConfig']['thinkingLevel'], 'medium')


if __name__ == '__main__':
    unittest.main()
