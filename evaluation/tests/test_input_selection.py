import json
from pathlib import Path
import tempfile
import unittest

from evaluation.common.dataset import jobs, prepare


class InputSelectionTests(unittest.TestCase):
    def test_reusing_prepared_inputs_preserves_the_selected_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / 'inputs'
            table = root / 'tasks.jsonl'
            rows = [{'sample_id': sid, 'instruction': 'Original.', 'qa': []} for sid in ('a', 'b')]
            table.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (inputs / 'notes').mkdir(parents=True)

            self.assertEqual(prepare(table, inputs, limit=1)['samples'], 1)
            self.assertEqual(prepare(table, inputs)['samples'], 2)
            self.assertEqual(prepare(table, inputs)['samples'], 2)

            rows[0]['instruction'] = 'New instruction.'
            table.write_text(json.dumps(rows[0]) + '\n')
            for overwrite in (False, True):
                with self.subTest(overwrite=overwrite):
                    with self.assertRaisesRegex(ValueError, 'use a new inputs directory'):
                        prepare(table, inputs, overwrite=overwrite)
                    self.assertEqual((inputs / 'a/instruction.txt').read_text(), 'Original.\n')
                    selected = list(jobs(inputs, root / 'generated', ['model']))
                    self.assertEqual([job['sample_id'] for job in selected], ['a', 'b'])
