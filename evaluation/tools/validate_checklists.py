#!/usr/bin/env python3
"""Verify that IF/FP extraction preserves all supplied checklist questions."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.common.dataset import split_checklist, table_rows, QA_FIELDS


def validate(table):
    totals = {'samples': 0, 'IF': 0, 'FP': 0}
    seen = set()
    for row in table_rows(table):
        sid = row['sample_id']
        if sid in seen:
            raise ValueError('Duplicate sample ID: ' + sid)
        seen.add(sid)
        groups = split_checklist(row)
        if isinstance(row.get('qa'), list):
            for part in ('IF', 'FP'):
                original = [{k: q[k] for k in QA_FIELDS if q.get(k) is not None}
                            for q in row['qa'] if q['dimension'] == part]
                if groups[part] != original:
                    raise ValueError('Checklist extraction changed a question in ' + sid)
            if sum(len(q) for q in groups.values()) != len(row['qa']):
                raise ValueError('Question count changed in ' + sid)
        for part in ('IF', 'FP'):
            totals[part] += len(groups[part])
        totals['samples'] += 1
    totals['questions'] = totals['IF'] + totals['FP']
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.table)))
