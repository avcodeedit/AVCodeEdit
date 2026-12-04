#!/usr/bin/env python3
"""Prepare task inputs and separate IF/FP checklists from a task table."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.common.dataset import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, default=Path('inputs'))
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    print(json.dumps(prepare(args.table, args.inputs, args.source_root, args.limit, args.overwrite)))


if __name__ == '__main__':
    main()
