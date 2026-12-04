#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evaluation.objective.runner import main

if __name__ == "__main__":
    main('av_alignment')
