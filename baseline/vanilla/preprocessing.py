#!/usr/bin/env python3
"""VANILLA preprocessing: canonical GitHub entry point for document-restored 8k runs."""
import sys
from pathlib import Path
REPOSITORY=next(p for p in Path(__file__).resolve().parents if (p/'_training').is_dir())
sys.path.insert(0,str(REPOSITORY/'_training'))
from entrypoints import preprocessing_main
if __name__=='__main__':preprocessing_main('vanilla')
