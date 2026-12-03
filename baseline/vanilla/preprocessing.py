#!/usr/bin/env python3
"""vanilla: reuse FCP's preprocessing implementation with this method's representation/objective."""
import sys
from pathlib import Path
REPOSITORY=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPOSITORY/'train'))
from preprocessing import preprocessing_main
if __name__=='__main__':preprocessing_main('vanilla')
