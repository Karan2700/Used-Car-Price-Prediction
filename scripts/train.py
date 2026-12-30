#!/usr/bin/env python3
"""Run grouped model selection and final evaluation."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from usedcars.analysis import run_analysis
if __name__=='__main__':run_analysis(ROOT)
