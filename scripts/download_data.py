#!/usr/bin/env python3
"""Download or import the pinned source snapshot."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from usedcars.data import prepare_data
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path);args=parser.parse_args()
    _,audit,_=prepare_data(ROOT,args.input);print(json.dumps(audit,indent=2))
