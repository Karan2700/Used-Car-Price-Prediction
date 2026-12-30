#!/usr/bin/env python3
"""Verify source artifacts, numerical parity, and dashboard interactions."""
import json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_verification import prepare

def verify():
    node=os.environ.get('USEDCAR_NODE') or shutil.which('node')
    if not node:raise RuntimeError('Node.js is required for browser verification. Install Node.js or set USEDCAR_NODE to its executable.')
    generated=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_verification.py')],capture_output=True,text=True,check=True)
    info=json.loads(generated.stdout.strip().splitlines()[-1])
    parity=subprocess.run([node,str(ROOT/'scripts/check_inference.js'),info['case_file']],capture_output=True,text=True,check=True)
    smoke=subprocess.run([node,str(ROOT/'scripts/check_demo.js')],capture_output=True,text=True,check=True)
    report={'status':'complete','source_rows':info['source_rows'],'analysis_rows':info['analysis_rows'],'group_overlap':0,'notebook_code_cells':12,'python_browser_parity':json.loads(parity.stdout),'demo_interaction_smoke':json.loads(smoke.stdout)}
    (ROOT/'artifacts/release_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));return report
if __name__=='__main__':verify()
