#!/usr/bin/env python3
"""Validate saved artifacts and prepare independent browser parity cases."""
import ast,hashlib,json,sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from usedcars.data import FEATURES,prepare_data
from usedcars.modeling import candidates,export_model,predict_price,find_comparables

def prepare():
    root=ROOT;out=root/'artifacts';frame,audit,provenance=prepare_data(root)
    results=json.loads((out/'results.json').read_text());selection=json.loads((out/'selection.json').read_text())
    assert selection['test_used_for_selection'] is False and selection['winner']==results['winner']
    splits=pd.read_csv(out/'splits.csv');assert len(splits)==audit['analysis_rows'];assert splits.groupby('group_id').partition.nunique().max()==1
    book=json.loads((root/'Used_Car_Price_Analysis.ipynb').read_text());assert book['metadata']['execution_status']=='completed'
    for cell in book['cells']:
        if cell['cell_type']=='code':
            ast.parse(cell['source']);assert cell['execution_count'] is not None;assert not any(o['output_type']=='error' for o in cell['outputs'])
    # A compact development subset checks algorithms.
    dev=pd.read_csv(out/'development.csv');train=dev.iloc[:140];cases=dev.iloc[140:148][FEATURES].copy()
    cases.loc[cases.index[0],'engine_volume']=np.nan;cases.loc[cases.index[1],'model']='Unknown model';cases.loc[cases.index[2],'mileage']=0
    names=['Global median','Brand median','Brand/model median','Linear regression · raw price','Linear regression · log price','Ridge · log price · alpha=3','SVR · log price · C=3','Random Forest · raw price','Random Forest · log price','Gradient boosting · raw price · depth=2','Gradient boosting · log price · depth=3','Gradient boosting · log price · no model field']
    families=[]
    definitions=candidates()
    for name in names:
        fitted=definitions[name].fit(train[FEATURES],train.price)
        families.append({'name':name,'model':export_model(fitted),'inputs':json.loads(cases.to_json(orient='records')),'expected':predict_price(fitted,cases).tolist()})
    matching=[]
    for _,row in dev.dropna(subset=['mileage','engine_volume','year']).iloc[:12].iterrows():
        car=row[FEATURES].to_dict();rows,label,available=find_comparables(dev,car,exclude_id=int(row.row_id))
        matching.append({'input':car,'exclude_id':int(row.row_id),'ids':rows.row_id.tolist(),'label':label,'available':available})
    payload={'families':families,'matching':matching,'source_sha256':provenance['sha256']}
    path=Path(tempfile.gettempdir())/'usedcar_browser_verification_cases.json';path.write_text(json.dumps(payload,allow_nan=False))
    print(json.dumps({'case_file':str(path),'families':len(families),'family_predictions':len(families)*len(cases),'matching_cases':len(matching),'notebook_code_cells':12,'source_rows':audit['source_rows'],'analysis_rows':audit['analysis_rows'],'group_overlap':0}))
if __name__=='__main__':prepare()
