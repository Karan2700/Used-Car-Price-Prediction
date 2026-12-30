#!/usr/bin/env python3
"""Bundle the selected model and development reference listings into the app."""
import json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from usedcars.data import NUMERIC,FEATURES

def build_demo(root=ROOT):
    root=Path(root);out=root/'artifacts';frame=pd.read_csv(out/'development.csv')
    preferred=frame[(frame.brand=='Toyota')&(frame.model=='Rav 4')].dropna(subset=NUMERIC).sort_values(['year','mileage','row_id'])
    if preferred.empty:preferred=frame.dropna(subset=NUMERIC).sort_values('row_id')
    example=preferred.iloc[len(preferred)//2]
    support=frame.groupby(['brand','model']).size().reset_index(name='n').sort_values(['brand','model'])
    cats=['brand','model','body','engine_type','registration']
    data={'results':json.loads((out/'results.json').read_text()),'model':json.loads((out/'model.json').read_text()),'numeric':NUMERIC,
        'ranges':{key:[float(frame[key].min()),float(frame[key].max())] for key in NUMERIC},'support':json.loads(support.to_json(orient='records')),
        'options':{key:sorted(frame[key].unique().tolist()) for key in ['body','engine_type','registration']},
        'combinations':json.loads(frame[cats].drop_duplicates().to_json(orient='records')),
        'reference':json.loads(frame[['row_id']+FEATURES+['price']].to_json(orient='records')),
        'example':example[FEATURES].to_dict(),'example_id':int(example.row_id),
        'drivers':json.loads(pd.read_csv(out/'feature_importance.csv').to_json(orient='records'))}
    payload=json.dumps(data,separators=(',',':'),allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    text=(root/'web/app.html').read_text().replace('__PROJECT_DATA__',payload).replace('__INFERENCE_JS__',(root/'web/inference.js').read_text())
    output=root/'Used_Car_Price_Explorer.html';output.write_text(text)
    print(f'Built {output.name}: {output.stat().st_size:,} bytes')
    return output
if __name__=='__main__':build_demo()
