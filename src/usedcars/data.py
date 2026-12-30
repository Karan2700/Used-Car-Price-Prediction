"""Load and audit the pinned used-car listing sample."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
import numpy as np
import pandas as pd

RENAME={'Brand':'brand','Price':'price','Body':'body','Mileage':'mileage','EngineV':'engine_volume','Engine Type':'engine_type','Registration':'registration','Year':'year','Model':'model'}
NUMERIC=['mileage','engine_volume','year']
CATEGORICAL=['brand','model','body','engine_type','registration']
FEATURES=NUMERIC+CATEGORICAL
SOURCE_COMMIT='2acef376799cfaf77b9a28cb15d1c6974806fdc1'
SOURCE_URL='https://raw.githubusercontent.com/mohamed-reda/used_car_price_prediction_with_linear_regression/'+SOURCE_COMMIT+'/1.04.%20Real-life%20example.csv'


def prepare_data(root, input_path=None):
    root=Path(root)
    path=root/'data/raw/used_cars.csv'
    provenance=json.loads((root/'data/provenance.json').read_text())
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        if input_path: shutil.copyfile(input_path,path)
        else:
            with urlopen(SOURCE_URL,timeout=30) as response: path.write_bytes(response.read())
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=provenance['sha256']: raise ValueError('Source checksum does not match the pinned dataset.')
    raw=pd.read_csv(path)
    if list(raw.columns)!=list(RENAME) or len(raw)!=4345: raise ValueError('Unexpected source schema or record count.')
    frame,audit=clean_frame(raw)
    audit['sha256']=provenance['sha256']
    return frame,audit,provenance


def clean_frame(raw):
    if list(raw.columns)!=list(RENAME): raise ValueError('Unexpected columns.')
    data=raw.rename(columns=RENAME).copy()
    data['row_id']=np.arange(len(data))
    for col in NUMERIC+['price']: data[col]=pd.to_numeric(data[col],errors='coerce')
    for col in CATEGORICAL:
        if data[col].isna().any(): raise ValueError('Missing source category: '+col)
        data[col]=data[col].astype(str).str.strip()
    invalid_price=~np.isfinite(data.price)|(data.price<=0)
    labeled=data.loc[~invalid_price].copy()
    duplicate=labeled.duplicated(FEATURES+['price'])
    data=labeled.loc[~duplicate].copy()
    invalid_engine=data.engine_volume.notna()&((data.engine_volume<=0)|(data.engine_volume>10)|~np.isfinite(data.engine_volume))
    data.loc[invalid_engine,'engine_volume']=np.nan
    data.loc[(data.mileage<0)|~np.isfinite(data.mileage),'mileage']=np.nan
    data.loc[(data.year<1886)|(data.year>2100)|~np.isfinite(data.year),'year']=np.nan
    # Price is deliberately absent from the group identity.
    signatures=data[FEATURES].astype('string').fillna('<missing>').agg('|'.join,axis=1)
    data['group_id']=signatures.map(lambda s:hashlib.sha256(s.encode()).hexdigest()[:24])
    sizes=data.groupby('group_id').size()
    audit={'source_rows':len(raw),'source_columns':len(raw.columns),'missing_source':{k:int(v) for k,v in raw.isna().sum().items()},
        'exact_duplicate_rows_source':int(raw.duplicated().sum()),'missing_or_invalid_price_rows':int(invalid_price.sum()),
        'duplicate_labeled_rows_removed':int(duplicate.sum()),'invalid_engine_values_set_missing':int(invalid_engine.sum()),
        'analysis_rows':len(data),'configuration_groups':int(data.group_id.nunique()),'repeated_configuration_groups':int((sizes>1).sum()),
        'brands':sorted(data.brand.unique()),'vehicle_models':int(data[['brand','model']].drop_duplicates().shape[0]),
        'model_year_range':[int(data.year.min()),int(data.year.max())],
        'group_rule':'Exact agreement on all eight cleaned predictors; price excluded. Configuration proxy, not verified vehicle identity.',
        'engine_rule':'Nonpositive or greater-than-10 engine values are treated as missing; remaining missing inputs are imputed within training folds.',
        'outlier_rule':'Plausible high prices and high mileage remain in training and test evaluation.'}
    assert len(data)==len(raw)-int(invalid_price.sum())-int(duplicate.sum())
    return data.reset_index(drop=True),audit
