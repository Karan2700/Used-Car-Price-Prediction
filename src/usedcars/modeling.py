"""Grouped regression, comparable matching, and portable model exports."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,RegressorMixin,TransformerMixin,clone
from sklearn.compose import ColumnTransformer,TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,median_absolute_error,r2_score,make_scorer
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,cross_validate
from .data import FEATURES,NUMERIC,CATEGORICAL
SEED=27

class FeatureBuilder(TransformerMixin,BaseEstimator):
    def __init__(self,engineered=False):self.engineered=engineered
    def fit(self,X,y=None):return self
    def transform(self,X):
        data=X[FEATURES].copy()
        data['model_key']=data.brand.astype(str)+' / '+data.model.astype(str)
        if self.engineered:data['log_mileage']=np.log1p(data.mileage)
        return data

class MedianRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,level='global'):self.level=level
    def fit(self,X,y):
        frame=X.copy();frame['_price']=np.asarray(y)
        self.global_=float(np.median(y))
        self.brand_=frame.groupby('brand')._price.median().to_dict()
        self.model_=frame.groupby(['brand','model'])._price.median().to_dict()
        return self
    def predict(self,X):
        result=[]
        for row in X.itertuples():
            value=self.global_ if self.level=='global' else self.brand_.get(row.brand,self.global_)
            if self.level=='model':value=self.model_.get((row.brand,row.model),value)
            result.append(value)
        return np.array(result)

def make_model(regressor,*,engineered=False,scale=False,log_target=False,use_model=True):
    nums=NUMERIC+(['log_mileage'] if engineered else [])
    cats=['brand']+(['model_key'] if use_model else [])+['body','engine_type','registration']
    numeric=[('imputer',SimpleImputer(strategy='median'))]
    if scale:numeric.append(('scale',StandardScaler()))
    preprocess=ColumnTransformer([('numeric',Pipeline(numeric),nums),('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)],sparse_threshold=0)
    if log_target:regressor=TransformedTargetRegressor(regressor=regressor,func=np.log1p,inverse_func=np.expm1)
    return Pipeline([('features',FeatureBuilder(engineered)),('preprocess',preprocess),('regressor',regressor)])

def predict_price(model,X):return np.maximum(0,model.predict(X))
def positive_mae(y,p):return mean_absolute_error(y,np.maximum(0,p))
SCORER=make_scorer(positive_mae,greater_is_better=False)

def metrics(y,p):
    y=np.asarray(y);p=np.maximum(0,np.asarray(p));relative=np.abs(p-y)/y
    return {'n':int(len(y)),'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),
        'r2':float(r2_score(y,p)) if len(y)>1 else None,'median_absolute_error':float(median_absolute_error(y,p)),
        'within_10_percent':float((relative<=.1).mean()),'within_20_percent':float((relative<=.2).mean())}

def candidates():
    models={name:MedianRegressor(level) for name,level in [('Global median','global'),('Brand median','brand'),('Brand/model median','model')]}
    for log in [False,True]:models['Linear regression · '+('log price' if log else 'raw price')]=make_model(LinearRegression(),scale=True,log_target=log)
    models['Ridge · raw price · alpha=30']=make_model(Ridge(alpha=30),scale=True)
    for alpha in [3,30]:models[f'Ridge · log price · alpha={alpha}']=make_model(Ridge(alpha=alpha),engineered=True,scale=True,log_target=True)
    for c in [3,10,30]:models[f'SVR · log price · C={c}']=make_model(SVR(C=c,epsilon=.1,kernel='rbf',gamma='scale'),engineered=True,scale=True,log_target=True)
    for log in [False,True]:models['Random Forest · '+('log price' if log else 'raw price')]=make_model(RandomForestRegressor(n_estimators=180,max_leaf_nodes=240,min_samples_leaf=2,max_features=.8,random_state=SEED,n_jobs=1),engineered=True,log_target=log)
    for log in [False,True]:
        for depth in [2,3]:models[f'Gradient boosting · {"log price" if log else "raw price"} · depth={depth}']=make_model(GradientBoostingRegressor(n_estimators=260,learning_rate=.05,max_depth=depth,min_samples_leaf=6,loss='squared_error' if log else 'huber',random_state=SEED),engineered=True,log_target=log)
    models['Gradient boosting · log price · no model field']=make_model(GradientBoostingRegressor(n_estimators=260,learning_rate=.05,max_depth=3,min_samples_leaf=6,random_state=SEED),engineered=True,log_target=True,use_model=False)
    return models

def split_data(df):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(df,groups=df.group_id))
    dev,test=df.iloc[a].copy(),df.iloc[b].copy()
    assert not set(dev.group_id)&set(test.group_id)
    return dev,test

def compare_models(dev):
    folds=list(GroupKFold(5).split(dev,dev.price,groups=dev.group_id));models=candidates();rows=[]
    for a,b in folds:assert not set(dev.iloc[a].group_id)&set(dev.iloc[b].group_id)
    for name,model in models.items():
        print('Validating:',name,flush=True)
        scores=cross_validate(model,dev[FEATURES],dev.price,cv=folds,scoring=SCORER,return_train_score=True,error_score='raise',n_jobs=1)
        rows.append({'model':name,'cv_mae':float(-scores['test_score'].mean()),'cv_mae_std':float(scores['test_score'].std()),
            'train_mae':float(-scores['train_score'].mean()),'fit_seconds':float(scores['fit_time'].mean()),'fold_mae':(-scores['test_score']).tolist()})
    table=pd.DataFrame(rows).sort_values('cv_mae',kind='stable').reset_index(drop=True)
    name=str(table.iloc[0].model)
    return table,name,clone(models[name]),folds

def permutation_drivers(model,dev,fold,repeats=4):
    a,b=fold;fitted=clone(model).fit(dev.iloc[a][FEATURES],dev.iloc[a].price)
    X=dev.iloc[b][FEATURES].copy();y=dev.iloc[b].price;baseline=positive_mae(y,predict_price(fitted,X))
    groups=[('Brand + model',['brand','model'])]+[(col,[col]) for col in ['mileage','year','engine_volume','body','engine_type','registration']]
    rng=np.random.default_rng(SEED);rows=[]
    for label,cols in groups:
        values=[]
        for _ in range(repeats):
            shuffled=X.copy();shuffled.loc[:,cols]=X.iloc[rng.permutation(len(X))][cols].to_numpy()
            values.append(positive_mae(y,predict_price(fitted,shuffled))-baseline)
        rows.append({'feature':label,'mae_increase':float(np.mean(values)),'std':float(np.std(values))})
    return pd.DataFrame(rows).sort_values('mae_increase',ascending=False)

def subgroup_metrics(test,prediction):
    frame=test.copy();frame['prediction']=prediction
    frame['price_band']=pd.cut(frame.price,[0,10000,25000,50000,np.inf],labels=['Under 10,000','10,000–24,999','25,000–49,999','50,000+'],right=False)
    frame['year_band']=pd.cut(frame.year,[1885,1999,2009,2100],labels=['Before 2000','2000–2009','2010 onward'])
    frame['mileage_band']=pd.cut(frame.mileage,[-1,50,150,300,np.inf],labels=['0–50','Over 50–150','Over 150–300','Over 300'])
    rows=[]
    for col in ['brand','body','price_band','year_band','mileage_band']:
        for label,part in frame.groupby(col,observed=True):rows.append({'dimension':col,'segment':str(label),**metrics(part.price,part.prediction),'small_sample':len(part)<30})
    return pd.DataFrame(rows)

def find_comparables(reference,car,k=6,exclude_id=None):
    frame=reference if exclude_id is None else reference[reference.row_id!=exclude_id]
    same_brand=frame[frame.brand==car['brand']]
    choices=[('Same brand/model · year within 2 · mileage within 25%',same_brand[same_brand.model==car['model']],2,.25),
        ('Same brand/model · year within 4 · mileage within 50%',same_brand[same_brand.model==car['model']],4,.5),
        ('Same brand/body · year within 2 · mileage within 25%',same_brand[same_brand.body==car['body']],2,.25),
        ('Same brand/body · year within 4 · mileage within 50%',same_brand[same_brand.body==car['body']],4,.5)]
    chosen=frame.iloc[:0];label='No comparable listings';available=0
    for label,pool,years,tolerance in choices:
        distance=(pool.mileage-car['mileage']).abs()/max(float(car['mileage']),1)
        chosen=pool[((pool.year-car['year']).abs()<=years)&(distance<=tolerance)].copy()
        available=len(chosen)
        if available>=3:break
    if not chosen.empty:
        chosen['_distance']=(chosen.year-car['year']).abs()/4+(chosen.mileage-car['mileage']).abs()/max(float(car['mileage']),1)
        chosen=chosen.sort_values(['_distance','row_id'],kind='stable').head(k)
    return chosen,label,available

def validate_car(car,reference):
    errors=[];warnings=[]
    for col in NUMERIC:
        value=car.get(col)
        if not isinstance(value,(int,float,np.number)) or not np.isfinite(value):errors.append(col+' must be a finite number.');continue
        if col=='mileage' and value<0 or col=='engine_volume' and not 0<value<=10 or col=='year' and (value<1886 or value>2100 or value!=int(value)):errors.append(col+' is outside its valid range.')
        if value<reference[col].min() or value>reference[col].max():warnings.append(col+' is outside the development range.')
    support=reference[(reference.brand==car.get('brand'))&(reference.model==car.get('model'))]
    if support.empty:errors.append('Choose a supported brand and model.')
    elif len(support)<20:warnings.append(f'This brand/model has only {len(support)} development listings.')
    for col in ['body','engine_type','registration']:
        if car.get(col) not in set(reference[col]):errors.append('Choose a supported '+col+'.')
    if not support.empty and all(c in car for c in ['body','engine_type','registration']):
        combined=support[(support.body==car['body'])&(support.engine_type==car['engine_type'])&(support.registration==car['registration'])]
        if combined.empty:warnings.append('This combination of body, engine type, and registration is absent for the selected model.')
    return errors,warnings

def tree_payload(tree):
    return {'left':tree.children_left.tolist(),'right':tree.children_right.tolist(),'feature':tree.feature.tolist(),'threshold':tree.threshold.tolist(),'value':tree.value[:,0,0].tolist()}

def export_model(model):
    if isinstance(model,MedianRegressor):return {'kind':'median','level':model.level,'global':model.global_,'brand':model.brand_,'models':[{'brand':a,'model':b,'price':v} for (a,b),v in model.model_.items()]}
    pre=model.named_steps['preprocess'];numeric=pre.named_transformers_['numeric'];scaler=numeric.named_steps.get('scale')
    data={'engineered':model.named_steps['features'].engineered,'numeric':list(pre.transformers_[0][2]),'imputer':numeric.named_steps['imputer'].statistics_.tolist(),
        'mean':scaler.mean_.tolist() if scaler else None,'scale':scaler.scale_.tolist() if scaler else None,
        'categorical':list(pre.transformers_[1][2]),'categories':[v.tolist() for v in pre.named_transformers_['category'].categories_],'log_target':False}
    reg=model.named_steps['regressor']
    if isinstance(reg,TransformedTargetRegressor):data['log_target']=True;reg=reg.regressor_
    if isinstance(reg,(LinearRegression,Ridge)):data.update(kind='linear',coefficients=reg.coef_.tolist(),intercept=float(reg.intercept_))
    elif isinstance(reg,SVR):data.update(kind='svr',support_vectors=reg.support_vectors_.tolist(),dual_coefficients=reg.dual_coef_[0].tolist(),intercept=float(reg.intercept_[0]),gamma=float(reg._gamma))
    elif isinstance(reg,RandomForestRegressor):data.update(kind='forest',trees=[tree_payload(t.tree_) for t in reg.estimators_])
    elif isinstance(reg,GradientBoostingRegressor):data.update(kind='boosting',trees=[tree_payload(t[0].tree_) for t in reg.estimators_],intercept=float(reg.init_.constant_[0,0]),learning_rate=float(reg.learning_rate))
    else:raise TypeError('Unsupported export: '+type(reg).__name__)
    return data
