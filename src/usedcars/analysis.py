"""Run the source-data analysis and write measured results."""
from __future__ import annotations
import json,os,platform
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn,joblib
from .data import FEATURES,prepare_data
from .modeling import candidates,split_data,compare_models,permutation_drivers,subgroup_metrics,predict_price,metrics,export_model,SEED
COLORS=['#193d33','#bf6545','#79a18c','#b2a173','#657e91','#c7b9a8','#9d6971']

def style():
    plt.rcParams.update({'figure.dpi':130,'savefig.dpi':150,'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f6f3ea','axes.facecolor':'#fffdf7','axes.edgecolor':'#d8d9cd','grid.color':'#e7e5dc','axes.prop_cycle':plt.cycler(color=COLORS)})

def save(fig,path):
    fig.tight_layout(pad=1.8);fig.savefig(path,bbox_inches='tight');plt.close(fig)

def exploration(dev,path):
    style()
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].hist(dev.price,bins=45,color=COLORS[0]);ax[0].set(title='Recorded price distribution',xlabel='Recorded price units',ylabel='Development listings')
    ax[1].hist(np.log10(dev.price),bins=35,color=COLORS[1]);ax[1].set(title='Price distribution on a logarithmic scale',xlabel='log₁₀ recorded price',ylabel='Development listings')
    save(fig,path/'01_price_distribution.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for axis,col,title in [(ax[0],'brand','Price by brand'),(ax[1],'body','Price by body type')]:
        groups=dev.groupby(col).price.agg(['median','count']).sort_values('median')
        axis.boxplot([dev.loc[dev[col]==v,'price'] for v in groups.index],tick_labels=[f'{v}\nn={int(groups.loc[v,"count"])}' for v in groups.index],showfliers=False,vert=False)
        axis.set(yticklabels=[f'{v} (n={int(groups.loc[v,"count"])})' for v in groups.index],title=title,xlabel='Recorded price units');axis.grid(axis='x',alpha=.4)
    save(fig,path/'02_brand_and_body.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    for i,brand in enumerate(sorted(dev.brand.unique())):
        part=dev[dev.brand==brand]
        ax[0].scatter(part.mileage,part.price,s=10,alpha=.4,label=brand,color=COLORS[i]);ax[1].scatter(part.year,part.price,s=10,alpha=.4,color=COLORS[i])
    ax[0].set(title='Mileage and recorded price',xlabel='Mileage (source units)',ylabel='Recorded price units');ax[0].legend(fontsize=7,frameon=False)
    ax[1].set(title='Manufacturing year and recorded price',xlabel='Manufacturing year',ylabel='Recorded price units');save(fig,path/'03_mileage_and_year.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].scatter(dev.engine_volume,dev.price,s=10,alpha=.3);ax[0].set(title='Engine displacement and price',xlabel='EngineV (source units)',ylabel='Recorded price units')
    groups=dev.groupby('registration').price.agg(['median','count'])
    ax[1].bar([f'{v}\nn={int(groups.loc[v,"count"])}' for v in groups.index],groups['median'],color=[COLORS[1],COLORS[0]])
    ax[1].set(title='Registration status: unadjusted comparison',xlabel='Registration (source yes/no field)',ylabel='Median recorded price units');save(fig,path/'04_engine_and_registration.png')
    coverage=dev.groupby(['brand','model']).size().sort_values(ascending=False)
    fig,ax=plt.subplots(figsize=(9,5))
    top=coverage.head(15).iloc[::-1];ax.barh([f'{a} {b}' for a,b in top.index],top.values,color=COLORS[0]);ax.set(title='Most represented vehicle models',xlabel='Development listings');save(fig,path/'05_model_coverage.png')
    coverage.rename('listings').to_csv(path.parent/'model_coverage.csv')

def diagnostic_charts(comparison,test,prediction,drivers,path):
    style();fig,ax=plt.subplots(figsize=(10,6))
    top=comparison.head(12).iloc[::-1]
    ax.barh(top.model,top.cv_mae,xerr=top.cv_mae_std,color=[COLORS[0] if v==comparison.iloc[0].model else COLORS[2] for v in top.model],capsize=3)
    ax.set(title='Validation performance by model',xlabel='Five-fold grouped MAE (recorded price units); bars show fold SD');save(fig,path/'06_model_comparison.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    maximum=max(test.price.max(),np.max(prediction));ax[0].scatter(test.price,prediction,s=12,alpha=.4);ax[0].plot([0,maximum],[0,maximum],color=COLORS[1],linestyle='--');ax[0].set(title='Test predictions versus recorded prices',xlabel='Recorded price',ylabel='Predicted price')
    ax[1].scatter(prediction,prediction-test.price,s=12,alpha=.4,color=COLORS[2]);ax[1].axhline(0,color=COLORS[1],linestyle='--');ax[1].set(title='Test residuals',xlabel='Predicted price',ylabel='Prediction − recorded price');save(fig,path/'07_test_diagnostics.png')
    fig,ax=plt.subplots(figsize=(9,4.5));chart=drivers.iloc[::-1]
    ax.barh(chart.feature.str.replace('_',' '),chart.mae_increase,xerr=chart['std'],color=COLORS[0],capsize=3);ax.set(title='Validation permutation importance',xlabel='Increase in MAE after shuffling (recorded price units)');save(fig,path/'08_feature_importance.png')

def run_analysis(root):
    root=Path(root);out=root/'artifacts';figures=out/'figures';figures.mkdir(parents=True,exist_ok=True)
    frame,audit,provenance=prepare_data(root);dev,test=split_data(frame)
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    exploration(dev,figures)
    comparison,winner,selected,folds=compare_models(dev)
    comparison.to_json(out/'validation_results.json',orient='records',indent=2)
    # Persist selection before opening the final test scores.
    selection={'winner':winner,'metric':'lowest mean five-fold grouped validation MAE','seed':SEED,'candidate_count':len(comparison),'test_used_for_selection':False}
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('Selected:',winner,flush=True)
    drivers=permutation_drivers(selected,dev,folds[0]);drivers.to_csv(out/'feature_importance.csv',index=False)
    selected.fit(dev[FEATURES],dev.price);prediction=predict_price(selected,test[FEATURES])
    test_rows=[{'model':winner,**metrics(test.price,prediction)}]
    # Report each original model family under the configuration chosen only by CV.
    for family,prefix in [('Linear regression','Linear regression'),('SVR','SVR'),('Random Forest','Random Forest')]:
        alternative=comparison[comparison.model.str.startswith(prefix)].iloc[0].model
        if alternative!=winner:
            fitted=candidates()[alternative].fit(dev[FEATURES],dev.price)
            test_rows.append({'model':alternative,**metrics(test.price,predict_price(fitted,test[FEATURES]))})
    best_baseline=str(comparison[comparison.model.isin(['Global median','Brand median','Brand/model median'])].iloc[0].model)
    for name in ['Global median','Brand median','Brand/model median']:
        baseline=candidates()[name].fit(dev[FEATURES],dev.price)
        test_rows.append({'model':name,**metrics(test.price,predict_price(baseline,test[FEATURES]))})
    pd.DataFrame(test_rows).to_csv(out/'test_metrics.csv',index=False)
    subgroup=subgroup_metrics(test,prediction);subgroup.to_csv(out/'subgroup_metrics.csv',index=False)
    dev.to_csv(out/'development.csv',index=False)
    test.assign(prediction=prediction,residual=prediction-test.price).to_csv(out/'test_predictions.csv',index=False)
    pd.concat([dev[['row_id','group_id']].assign(partition='development'),test[['row_id','group_id']].assign(partition='test')]).to_csv(out/'splits.csv',index=False)
    joblib.dump(selected,out/'price_model.joblib',compress=3)
    portable=export_model(selected);(out/'model.json').write_text(json.dumps(portable,separators=(',',':'),allow_nan=False))
    ridge=candidates()['Ridge · raw price · alpha=30'].fit(dev[FEATURES],dev.price)
    pd.DataFrame({'feature':ridge.named_steps['preprocess'].get_feature_names_out(),'coefficient':ridge.named_steps['regressor'].coef_}).to_csv(out/'ridge_coefficients.csv',index=False)
    # Cover missing values, unseen categories, and source test features in parity checks.
    cases=test[FEATURES].head(40).copy()
    extra=cases.iloc[:3].copy();extra.loc[extra.index[0],'engine_volume']=np.nan;extra.loc[extra.index[1],'model']='Unseen model';extra.loc[extra.index[2],'mileage']=0
    cases=pd.concat([cases,extra],ignore_index=True)
    case_inputs=json.loads(cases.to_json(orient='records'))
    parity=[{'input':case,'expected':float(value)} for case,value in zip(case_inputs,predict_price(selected,cases))]
    (out/'parity_cases.json').write_text(json.dumps(parity,allow_nan=False))
    results={'project':'Used Car Price Explorer','audit':audit,'provenance':provenance,'winner':winner,'selected_baseline':best_baseline,'test':test_rows,
        'development_rows':len(dev),'test_rows':len(test),'development_groups':int(dev.group_id.nunique()),'test_groups':int(test.group_id.nunique()),
        'group_overlap':len(set(dev.group_id)&set(test.group_id)),'candidate_count':len(comparison),'top_drivers':drivers.head(7).to_dict(orient='records'),
        'scope':'Historical listing sample; collection date, market, currency, and mileage units are not documented by the supplied CSV.',
        'test_only_models':sorted(set(test.brand+' / '+test.model)-set(dev.brand+' / '+dev.model)),
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__,'joblib':joblib.__version__},
        'notes':['Price is evaluated on its original recorded scale.','All valid-price luxury and high-mileage listings remain eligible.','Groups are identical predictor configurations, not verified vehicle identities.','Preprocessing is fitted within training folds.','Direct log inverse; point predictions without calibrated intervals.']}
    (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    diagnostic_charts(comparison,test,prediction,drivers,figures)
    print('Test metrics:',json.dumps(test_rows[0]),flush=True)
    return results
