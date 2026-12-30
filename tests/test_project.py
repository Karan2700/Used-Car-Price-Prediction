"""Functional checks for grouping, leakage, evaluation, and matching."""
import json,sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from usedcars.data import prepare_data,clean_frame,FEATURES
from usedcars.modeling import FeatureBuilder,MedianRegressor,split_data,find_comparables,validate_car,metrics
from sklearn.model_selection import GroupKFold

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.frame,cls.audit,cls.provenance=prepare_data(ROOT);cls.dev,cls.test=split_data(cls.frame)
    def test_cleaning_accounting_and_data_integrity(self):
        self.assertEqual(self.audit['source_rows'],4345)
        self.assertEqual(self.audit['analysis_rows'],4345-self.audit['missing_or_invalid_price_rows']-self.audit['duplicate_labeled_rows_removed'])
        self.assertTrue((self.frame.price>0).all());self.assertTrue(self.frame.engine_volume.dropna().between(.00001,10).all())
        raw=pd.read_csv(ROOT/'data/raw/used_cars.csv').drop(columns='Model')
        with self.assertRaisesRegex(ValueError,'columns'):clean_frame(raw)
    def test_groups_never_cross_partitions_or_folds(self):
        self.assertFalse(set(self.dev.group_id)&set(self.test.group_id))
        for a,b in GroupKFold(5).split(self.dev,groups=self.dev.group_id):self.assertFalse(set(self.dev.iloc[a].group_id)&set(self.dev.iloc[b].group_id))
    def test_group_identity_is_independent_of_price(self):
        raw=pd.read_csv(ROOT/'data/raw/used_cars.csv').iloc[:12].copy();a,_=clean_frame(raw);raw['Price']*=2;b,_=clean_frame(raw)
        self.assertEqual(a.group_id.tolist(),b.group_id.tolist())
    def test_target_and_identifiers_are_excluded_from_features(self):
        builder=FeatureBuilder(engineered=True);before=builder.transform(self.dev)
        changed=self.dev.assign(price=-1,row_id=-1,group_id='changed')
        pd.testing.assert_frame_equal(before,builder.transform(changed))
        self.assertFalse({'price','row_id','group_id'}&set(before))
    def test_training_fitted_median_fallbacks(self):
        model=MedianRegressor('model').fit(self.dev[FEATURES],self.dev.price)
        example=self.dev[FEATURES].iloc[:1].copy();brand=example.iloc[0].brand;example['model']='Unknown'
        self.assertEqual(model.predict(example)[0],self.dev.loc[self.dev.brand==brand,'price'].median())
        example['brand']='Unknown';self.assertEqual(model.predict(example)[0],self.dev.price.median())
    def test_matching_does_not_use_price(self):
        car=self.dev.dropna(subset=['mileage','engine_volume','year']).iloc[0][FEATURES].to_dict()
        a,label,count=find_comparables(self.dev,car)
        b,other,other_count=find_comparables(self.dev.assign(price=self.dev.price.to_numpy()[::-1]),car)
        self.assertEqual(a.row_id.tolist(),b.row_id.tolist());self.assertEqual(label,other);self.assertEqual(count,other_count)
        self.assertTrue((a.brand==car['brand']).all())
    def test_example_excluded_from_comparables(self):
        example=self.dev.dropna(subset=['mileage','engine_volume','year']).iloc[0]
        rows,_,_=find_comparables(self.dev,example[FEATURES].to_dict(),exclude_id=int(example.row_id))
        self.assertNotIn(example.row_id,rows.row_id.tolist())
    def test_invalid_inputs_and_support_warnings(self):
        car=self.dev.dropna(subset=['mileage','engine_volume','year']).iloc[0][FEATURES].to_dict()
        self.assertFalse(validate_car(car,self.dev)[0]);car['mileage']=-1;self.assertTrue(validate_car(car,self.dev)[0])
        car['mileage']=float('nan');self.assertTrue(validate_car(car,self.dev)[0]);car['mileage']=999999;self.assertTrue(validate_car(car,self.dev)[1])
        car['model']='Unknown';self.assertTrue(validate_car(car,self.dev)[0])
    def test_metrics_use_original_price_units(self):
        result=metrics([1000,2000],[1100,1800]);self.assertAlmostEqual(result['mae'],150);self.assertAlmostEqual(result['rmse'],np.sqrt(25000));self.assertEqual(result['within_20_percent'],1)
    def test_notebook_has_executed_outputs(self):
        book=json.loads((ROOT/'Used_Car_Price_Analysis.ipynb').read_text());self.assertEqual(book['metadata']['execution_status'],'completed')
        cells=[c for c in book['cells'] if c['cell_type']=='code'];self.assertEqual(len(cells),12)
        self.assertTrue(all(c['execution_count'] is not None for c in cells));self.assertFalse(any(o['output_type']=='error' for c in cells for o in c['outputs']))
if __name__=='__main__':unittest.main()
