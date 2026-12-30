/* Portable inference and matching for the fitted Python workflow. */
(function(root){
'use strict';
function vector(model,car){
  const row={...car,model_key:car.brand+' / '+car.model};
  if(model.engineered)row.log_mileage=car.mileage==null?null:Math.log1p(car.mileage);
  const x=model.numeric.map((key,i)=>{let value=row[key];if(value==null||!Number.isFinite(value))value=model.imputer[i];return model.mean?(value-model.mean[i])/model.scale[i]:value;});
  model.categorical.forEach((key,i)=>model.categories[i].forEach(category=>x.push(row[key]===category?1:0)));
  return x;
}
function treeValue(tree,x){let i=0;while(tree.left[i]!==-1)i=x[tree.feature[i]]<=tree.threshold[i]?tree.left[i]:tree.right[i];return tree.value[i];}
function predict(model,car){
  if(model.kind==='median'){
    const fallback=model.level==='global'?model.global:(model.brand[car.brand]??model.global);
    return Math.max(0,model.level==='model'?(model.models.find(r=>r.brand===car.brand&&r.model===car.model)?.price??fallback):fallback);
  }
  const x=vector(model,car);let y;
  if(model.kind==='linear')y=model.intercept+model.coefficients.reduce((s,c,i)=>s+c*x[i],0);
  else if(model.kind==='svr')y=model.intercept+model.support_vectors.reduce((sum,v,i)=>sum+model.dual_coefficients[i]*Math.exp(-model.gamma*v.reduce((total,value,j)=>total+(value-x[j])**2,0)),0);
  else if(model.kind==='forest'){const z=x.map(Math.fround);y=model.trees.reduce((s,t)=>s+treeValue(t,z),0)/model.trees.length;}
  else if(model.kind==='boosting'){const z=x.map(Math.fround);y=model.intercept+model.learning_rate*model.trees.reduce((s,t)=>s+treeValue(t,z),0);}
  else throw Error('Unsupported model');
  return Math.max(0,model.log_target?Math.expm1(y):y);
}
function comparables(reference,car,k=6,excludeId=null){
  const brand=reference.filter(r=>r.brand===car.brand&&r.row_id!==excludeId);
  const model=brand.filter(r=>r.model===car.model),body=brand.filter(r=>r.body===car.body);
  const stages=[['Same brand/model · year within 2 · mileage within 25%',model,2,.25],['Same brand/model · year within 4 · mileage within 50%',model,4,.5],['Same brand/body · year within 2 · mileage within 25%',body,2,.25],['Same brand/body · year within 4 · mileage within 50%',body,4,.5]];
  let rows=[],label='No comparable listings';
  for(const [name,pool,years,tolerance] of stages){label=name;rows=pool.filter(r=>r.mileage!=null&&r.year!=null&&Math.abs(r.year-car.year)<=years&&Math.abs(r.mileage-car.mileage)/Math.max(car.mileage,1)<=tolerance);if(rows.length>=3)break;}
  const distance=r=>Math.abs(r.year-car.year)/4+Math.abs(r.mileage-car.mileage)/Math.max(car.mileage,1);
  const available=rows.length;rows.sort((a,b)=>distance(a)-distance(b)||a.row_id-b.row_id);
  return {rows:rows.slice(0,k),label,available};
}
function validate(car,data){
  const errors=[],warnings=[];
  for(const key of data.numeric){const value=car[key];if(!Number.isFinite(value)){errors.push(key+' must be a finite number.');continue;}
    if(key==='mileage'&&value<0||key==='engine_volume'&&!(value>0&&value<=10)||key==='year'&&(value<1886||value>2100||!Number.isInteger(value)))errors.push(key+' is outside its valid range.');
    if(value<data.ranges[key][0]||value>data.ranges[key][1])warnings.push(key.replaceAll('_',' ')+' is outside the development range.');
  }
  const location=data.support.find(r=>r.brand===car.brand&&r.model===car.model);
  if(!location)errors.push('Choose a supported brand and model.');else if(location.n<20)warnings.push(`This brand/model has only ${location.n} development listings.`);
  for(const key of ['body','engine_type','registration'])if(!data.options[key].includes(car[key]))errors.push('Choose a supported '+key.replaceAll('_',' ')+'.');
  if(location&&!data.combinations.some(r=>['brand','model','body','engine_type','registration'].every(key=>r[key]===car[key])))warnings.push('This combination of body, engine type, and registration is absent for the selected model.');
  return {errors,warnings,support:location};
}
const api={vector,treeValue,predict,comparables,validate};
if(typeof module!=='undefined'&&module.exports)module.exports=api;root.CarExplorer=api;
})(typeof globalThis!=='undefined'?globalThis:this);
