/* Compare independently computed Python expectations with browser inference. */
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'..'),api=require(path.join(root,'web/inference.js'));
const fixture=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const model=JSON.parse(fs.readFileSync(path.join(root,'artifacts/model.json'),'utf8'));
const cases=JSON.parse(fs.readFileSync(path.join(root,'artifacts/parity_cases.json'),'utf8'));
let selectedMax=0,familyMax=0;
for(const c of cases)selectedMax=Math.max(selectedMax,Math.abs(api.predict(model,c.input)-c.expected));
assert.ok(selectedMax<1e-5,'Selected-model prediction mismatch: '+selectedMax);
for(const family of fixture.families)family.inputs.forEach((input,i)=>{const actual=api.predict(family.model,input),expected=family.expected[i],error=Math.abs(actual-expected);familyMax=Math.max(familyMax,error);assert.ok(error<=1e-5+Math.abs(expected)*1e-10,family.name+': '+error);});
const html=fs.readFileSync(path.join(root,'Used_Car_Price_Explorer.html'),'utf8');
const embedded=JSON.parse(/<script id="project-data" type="application\/json">([\s\S]*?)<\/script>/.exec(html)[1]);
assert.deepEqual(embedded.model,model);assert.deepEqual(embedded.results,JSON.parse(fs.readFileSync(path.join(root,'artifacts/results.json'),'utf8')));
assert.equal(embedded.reference.length,embedded.results.development_rows);
for(const c of fixture.matching){const result=api.comparables(embedded.reference,c.input,6,c.exclude_id);assert.deepEqual(result.rows.map(r=>r.row_id),c.ids);assert.equal(result.available,c.available);assert.equal(result.label,c.label);}
const hash=crypto.createHash('sha256').update(fs.readFileSync(path.join(root,'data/raw/used_cars.csv'))).digest('hex');assert.equal(hash,fixture.source_sha256);
console.log(JSON.stringify({status:'passed',selected_model:{cases:cases.length,max_absolute_error:selectedMax},all_families:{configurations:fixture.families.length,predictions:fixture.families.reduce((n,f)=>n+f.inputs.length,0),max_absolute_error:familyMax},comparable_cases:fixture.matching.length,embedded_assets:'matched',source_sha256:hash,dashboard_sha256:crypto.createHash('sha256').update(html).digest('hex')}));
