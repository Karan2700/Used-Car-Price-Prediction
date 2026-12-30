/* Run the shipped app in a deterministic DOM interaction harness. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const root=path.resolve(__dirname,'..'),html=fs.readFileSync(process.argv[2]||path.join(root,'Used_Car_Price_Explorer.html'),'utf8');
const scripts=[...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
const data=JSON.parse(scripts[0]),elements=new Map();
const decode=s=>s.replace(/&quot;/g,'"').replace(/&#39;/g,"'").replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
class Element{
 constructor(id,tag='div'){this.id=id;this.tag=tag;this._value='';this._html='';this.textContent='';this.hidden=false;this.listeners={};}
 get value(){return this._value;}set value(v){this._value=String(v);}
 get innerHTML(){return this._html;}set innerHTML(v){this._html=String(v);if(this.tag==='select'){const option=/<option value="([^"]*)">/.exec(this._html);this.value=option?decode(option[1]):'';}}
 addEventListener(name,callback){(this.listeners[name]??=[]).push(callback);}
 dispatch(name){for(const callback of this.listeners[name]||[])callback({preventDefault(){}});}
}
for(const m of html.matchAll(/<([\w-]+)[^>]*\bid="([^"]+)"[^>]*>/g))elements.set(m[2],new Element(m[2],m[1]));
elements.get('project-data').textContent=scripts[0];
const document={getElementById(id){const element=elements.get(id);assert.ok(element,`Missing element ${id}`);return element;}};
const context=vm.createContext({document,Intl,console});new vm.Script(scripts[1]);new vm.Script(scripts[2]);vm.runInContext(scripts[1],context);vm.runInContext(scripts[2],context);
const el=id=>document.getElementById(id),initial=el('estimate').textContent;
assert.match(initial,/^[\d,]+$/);assert.equal(el('status').textContent,'Estimate updated.');assert.equal(el('rows').textContent,'4,345');assert.match(el('comparables').innerHTML,/<table>/);
el('asking_price').value=20000;el('car-form').dispatch('input');assert.equal(el('estimate').textContent,'—');el('car-form').dispatch('submit');assert.equal(el('asking-section').hidden,false);assert.match(el('asking-comparison').innerHTML,/above|below/);
el('brand').value='BMW';el('brand').dispatch('change');assert.ok(data.support.some(r=>r.brand==='BMW'&&r.model===el('model').value));el('car-form').dispatch('submit');assert.equal(el('status').textContent,'Estimate updated.');assert.match(el('estimate-context').textContent,/BMW/);
el('mileage').value=-1;el('car-form').dispatch('submit');assert.match(el('status').textContent,/outside its valid range/);assert.equal(el('estimate').textContent,'—');
el('mileage').value='';el('car-form').dispatch('submit');assert.match(el('status').textContent,/finite number/);
el('reset').dispatch('click');assert.equal(el('estimate').textContent,initial);assert.equal(el('asking-section').hidden,true);
const sparse=data.support.find(r=>r.n<20);el('brand').value=sparse.brand;el('brand').dispatch('change');el('model').value=sparse.model;el('model').dispatch('change');el('car-form').dispatch('submit');assert.match(el('warnings').innerHTML,/only .* development listings/);
const exampleMatches=context.CarExplorer.comparables(data.reference,data.example,6,data.example_id);assert.ok(!exampleMatches.rows.some(r=>r.row_id===data.example_id));
console.log(JSON.stringify({status:'passed',checks:['initial estimate','recorded metrics','comparable listings','asking-price comparison','stale-result clearing','dependent brand/model selectors','invalid input','missing numeric input','reset','sparse-model warning','source example exclusion'],method:'shipped scripts in DOM harness'}));
