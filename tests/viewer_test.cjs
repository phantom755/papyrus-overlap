// Optional Node.js unit test. The only inputs are the source template and generated data.
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const vm = require('node:vm');
const template = fs.readFileSync(path.join(__dirname,'..','papyrus_overlap','viewer.html'),'utf8');
const scripts = Array.from(template.matchAll(/<script>([\s\S]*?)<\/script>/g));
assert.equal(scripts.length,1);
const pixels = [];
const context = {
    createImageData: (h,w)=>({data: new Uint8ClampedArray(h*w*4)}),
    putImageData: d=>pixels.push(d.data),
};
const nodes = new Map();
const events = {};
function node(){
    return {
        children:[], value:'0', style:{setProperty(k,v){this[k]=v}},
        appendChild(c){this.children.push(c)},replaceChildren(){this.children=[]},
        setAttribute(){},getContext(){return context},
        getBoundingClientRect(){return {left:0,top:0,width:140,height:140}}
    };
}
for(const [,id] of template.matchAll(/ id="([a-z]+)"/g))nodes.set(id,node());
const get=k=>nodes.get(k);
const document={getElementById:get,createElement:node,addEventListener:(name,f)=>{events[name]=f}};
const side=7, radius=3;
function encode(value){return Buffer.alloc(side**3,value).toString('base64')}
function cell(n,mask){
    return {
        name:'test_'+n,ct:encode(70),mask:encode(mask),summary:{n:1,foreground:mask},
        axis:[[0,0,-1],[0,1,0],[1,0,0]],anchor:[14,12,10]
    };
}
const group={root:'test_a',shown:1,n:1,corner:[4,5,6],strict:encode(0),cells:[cell('a',1),cell('b',0)]};
get('report').textContent=JSON.stringify({radius,groups:[group,{...group,n:2}]});
get('alpha').value=80; get('contrast').value=1;
vm.runInNewContext(scripts[0][1],{document,atob:s=>Buffer.from(s,'base64').toString('binary')});
assert.equal(get('position').textContent,'Group ZYX  7, 8, 9');
assert.equal(get('views').children.length,2);
assert.equal(pixels[0].length,7*7*4);
assert.notDeepEqual(pixels[0],pixels[1]);
get('alpha').value=0;get('alpha').oninput();
assert.deepEqual(pixels.at(-2),pixels.at(-1));
get('slice').value=4;get('slice').oninput();
assert.equal(get('position').textContent,'Group ZYX  8, 8, 9');
assert.equal(get('views').children[0].children[3].textContent,'Local ZYX  14, 12, 11');
get('axis').value='2';get('axis').oninput();
events.keydown({key:'ArrowDown',target:{tagName:'BODY'},preventDefault(){}});
assert.equal(get('views').children[0].children[3].textContent,'Local ZYX  15, 12, 11');
get('views').children[0].children[2].children[0].onclick({clientX:135,clientY:10});
assert.equal(get('position').textContent,'Group ZYX  4, 11, 8');
assert.equal(get('views').children[1].children[3].textContent,'Local ZYX  15, 15, 7');
get('reset').onclick();
assert.equal(get('position').textContent,'Group ZYX  7, 8, 9');
get('next').onclick();
assert.equal(get('next').disabled,true);
assert.match(get('headline').textContent,/2 review voxels/);
get('prev').onclick();
assert.equal(get('prev').disabled,true);
console.log('Viewer test passed with generated CT, masks and signed axes.');

for(const [,id] of template.matchAll(/ id="([a-z]+)"/g))nodes.set(id,node());
get('alpha').value=75;get('contrast').value=2;
const row={...group,sample:'target',strict:encode(1),cells:[
    {...cell('original',2),detail:'original'},
    {...cell('extra',1),detail:'extra',transferred:true},
    {...cell('peer',1),detail:'peer'}
]};
get('report').textContent=JSON.stringify({mode:'examples',radius,groups:[row]});
vm.runInNewContext(scripts[0][1],{document,atob:s=>Buffer.from(s,'base64').toString('binary')});
assert.equal(get('title').textContent,'Transferred surfaces');
assert.equal(get('views').children.length,3);
assert.equal(get('strict').checked,false);
assert.equal(get('views').children[0].children[4].textContent,'CT 70 · Unknown');
assert.equal(get('views').children[1].children[4].textContent,'CT 70 · Surface');
assert.deepEqual(pixels.at(-2),pixels.at(-1));
get('strict').checked=true;get('strict').oninput();
assert.deepEqual(pixels.at(-6),pixels.at(-3));
assert.notDeepEqual(pixels.at(-5),pixels.at(-2));
assert.deepEqual(pixels.at(-4),pixels.at(-1));
get('alpha').value=0;get('alpha').oninput();
assert.deepEqual(pixels.at(-3),pixels.at(-1));
assert.deepEqual(pixels.at(-2),pixels.at(-1));
console.log('Transfer gallery rendered and highlighted only the augmented mask.');
