const cases=[["panda", "13acbfaa323d", "245d212f87fc"], ["city", "ec91444f6f62", "a8327dac2871"], ["sea", "910cc6f8f678", "31656fbad124"]];
function shuffle(arr,rand){for(let i=arr.length-1;i>0;i--){let j=Math.floor(rand()*(i+1));[arr[i],arr[j]]=[arr[j],arr[i]]}return arr}
function schedule(id){
 let h=2166136261;for(let c of id)h=Math.imul(h^c.charCodeAt(0),16777619);
 let rand=()=>((h=(Math.imul(h,1664525)+1013904223)>>>0)/4294967296);
 let order=shuffle(cases.slice(),rand), sides=shuffle([0,1,rand()<0.5?1:0],rand);
 let items=order.map(([scene,a,b],i)=>({scene,ids:sides[i]?[a,b]:[b,a],kind:'main'}));
 return items
}

const fs = require('node:fs');
const assert = require('node:assert/strict');
for (const id of ['23','56','88']) {
  const r=JSON.parse(fs.readFileSync(__dirname+'/'+id+'.json','utf8'));
  assert.deepEqual(schedule(id),r.items.map(({scene,ids,kind})=>({scene,ids,kind})));
}
console.log('Three presentation orders verified.');
