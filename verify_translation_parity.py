"""Development-only parity check against the submitted JavaScript ZIPs (Node required)."""
import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np
from a1_planner import plan
from a2_forest import Forest

base=Path(__file__).resolve().parent.parent
with zipfile.ZipFile(base/'Assignment 1/assignment 1 submission.zip') as z: planner=z.read('planner.js').decode()
with zipfile.ZipFile(base/'Assignment 2/assignment 2.zip') as z: picker=z.read('picker.js').decode()
cases=[dict(cash=1000,fee=5,current=[],goals=[dict(symbol='X',quantity=q,price=1)],useTolerance=False) for q in [0,1,9,10,13,37,99,100,105]]
cases += [dict(cash=0,fee=5,current=[dict(symbol='A',quantity=10,price=100,sellOnly=True)],goals=[dict(symbol='B',quantity=1,price=100)]),dict(cash=1000,fee=5,current=[],goals=[dict(symbol='X',quantity=105,price=1)],useTolerance=True,tolerance=5)]
rng=np.random.default_rng(12); x=rng.normal(size=(120,6)); y=(x[:,0]+x[:,1]*.4>0).astype(int)
script="""
let text=''; process.stdin.on('data',d=>text+=d); process.stdin.on('end',()=>{
const p=JSON.parse(text), vm=require('vm');
function load(source){const context={module:{exports:{}}}; vm.runInNewContext(source,context); return context.module.exports;}
const A=load(p.planner),B=load(p.picker),rng=B.random(),rows=p.x.map((x,i)=>({x,y:p.y[i]})),forest=[];
for(let t=0;t<7;t++){const sample=Array.from({length:rows.length},()=>rows[Math.floor(rng()*rows.length)]); forest.push(B.trainTree(sample,5,rng));}
process.stdout.write(JSON.stringify({plans:p.cases.map(c=>A.planTrades(c)),scores:p.x.map(x=>B.confidence(forest,x))}));
});
"""
result=json.loads(subprocess.run(['node','-e',script],input=json.dumps(dict(planner=planner,picker=picker,cases=cases,x=x.tolist(),y=y.tolist())),text=True,capture_output=True,check=True).stdout)
for case,original in zip(cases,result['plans']):
    current={r['symbol']:r['quantity'] for r in case['current']}; target={r['symbol']:r['quantity'] for r in case['goals']}
    prices={r['symbol']:r['price'] for r in case['current']+case['goals']}
    restricted={r['symbol'] for r in case['current'] if r.get('sellOnly')}
    trades,cash=plan(current,target,prices,case['cash'],case['fee'],restricted,case.get('tolerance',0))
    assert len(trades)==len(original['trades'])
    assert cash==original['finalCash']
np.testing.assert_array_equal(Forest(7,5).fit(x,y).confidence(x),result['scores'])
print('PASS: 11 A1 scenarios match original trade counts/cash; all 120 A2 vote fractions match exactly.')
