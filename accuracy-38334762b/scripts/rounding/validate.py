from pathlib import Path
import json,collections,csv
expected={f'{op}_{r}_{t:03}_{j:02}' for op in ['pre','post'] for r in range(4) for t in [1,10,25,50,75,90,100] for j in [4,5,40,41,74,75]}
actual={f.stem for f in Path('metrics').glob('*.json')}
assert actual==expected
last={}
for r in range(4):
 rows=[json.loads(l) for l in open('rank%d.jsonl'%r) if 'counts' in l]
 assert [x['step'] for x in rows]==list(range(1,101))
 assert all(x['counts']==dict(PRE=80,PREok=72,POST=80,POSTok=80) for x in rows)
 for v in map(json.loads,open('../accuracy/rank%d.jsonl'%r)):
  if v.get('op') in ('PRE_input','POST'):
   k='{}_{}_{:03}_{:02}'.format(v['op'].split('_')[0].lower(),r,v['step'],v['call'])
   last[k]=v['bad']
for k in actual:
 a=json.loads(Path('metrics/'+k+'.json').read_text())['stats']
 assert a[22]==last[k],(k,a[22],last[k])

print('PASS 336 full tensors, prior exceedance counts matched per tensor, 4 ranks x 100 steps')
