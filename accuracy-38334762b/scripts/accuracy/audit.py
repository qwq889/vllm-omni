import json,glob,collections,math,csv
from pathlib import Path
data=[]
for rank in range(4):
 rows=[json.loads(x) for x in open('rank%d.jsonl'%rank)]
 assert len([x for x in rows if x.get('begin')])==1
 assert [v['step'] for v in rows if 'counts' in v]==list(range(1,101))
 assert all(v['counts']==dict(PRE=80,PREok=72,SK=80,SKok=80,POST=80,POSTok=80) for v in rows if 'counts' in v)
 assert all(v['iterations']==20 and v['epsilon']==1e-12 for v in rows if 'iterations' in v)
 data.extend([x for x in rows if 'op' in x])
ops=['PRE_input','PRE_post','PRE_res','POST','SK','SK_zero_vs_eager','SK_op_vs_zero']
def good(x):
 return x['finite'] and x['dtype']==x['refdtype'] and x['bad']==0 and (not x['negative'] and max(x['row'],x['col'])<=.001 if 'row' in x else x['l2']<=(.005 if x['dtype']=='torch.bfloat16' else .001))
def agg(op,g):
 n=sum(x['n'] for x in g)
 b=sum(x['bad'] for x in g)
 return dict(op=op,tensors=len(g),passed=sum(good(x) for x in g),elements=n,failed_elements=b,failed_ppm=1e6*b/n,MAE=sum(x['mae']*x['n'] for x in g)/n,max_abs=max(x['max'] for x in g),max_rel_L2=max(x['l2'] for x in g),nonfinite_tensors=sum(not x['finite'] for x in g),max_row_delta=max(x.get('row',0) for x in g),max_col_delta=max(x.get('col',0) for x in g))
def save(f,rows):
 with open(f,'w') as out:
  w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=[];by=[]
for op in ops:
 g=[x for x in data if x['op']==op]
 assert len(g)==168 and {(x['rank'],x['step'],x['call']) for x in g}=={(r,t,j) for r in range(4) for t in [1,10,25,50,75,90,100] for j in [4,5,40,41,74,75]}
 s.append(agg(op,g))
 for j in [4,5,40,41,74,75]:
  by.append(dict(layer=j//2,branch=['attn','mlp'][j%2],**agg(op,[x for x in g if x['call']==j])))
save('summary.csv',s);save('by-layer.csv',by)
print('PASS coverage')
