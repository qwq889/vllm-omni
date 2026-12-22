import csv,json,glob,collections,math
from pathlib import Path
d=collections.defaultdict(list)
for p in sorted(Path('metrics').glob('*.json')):
 v=json.loads(p.read_text())['stats']
 op,r,t,j=p.stem.split('_')
 for label,s in [('all',v[:32]),('outliers',v[32:])]:
  for key in ['total','step'+t,'call'+j,'rank'+r]:
   d[op,label,key].append(s)
rows=[]
for (op,label,key),a in sorted(d.items()):
 s=list(map(sum,zip(*a)))
 if not s[0]:continue
 n=s[0];r=dict(op=op,scope=label,group=key,tensors=len(a),elements=int(n))
 for i,k in enumerate(['native','fused','fp32_bf16','fp32_raw']):
  r[k+'_mae']=s[2+i]/n
  r[k+'_relL2']=math.sqrt(s[6+i]/s[1])
  if i<3:r[k+'_nearest_pct']=100*s[10+i]/n
 r['floor_mae']=s[24]/n
 r['fused_mae_drop_pct']=100*(1-s[3]/s[2])
 r['fused_mae_wins']=sum(x[3]<x[2] for x in a)
 for i,k in [(13,'fused_closer'),(14,'native_closer'),(15,'different'),(16,'native_eq_staged'),(17,'fused_eq_fp32_bf16'),(18,'fused_eq_control'),(19,'native_eq_fp32_bf16'),(20,'both_explained'),(21,'different_fused_fp32'),(22,'above_threshold'),(23,'nonfinite'),(28,'diff_fused_nearest'),(29,'diff_native_nearest'),(31,'diff_fused_control')]:r[k]=int(s[i])
 rows.append(r)
 if key=='total':
  print(op,label,len(a),int(n),'mae',*[round(s[i]/n,10) for i in (2,3,4,5,24)],'drop %.5f'%r['fused_mae_drop_pct'],'wins',r['fused_mae_wins'],'nearest',*[round(100*s[i]/n,5) for i in (10,11,12)],'closer/other/diff',*[int(s[i]) for i in (13,14,15)],'explain',int(s[20]),'stage/f32/control',*[round(100*s[i]/n,7) for i in (16,17,18)])
if rows:
 with open('results.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
