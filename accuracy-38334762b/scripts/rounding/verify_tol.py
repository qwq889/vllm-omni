from pathlib import Path
import json,math,csv
rows=[]
for op in ('pre','post'):
 def read(folder):return {f.stem:json.loads(f.read_text())['stats'] for f in Path(folder).glob(op+'_*.json')}
 a,b=read('metrics'),read('tolerance')
 assert len(a)==len(b)==168 and set(a)==set(b)
 for k,v in a.items():
  w=b[k]
  assert v[0]==w[0] and all(math.isclose(v[i],w[i+1],rel_tol=1e-8) for i in [2,3]) and v[22]==w[9],(k,v[22],w[9])
  rows.append(dict(file=k,elements=int(w[0]),native_over_fp64=int(w[1]),fused_over_fp64=int(w[2]),old_bad_native_over=int(w[7]),old_bad_fused_over=int(w[8]),old_bad_fused_closer=int(w[9])))
 print(op,list(map(sum,zip(*b.values()))),sum(v[1]>0 for v in b.values()),sum(v[2]>0 for v in b.values()))
with open('fp64-tolerance.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
