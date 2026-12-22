from pathlib import Path
import csv,sys,collections,json,statistics as st
def read(g,n):
 return [z for d in sorted(Path(g).glob("rank?")) for z in csv.DictReader(open(d/(n+'.csv')))]
rows=[]
for g in sys.argv[1:]:
 steps,layers,scopes,ops=[read(g,n) for n in ['steps','layers','scopes','ops']]
 def tab(label,xs,cols,den=40):
  rec=dict(group=g,metric=label)
  for k in cols.split():rec[k]=round(sum(float(z[k]) for z in xs)/den,5)
  rows.append(rec)
  print(label,*[f"{k}={v:.3f}" for k,v in list(rec.items())[2:]])
 tab('step',steps,'wall kernels compute comm intersection uncovered castN cast KERNEL_AICORE KERNEL_AIVEC KERNEL_MIX_AIC KERNEL_MIX_AIV')
 tab('attn',layers,'span commN faN qkv post comm fa overlap exposed q2 q2fa1 work union gap outside')
 for i in range(4):
  sub=[z for z in layers if int(z['rank'])==i]
  tab('r'+str(i),sub,'span qkv post fa overlap q2',10)
 print('positive',sum(float(z['q2fa1'])>1e-7 for z in layers),'of',len(layers))
 for k in sorted(set(z['scope'] for z in scopes)):
  tab(k,[dict(z,calls=1) for z in scopes if z['scope']==k],'calls span n work casts cast')
 for k in sorted(set(z['op'] for z in ops)):
  if any(x in k.lower() for x in ['mhc','rmsnorm','sink','attention','concat','cast']):tab('op_'+k,[z for z in ops if z['op']==k],'n ms')
 print('median wall',st.median(float(z['wall']) for z in steps))
with open('stats.csv','w') as f:
 w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
