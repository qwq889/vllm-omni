import sys,sqlite3,csv,json,collections,bisect
from pathlib import Path
def merge(xs):
 out=[]
 for a,b,*_ in sorted(xs):
  if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
  else:out.append([a,b])
 return out
def dur(xs):return sum(b-a for a,b in merge(xs))/1e6
def overlap(x,y):return dur(x)+dur(y)-dur(x+y)
def write(path,data):
 with open(path,'w') as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def parse(g,r):
 d=Path(g)/f'rank{r}'
 p=next(d.rglob('msprof_*.db'))
 db=sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True)
 Q=db.execute
 s=dict(Q('select id,value from STRING_IDS'))
 marks=[(a,b,t[3:]) for a,b,t in Q("select t.startNs,t.endNs,s.value from mstx_events m join string_ids s on s.id=m.message join task t using(connectionId) where s.value like 'M2_%' order by t.startNs")]
 kernels=[(a,b,s[o],s[t],st) for a,b,t,o,st in Q('select t.startNs,t.endNs,t.taskType,c.opType,t.streamId from compute_task_info c join task t using(globalTaskId) order by t.startNs')]
 comm=[(a,b,s.get(o,o),num) for a,b,o,num in Q('select startNs,endNs,opType,count from communication_op order by startNs')]
 print(g,r,len(marks),len(kernels),collections.Counter(c[2] for c in comm),flush=True)
 def cut(arr,a,b):return arr[bisect.bisect_left(arr,(a,)):bisect.bisect_left(arr,(b,))]
 steps=[];ops=[];layers=[];scopes=[];timeline=[]
 for a,b,name in marks:
  if not name.startswith('Step'):continue
  step=int(name[4:]); tag=dict(group=g,rank=r,step=step)
  K=cut(kernels,a,b); C=cut(comm,a,b)
  cnt=collections.Counter();tot=collections.Counter();tasks=collections.Counter()
  for x,y,k,t,st in K:
   cnt[k]+=1;tot[k]+=(y-x)/1e6;tasks[t]+=(y-x)/1e6
  for k in cnt:ops.append(dict(**tag,op=k,n=cnt[k],ms=tot[k]))
  steps.append(dict(**tag,wall=(b-a)/1e6,kernels=len(K),compute=dur(K),comm=dur(C),intersection=overlap(K,C),uncovered=(b-a)/1e6-dur(K+C),castN=cnt['Cast'],cast=tot['Cast'],**tasks))
  idx=0
  for l,h,t in cut(marks,a,b):
   if t.startswith('Step'):continue
   ks=cut(K,l,h)
   scopes.append(dict(**tag,scope=t,span=(h-l)/1e6,n=len(ks),work=sum(y-x for x,y,*_ in ks)/1e6,casts=sum(k=='Cast' for x,y,k,*_ in ks),cast=sum(y-x for x,y,k,*_ in ks if k=='Cast')/1e6))
   if t not in ['plain','OVL']:continue
   idx+=1
   cs=cut(C,l,h)
   fa=[z for z in ks if 'AttentionScore' in z[2]]
   if idx==1 and step==41:print('sample',[(round((x-l)/1e3),round((y-x)/1e3),k,u) for x,y,k,u in cs],[(round((x-l)/1e3),round((y-x)/1e3),k,st) for x,y,k,_,st in ks][:28],flush=True)
   for x,y,k,*_ in cs+fa:timeline.append(dict(**tag,layer=idx,start_us=(x-l)/1e3,end_us=(y-l)/1e3,op=k))
   pre=cs[:-1];post=cs[-1:]
   layers.append(dict(**tag,layer=idx,span=(h-l)/1e6,commN=len(cs),faN=len(fa),qkv=dur(pre),post=dur(post),comm=dur(cs),fa=dur(fa),overlap=overlap(cs,fa),exposed=dur(cs)-overlap(cs,fa),q2=dur(pre[1:]),q2fa1=overlap(pre[1:],fa[:1]),work=dur(ks),union=dur(ks+cs),gap=(h-l)/1e6-dur(ks+cs),outside=sum(y>h for x,y,*_ in cs+ks)))
  assert idx==40
 assert len(steps)==10
 for n in ['steps','layers','ops','scopes','timeline']:write(d/(n+'.csv'),locals()[n])
 print('layers',collections.Counter((z['commN'],z['faN']) for z in layers),[k for k in cnt if 'mhc' in k.lower() or 'sink' in k.lower()],flush=True)
for i in sys.argv[2:] or range(4):parse(sys.argv[1],int(i))
