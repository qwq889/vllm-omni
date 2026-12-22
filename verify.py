"""Run from the evidence checkout with Python 3.10+. No network access needed."""
import csv, hashlib, collections, statistics as st, io, zipfile, json
from pathlib import Path
def sha(x):return hashlib.sha256(x).hexdigest()
for line in Path('SHA256SUMS').read_text().splitlines():
 digest,path=line.split('  ',1)
 assert sha(Path(path).read_bytes())==digest,path
def join(d):
 parts=sorted(d.iterdir())
 assert [p.name for p in parts]==[f'{i:04d}' for i in range(len(parts))]
 return b''.join(p.read_bytes() for p in parts)
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==x,p
 else:p.write_bytes(x)
for p in Path('videos').glob('*/*.sha256'):
 k=p.read_text().strip()
 x=join(Path('parts')/k)
 assert sha(x)==k
 save(Path('out')/p.parent.name/(p.stem+'.mp4'),x)
assert len(list(Path('videos').glob('*/*.sha256')))==19
x=join(Path('trace-parts'))
assert sha(x)==Path('profile.sha256').read_text().strip()
with zipfile.ZipFile(io.BytesIO(x)) as z:
 for n in z.namelist():
  assert not Path(n).is_absolute() and '..' not in Path(n).parts
  save(Path('profile')/n,z.read(n))
def rows(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def num(r,k):return float(r[k])
def avg(rs,k):return st.mean(num(r,k) for r in rs)
def digest(g,scene='panda'):return (Path('videos')/g/(scene+'.sha256')).read_text().strip()
data=collections.defaultdict(list)
for filename,names in [('single.csv',{}),('paired.csv',{}),('combined.csv',{'off':'A0','on':'G'})]:
 for row in rows(filename):
  g=names.get(row['group'],row['group'])
  if row['run'] in ('sea','city'):assert row['sha256']==digest(g,row['run'])
  if not row['run'].isdigit():continue
  assert row['sha256']==digest(g[0])
  data[g].append(row)
assert len(data)==10
for g,rs in data.items():assert len(rs)==(2 if g in ('A2','F2') else 5)
data['A7']=data['A']+data['A2']
data['F7']=data['F']+data['F2']
print('Group  n   HTTP mean / P50 / max    engine mean / P50 / max    peak MiB   mean / median reduction (%)')
for g in ['A','B','C','D','E','F','A2','F2','A7','F7','A0','G']:
 a=data[g];b=data[{'G':'A0','A0':'A0','F2':'A2','A2':'A2','F7':'A7','A7':'A7'}.get(g,'A')]
 def stats(rs,k):
  vals=[num(r,k) for r in rs]
  return [st.mean(vals),st.median(vals),max(vals)]
 print(g,len(a),*[f'{x:.3f}' for k in ('http_s','engine_s') for x in stats(a,k)],max(int(r['peak_MiB']) for r in a),*[f'{100*(1-x/y):+.2f}' for x,y in zip(stats(a,'http_s')[:2],stats(b,'http_s')[:2])])
for g in 'AG':
 d=Path('profile')/g
 assert sha((Path('out')/g/'panda.mp4').read_bytes())==json.load(open('profile-hashes.json'))[g]
 layers=[];steps=[];hits=0
 for rank in range(4):
  sub=d/f'rank{rank}'
  log=[json.loads(line) for line in (sub/'steps.jsonl').read_text().splitlines()]
  assert [z['step'] for z in log if z.get('profile')]==list(range(41,51)) and log[-1]['total_steps']==100
  assert all(v==(g=='G') for v in json.load(open(d/f'options{rank}.json'))['flags'].values())
  stps=rows(sub/'steps.csv')
  assert [int(z['step']) for z in stps]==list(range(41,51))
  steps.extend(stps)
  by=collections.defaultdict(list)
  for z in rows(sub/'timeline.csv'):by[z['step'],z['layer']].append(z)
  assert len(by)==400
  for z in rows(sub/'layers.csv'):
   events=by.pop((z['step'],z['layer']))
   cs=[e for e in events if 'alltoall' in e['op'].lower()]
   fa=[e for e in events if 'AttentionScore' in e['op']]
   assert (len(cs),len(fa))==((2,1) if g=='A' else (3,2))
   def overlap(c,f):return max(0,min(num(c,'end_us'),num(f,'end_us'))-max(num(c,'start_us'),num(f,'start_us')))/1000
   both=sum(overlap(c,f) for c in cs for f in fa)
   assert abs(both-num(z,'overlap'))<1e-6
   if g=='G':assert abs(both-overlap(cs[1],fa[0]))<1e-6
   hits+=both>0
   layers.append(z)
  assert not by
  ops=rows(sub/'ops.csv')
  for op,count in [('MhcPre',72),('MhcPost',80),('MhcSinkhorn',80)]:
   for i in range(41,51):
    assert sum(int(z['n']) for z in ops if z['op']==op and int(z['step'])==i)==(count if g=='G' else 0)
 assert hits==(1600 if g=='G' else 0)
 print(g,'Transformer ms',avg(steps,'wall'),'Attention ms',40*avg(layers,'span'),'overlaps',hits,'overlap ms',40*avg(layers,'overlap'))
 if g=='G':print('QKV2 coverage %',100*avg(layers,'overlap')/avg(layers,'q2'),'all communication %',100*avg(layers,'overlap')/avg(layers,'comm'))
print('Verified. Open profile/OVL.html and out/<group>/<scene>.mp4.')

