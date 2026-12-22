from pathlib import Path
import csv,hashlib,math,sys,subprocess as sp,tempfile
root=Path(__file__).resolve().parent
def read(f):
 with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
scores=read(root/'scores.csv')
a={v['id']:v for v in read(root/'signals.csv')}
assert __debug__ and len(scores)==len(a)==15
assert {(x['group'],x['scene']) for x in scores}=={(g,s) for g in 'ABCDG' for s in ['city','panda','sea']}
orig=root.parent/'originals'
for x in scores:
 f=orig/x['group']/(x['scene']+'.mp4')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==x['sha256']
 assert all(x[k]=='NA' for k in ['audio_naturalness','sound_events','av_sync'])
 v=a[x['id']]
 assert int(v['clipped'])==0 and int(v['identical_frames'])==0
 assert int(v['silent_100ms'])==int(x['scene']=='city')
 if x['group']=='A':
  for g in 'EF':assert f.read_bytes()==(orig/g/f.name).read_bytes()
for g in 'ABCDG':
 z=[x for x in scores if x['group']==g]
 means=[sum(int(x[k]) for x in z)/3 for k in ['prompt','structure','motion']]
 print(g,*(round(t,2) for t in means),round(sum(means)/3,2))
if '--decode' in sys.argv:
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp)
  for x in scores:
   (tmp/(x['id']+'.mp4')).write_bytes((orig/x['group']/(x['scene']+'.mp4')).read_bytes())
  sp.run([sys.executable,str(root/'signals.py')],cwd=tmp,check=True,stdout=sp.DEVNULL)
  for x in read(tmp/'signals.csv'):
   for k in x:
    if k!='id':assert math.isclose(float(x[k]),float(a[x['id']][k]),rel_tol=1e-5,abs_tol=1e-6),(x['id'],k)
 print('Decoded signal measurements match.')
print('Verified media mapping and score arithmetic. Model judgments require separate review.')
