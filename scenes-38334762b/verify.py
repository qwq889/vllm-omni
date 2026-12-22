from pathlib import Path
import gzip,csv,sys,hashlib,subprocess,tempfile,math
root=Path(__file__).resolve().parent
orig=root.parent/'originals'
def rows(p):
 with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__
for scene in ['city','sea']:
 with tempfile.TemporaryDirectory() as d:
  d=Path(d)
  for rank in range(4):
   name=f'rank{rank}.jsonl'
   (d/name).write_bytes(gzip.decompress((root/scene/(name+'.gz')).read_bytes()))
  subprocess.run([sys.executable,str(root/'audit.py')],cwd=d,check=True)
  for file in ['summary.csv','by-layer.csv']:
   a,b=rows(root/scene/file),rows(d/file)
   assert len(a)==len(b)>0
   for x,y in zip(a,b):
    for k,v in x.items():assert v==y[k] or math.isclose(float(v),float(y[k]),rel_tol=1e-10)
data=rows(root/'screen.csv')
assert len(data)==12 and {(x['scene'],x['group']) for x in data}=={(s,g) for s in ['panda','city','sea'] for g in 'BCDG'}
for x in data:
 p=orig/x['group']/(x['scene']+'.mp4')
 assert digest(p)==x['sha256']
 v=float(x['psnr_db'])>=30 and float(x['ssim_rgb'])>=.95
 a=float(x['snr_db'])>=20
 assert [str(v),str(a),str(v and a)]==[x[k] for k in ['video_pass','audio_pass','joint_pass']]
 assert not v and a==(x['scene']=='sea')
for line in (root/'media.sha256').read_text().splitlines():
 h,n=line.split()
 assert digest(orig/'G'/n)==h
print('Verified both four-rank captures, per-layer tables, output hashes and 12 recorded signal decisions.')
