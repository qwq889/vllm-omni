from pathlib import Path
import csv,json,hashlib,gzip,shutil,subprocess,sys,tempfile
root=Path(__file__).resolve().parent
def run(d,*cmd):
 subprocess.run([sys.executable,*cmd],cwd=d,check=True,stdout=subprocess.DEVNULL)
def rows(f):
 with f.open(encoding='utf8') as t:return list(csv.DictReader(t))
assert __debug__, "Run without -O"
meta=json.loads((root/'revision.json').read_text())
video=(root.parent/'originals/G/panda.mp4').read_bytes()
assert hashlib.sha256(video).hexdigest()==meta['video_sha256']
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp)
 for label in ['accuracy','rounding']:
  d=t/label
  d.mkdir()
  for f in (root/'records').glob(label+'-*.gz'):
   for line in gzip.decompress(f.read_bytes()).splitlines():
    name,raw=json.loads(line)
    p=(d/name).resolve()
    assert d.resolve() in p.parents and not p.exists()
    p.parent.mkdir(exist_ok=True)
    p.write_text(raw,encoding='utf8',newline='')
  for f in (root/'scripts'/label).glob('*.py'):shutil.copyfile(f,d/f.name)
 run(t/'accuracy','audit.py')
 run(t/'rounding','validate.py')
 run(t/'rounding','summary.py')
 run(t/'rounding','verify_tol.py')
 for name in ['summary.csv','by-layer.csv','results.csv','fp64-tolerance.csv']:
  orig=rows(root/name)
  got=rows(t/('accuracy' if name in ['summary.csv','by-layer.csv'] else 'rounding')/name)
  assert len(orig)==len(got)
  import math
  for a,b in zip(sorted(orig,key=str),sorted(got,key=str)):
   for k in a:
    if a[k]!=b[k]:assert math.isclose(float(a[k]),float(b[k]),rel_tol=1e-10),(name,k)
cases=['off','reject','mixed','resident','0_0.0','1_nan','2_inf','3_-inf','4_nan','5_0.0']
assert (root/'safety-results.txt').read_text().splitlines()==[f'RESULT {k} {[v]*4}' for k,v in zip(cases,[0,2,3,0,0,1,1,1,1,0])]
assert '41 passed' in (root/'ut.log').read_text() and '1 passed' in (root/'native.log').read_text()
pc=(root/'pc.log').read_text()
assert pc.count('Passed')==21 and pc.count('Skipped')==8 and 'rc=0' in pc
print('PASS: recorded accuracy, FP64 attribution, 4 x 100 forwards per run, 10 safety cases, test summaries and G video hash')
