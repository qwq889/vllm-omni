import torch,os,ctypes as ct,math,time,json
from pathlib import Path
torch.set_num_threads(12)
root=Path(Path('scratch').read_text().strip())
lib=ct.CDLL('./tol.so')
lib.run.argtypes=[ct.c_int]*3+[ct.c_void_p]*10
lib.run.restype=None
def calc(file):
 data=torch.load(file,weights_only=True,map_location='cpu')
 x,z,y=[data[k] for k in ['x','z','y']]
 post='post' in file.name
 n,ns,h=x.shape
 assert ns==4 and z.shape==y.shape==((n,4,h) if post else (n,h))
 args=[x,z,y]
 if post:
  args+=[data[k] for k in ['a','u','p']]
  assert [list(v.shape) for v in args[3:]]==[[n,4,4],[n,h],[n,4]]
  coeff=[None]*3
 else:
  args+=[None]*3
  def gate(dt):
   v=x.flatten(1).to(dt)
   norm=v*torch.rsqrt((v*v).mean(-1,keepdim=True)+data['eps'])
   logits=(norm*(data['w'].flatten().to(dt)+1))@data['phi'].to(dt)
   return torch.sigmoid((data['alpha'].to(dt)/math.sqrt(4*h))*logits+data['bias'].to(dt))
  coeff=[gate(torch.float64),gate(torch.float32),data['coeff']]
  assert all(v.shape==(n,4) and v.is_contiguous() for v in coeff)
  assert [v.dtype for v in coeff]==[torch.float64,torch.float32,torch.float32]
 assert all(v is None or v.dtype==torch.bfloat16 and v.is_contiguous() for v in args)
 out=torch.zeros(64,dtype=torch.float64)
 lib.run(n,h,post,*[v.data_ptr() if v is not None else None for v in args+coeff+[out]])
 assert out[0]==z.numel()
 return dict(file=file.name,stats=out.tolist()[:10])
done=set()
for p in Path('.').glob('tolerance/*.json'):done.add(p.stem)
while len(done)<336:
 files=[f for f in sorted(root.glob('*.pt'),key=lambda f:f.name.split('_')[2]) if f.stem not in done]
 if not files: time.sleep(2);continue
 for f in files:
  v=calc(f)
  Path('tolerance/'+f.stem+'.json').write_text(json.dumps(v))
  done.add(f.stem)
  if len(done)%12==0:print(time.ctime(),len(done),flush=True)
print('DONE')
