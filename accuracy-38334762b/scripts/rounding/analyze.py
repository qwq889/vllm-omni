import torch,os,ctypes as ct,math,time,json
from pathlib import Path
torch.set_num_threads(12)
root=Path(Path('scratch').read_text().strip())
lib=ct.CDLL('./compare.so')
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
 assert out[0]==z.numel() and out[22]==out[32] and out[23]==0 and out[30]==0
 if file.name.endswith('001_04.pt'):
  t=16
  if post:
   ref=(data['a'][:t].double().unsqueeze(-1)*x[:t].double().unsqueeze(1)).sum(2)+data['p'][:t].double().unsqueeze(-1)*data['u'][:t].double().unsqueeze(1)
  else:
   ref=(coeff[0][:t].unsqueeze(-1)*x[:t].double()).sum(1)
  check=torch.zeros_like(out)
  lib.run(t,h,post,*[v.data_ptr() if v is not None else None for v in args+coeff+[check]])
  for i,v in enumerate([z,y]):
   assert math.isclose(check[2+i],(v[:t].double()-ref).abs().sum().item(),rel_tol=1e-9)
   mant,ex=torch.frexp(ref)
   target=torch.ldexp(torch.round(mant*256)/256,ex)
   print("direct check",check[10+i].item(),(v[:t]==target).sum().item(),"via torch", (v[:t]==ref.bfloat16()).sum().item(),flush=True)
   assert check[10+i]==(v[:t]==target).sum()
  print('check',file.name,flush=True)
 return dict(file=file.name,stats=out.tolist())
done=set()
for p in Path('.').glob('metrics/*.json'):done.add(p.stem)
while len(done)<336:
 files=[f for f in sorted(root.glob('*.pt'),key=lambda f:f.name.split('_')[2]) if f.stem not in done]
 if not files: time.sleep(2);continue
 for f in files:
  v=calc(f)
  Path('metrics/'+f.stem+'.json').write_text(json.dumps(v))
  done.add(f.stem)
  if len(done)%12==0:print(time.ctime(),len(done),flush=True)
print('DONE')
