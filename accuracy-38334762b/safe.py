import torch,torch_npu,torch.distributed as dist,os,json
from types import SimpleNamespace as NS
from datetime import timedelta
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _npu_options
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.sinkhorn_check import check_sinkhorn_step,sinkhorn_result_usable
r=int(os.environ['LOCAL_RANK']);torch.npu.set_device(r);dev=torch.device('npu',r)
dist.init_process_group('hccl',timeout=timedelta(seconds=100))
g=Magi2ParallelGroup(dist.group.WORLD,4,r)
def test(name,f):
 try:f();v=0
 except FloatingPointError:v=1
 except ValueError as e:v=2 if 'AllGather DLO' in str(e) else 3 if 'agree' in str(e) else 4
 z=torch.tensor([v],device=dev,dtype=torch.int32);vs=[torch.empty_like(z) for _ in range(4)]
 dist.all_gather(vs,z)
 if not r: print('RESULT',name,[x.item() for x in vs],flush=True)
for name,b,d in [('off',False,True),('reject',True,True),('mixed',r==2,True),('resident',True,False)]:
 def startup():
  opts=_npu_options(NS(custom_pipeline_args={'mhc_pre':b},additional_config={},parallel_config=NS(ulysses_degree=4)),g,str(dev),mmap_dlo=d)
  assert opts.mhc_pre==b
 test(name,startup)
for i,x in enumerate([0.,float('nan'),float('inf'),-float('inf'),float('nan'),0.]):
 def step():
  with check_sinkhorn_step(dev,g):
   if i!=4 or r==2:
    y=torch_npu.npu_mhc_sinkhorn(torch.randn(64,4,4,device=dev),eps=0.,num_iters=20,out_flag=0)[0]
    if r==2:y[0,0,0]=x
    assert sinkhorn_result_usable(y)
 test(str(i)+'_'+str(x),step)
dist.destroy_process_group()
