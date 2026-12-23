from dec23_check import pipe,types,torch
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from datetime import timedelta
from pathlib import Path
import tempfile
import torch.distributed as dist
def worker(rank,uri):
 dist.init_process_group('gloo',init_method=uri,world_size=4,rank=rank,timeout=timedelta(seconds=50))
 try:
  group=Magi2ParallelGroup(dist.group.WORLD,4,rank)
  for dp in (4,2):
   for enabled,dlo,err in [(True,True,'MAGI2_NPU_MHC_SINKHORN=0'),(rank==2,True,'agree'),(False,True,None),(True,False,None)]:
    cfg=types.SimpleNamespace(custom_pipeline_args=dict(sinkhorn=enabled,mhc_pre=False,ulysses_overlap=False),additional_config={},parallel_config=types.SimpleNamespace(data_parallel_size=dp,ulysses_degree=4//dp))
    try:
     val=pipe._npu_options(cfg,group,'cpu',mmap_dlo=dlo)
     assert err is None and val.sinkhorn==enabled
    except ValueError as e:
     assert err and err in str(e),e
   dist.barrier()
   print(rank,dp,'PASS',flush=True)
 finally:dist.destroy_process_group()
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  torch.multiprocessing.spawn(worker,args=((Path(d)/'startup').as_uri(),),nprocs=4)
