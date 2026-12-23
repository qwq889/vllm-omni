import os,sys,types,logging,ast,dataclasses,pytest,torch
from pathlib import Path
from unittest.mock import Mock
root=Path.cwd()
prefix='vllm_omni.diffusion.models.magi2'
def mod(name,**kw):
 m=types.ModuleType(name);m.__dict__.update(kw);sys.modules[name]=m;return m
for name in ['vllm_omni','vllm_omni.diffusion','vllm_omni.diffusion.models','vllm_omni.diffusion.layers']:
 mod(name,__path__=[str(root/name.replace('.','/'))])
mod('vllm.logger',init_logger=logging.getLogger)
mod('vllm.triton_utils',HAS_TRITON=False,tl=Mock(),triton=types.SimpleNamespace(jit=lambda f:f))
mod('vllm_omni.diffusion.layers.custom_op',CustomOp=torch.nn.Module)
mod('vllm_omni.diffusion.layers.swiglu7',SwiGLU7=Mock)
mod('vllm_omni.diffusion.layers.rope',apply_rotary_emb_torch_npu=Mock())
mod('vllm_omni.platforms',current_omni_platform=types.SimpleNamespace(is_npu=lambda:False,is_cuda=lambda:False,is_musa=lambda:False))
mod('vllm_omni.diffusion.attention.backends.abstract',AttentionMetadata=object)
mod('vllm_omni.diffusion.attention.layer',Attention=Mock)
mod('vllm_omni.diffusion.utils.torch_utils',add_stored_gemm_outputs=Mock())
mod('diffusers.schedulers.scheduling_utils',SchedulerMixin=object)
mod('vllm_omni.diffusion.distributed.cfg_parallel',CFGParallelMixin=object)
mod('vllm_omni.diffusion.distributed.parallel_state',get_classifier_free_guidance_world_size=lambda:1)
mod('vllm_omni.diffusion.models.schedulers',FlowUniPCMultistepScheduler=Mock)
mod(prefix+'.preview_data_proxy',Magi2DataProxy=object,ModelInput=object)
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2NpuOptions
p=root/prefix.replace('.','/')/'pipeline_magi2.py'
pipe=mod(prefix+'.pipeline_magi2',os=os,torch=torch,dist=torch.distributed,fields=dataclasses.fields,Magi2NpuOptions=Magi2NpuOptions)
tree=ast.parse(p.read_text('utf8'))
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Magi2Pipeline")
cls.bases=[ast.parse("torch.nn.Module",mode="eval").body]
cls.body=[n for n in cls.body if getattr(n,"name",None)=="__init__"]
from vllm_omni.diffusion.models.magi2 import configuration_magi2
pipe.MAGI2_PREVIEW_CONFIG=configuration_magi2.MAGI2_PREVIEW_CONFIG
pipe.OffloadStrategy=types.SimpleNamespace(DISTRIBUTED_LAYER_WISE="distributed")
pipe.DIT_COMPONENT="dit"
for key in ("current_omni_platform","_validate_native_topology","_resolve_checkpoint_root","offload_streams_blocks","resolve_offload","get_magi2_replica_group"):
 setattr(pipe,key,None)
tree.body=[n for n in tree.body if getattr(n,'name',None) in ('_config_value','_npu_options','_env_flag','Magi2Pipeline') or isinstance(n,ast.ImportFrom) and n.module=='__future__']
exec(compile(tree,str(p),'exec'),vars(pipe))
if __name__=='__main__':
 sys.exit(pytest.main(['--noconftest','-c',str(Path(__file__).with_name('empty.ini')),'--disable-warnings','--tb=short','-q','tests/diffusion/models/magi2/test_mhc_fast_path_guards.py',*sys.argv[1:]]))

