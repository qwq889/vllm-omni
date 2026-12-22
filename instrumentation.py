import os, sys, importlib.machinery, functools, json, dataclasses, collections
from pathlib import Path
base='vllm_omni.diffusion.models.magi2.'
root=Path(os.environ['RUN_LOG'])
def install(mod):
    import torch, torch_npu
    from vllm_omni.diffusion.models.magi2 import attention as a, modeling_magi2 as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc
    orig=mod._npu_options
    @functools.wraps(orig)
    def settings(config,group,device):
        options=orig(config,group,device)
        flags=dataclasses.asdict(options)
        overrides={k:{f:str(v) for f,v in (getattr(config,k,None) or {}).items() if f in flags} for k in ['additional_config','custom_pipeline_args']}
        env={f.name:os.environ.get(f.metadata['env']) for f in dataclasses.fields(options)}
        (root/f'options{group.rank}.json').write_text(json.dumps(dict(flags=flags,overrides=overrides,env=env),indent=2))
        return options
    mod._npu_options=settings
    import time
    from vllm_omni.diffusion.layers import mhc as core
    from vllm_omni.diffusion.models.magi2.layers.npu import normalization as norm
    from torch_npu import profiler as prof
    n=torch.npu
    cls=mod.Magi2Pipeline
    tf=model.Magi2PreviewTransformer
    layer=model.Magi2TransformerLayer
    origreq=cls.forward
    def request(self,*args,**kwargs):
        if not (root/'collect').exists():return origreq(self,*args,**kwargs)
        rank=torch.distributed.get_rank()
        path=root/f'rank{rank}'
        path.mkdir(exist_ok=True)
        log=path/'steps.jsonl'
        def logit(**info):
            with log.open('a') as f:f.write(json.dumps(dict(rank=rank,wall=time.time(),**info))+'\\n')
        patches=[]; events=[]; counts=collections.Counter()
        def begin(k):
            s=n.current_stream()
            start=n.Event(enable_timing=True)
            start.record()
            tag=n.mstx.range_start('M2_'+k,stream=s)
            return start,tag
        def finish(k,b):
            start,tag=b
            n.mstx.range_end(tag)
            end=n.Event(enable_timing=True);end.record()
            events.append((step,k,start,end))
        def wrap(obj,fn,k):
            f=getattr(obj,fn)
            @functools.wraps(f)
            def wrapper(*ar,**kw):
                name=k
                if k=='RMS':
                    t=ar[1] if len(ar)>1 else kw['tensor']
                    name='RMSbf' if t.dtype==torch.bfloat16 and (ar[0].out_dtype or t.dtype)==torch.bfloat16 else 'RMSother'
                if k=='CCU':
                    r=f(*ar,**kw)
                    counts['CCU_hit' if r is not ar[0].group else 'CCU_original']+=1
                    return r
                if k in ('PRElog','PREin') and ar[0].mhc_phi_fused_attn.ndim>2:
                    name=k+'Multi'
                if k in ('PRElog','PREin') and getattr(ar[0].mhc_norm,'num_modality',1)!=1:
                    name=k+'Multi'
                b=begin(name)
                r=f(*ar,**kw)
                finish(name,b)
                if k=='PRElog' and isinstance(r,model.MHCFusedPre):counts['PRE_hit']+=1
                return r
            patches.append((obj,fn,f));setattr(obj,fn,wrapper)
        old=tf.forward
        step=0
        pf=None
        @functools.wraps(old)
        def forward(*ar,**kw):
            nonlocal step,pf
            step+=1
            if not 41<=step<=50:
                if step in (1,40,51,100):logit(step=step,profile=False)
                return old(*ar,**kw)
            if step==41:
                n.synchronize()
                config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,aic_metrics=prof.AiCMetrics.AiCoreNone,mstx=True,data_simplification=False,export_type=prof.ExportType.Db)
                pf=prof.profile(activities=[prof.ProfilerActivity.NPU],record_shapes=False,profile_memory=False,with_stack=False,experimental_config=config,on_trace_ready=prof.tensorboard_trace_handler(str(path),worker_name=f'MagiRank{rank}',analyse_flag=False))
                pf.start()
                for obj,fn,k in [(layer,'_branch_logits','PRElog'),(layer,'_branch_input','PREin'),(layer,'_post_residual','Gates'),(mhc.MHCHandler,'hyper_connect','POST'),(core,'sinkhorn_knopp','SKnative'),(mhc,'try_mhc_sinkhorn','SKfused'),(norm.MultiModalityRMSNorm,'forward','RMS'),(a,'_ulysses_packed_attention_plain','plain'),(a,'_ulysses_packed_attention_overlap','OVL'),(a,'_ccu_alltoall_group','CCU')]:
                    wrap(obj,fn,k)
            logit(step=step,profile=True)
            name=f'Step{step}'
            b=begin(name)
            out=old(*ar,**kw)
            finish(name,b)
            if step==50:
                n.synchronize()
                pf.stop()
                for obj,fn,f in reversed(patches):setattr(obj,fn,f)
                patches.clear()
                with (path/'events.csv').open('w') as f:
                    f.write('step,scope,us\\n')
                    for i,k,x,y in events:f.write(f'{i},{k},{x.elapsed_time(y)*1000:.4f}\\n')
                events.clear()
                logit(done=True,counts=counts,validated=len(a._OVERLAP_VALIDATED),bad=len(a._OVERLAP_BAD_LAYOUTS))
            return out
        tf.forward=forward
        try:out=origreq(self,*args,**kwargs)
        finally:tf.forward=old
        logit(total_steps=step)
        return out
    cls.forward=request
class Finder:
    def find_spec(self,fullname,path,target=None):
        if fullname!=base+'pipeline_magi2': return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        original=spec.loader.exec_module
        def load_module(m):
            original(m)
            install(m)
        spec.loader.exec_module=load_module
        return spec
sys.meta_path.insert(0,Finder())

