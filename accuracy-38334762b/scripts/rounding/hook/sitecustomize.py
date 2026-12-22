import os, sys, importlib.machinery, functools, json, time
base='vllm_omni.diffusion.models.magi2.'
def install(mod):
    import torch, torch_npu
    from vllm_omni.diffusion.models.magi2 import attention as a
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer as model
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2TransformerLayer as layer
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc as m
    from vllm_omni.diffusion.layers.mhc import sinkhorn_knopp,MHCMix
    import numpy as np
    step=0
    counts={}
    active=False
    def emit(**v):
        r=torch.distributed.get_rank()
        with open(os.environ['RUN_LOG']+'/rank%d.jsonl'%r,'a') as f: f.write(json.dumps(dict(rank=r,step=step,**v))+'\n')
    def pick(k,success):
        if not active:return None
        j=counts.get(k,0);counts[k]=j+1
        if success:counts[k+'ok']=counts.get(k+'ok',0)+1
        if success and step in [1,10,25,50,75,90,100] and j//2 in [2,20,37]:return j
    def save(kind,j,**xs):
        r=torch.distributed.get_rank()
        dest=os.environ['ROUND_DIR']+'/%s_%d_%03d_%02d.pt'%(kind,r,step,j)
        data={k:v.detach().cpu().contiguous().clone() if isinstance(v,torch.Tensor) else v for k,v in xs.items()}
        torch.save(data,dest+'.part')
        os.rename(dest+'.part',dest)
    orig=layer._branch_logits
    @functools.wraps(orig)
    def pre(self,streams,branch,dispatcher):
        y=orig(self,streams,branch,dispatcher)
        j=pick('PRE',hasattr(y,'branch_input'))
        if j is not None:
            h=self.mhc_handler
            phi=getattr(self,'mhc_phi_fused_'+branch)
            logits=h.compute_logits(h.flatten(streams),functools.partial(self.mhc_norm,modality_dispatcher=dispatcher),phi)
            z=self._branch_input(streams,branch,logits)
            alpha=getattr(self,'mhc_alpha_pre_'+branch)
            bias=getattr(self,'mhc_bias_pre_'+branch)
            coeff=torch.sigmoid(alpha*h.matmul_scale*logits[0]+bias.unsqueeze(0))
            save('pre',j,x=streams,y=y.branch_input,z=z,phi=phi[:,:4],w=self.mhc_norm.weight,eps=self.mhc_norm.eps,alpha=alpha,bias=bias,coeff=coeff)
        return y
    layer._branch_logits=pre
    po=m.try_mhc_post_op
    def post(*args):
        y=po(*args)
        j=pick('POST',y is not None)
        if j is not None:
            save('post',j,x=args[0],u=args[1],p=args[2],a=args[3],y=y,z=MHCMix.forward_native(*args))
        return y
    m.try_mhc_post_op=post
    tf=model.forward
    @functools.wraps(tf)
    def trans(*args,**kwargs):
        nonlocal step,active
        step+=1
        counts.clear()
        active=True
        try:return tf(*args,**kwargs)
        finally:
            active=False
            emit(counts=counts)
    model.forward=trans
    cls=mod.Magi2Pipeline
    old=cls.forward
    @functools.wraps(old)
    def forward(*args,**kwargs):
        nonlocal step
        step=0
        emit(begin=True)
        return old(*args,**kwargs)
    cls.forward=forward
    print('ACCURACY_INSTALLED',os.getpid(),flush=True)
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

