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
        with open(os.environ["RUN_LOG"]+"/"+open(os.environ["RUN_LOG"]+"/scene").read().strip()+"/rank%d.jsonl"%r,'a') as f: f.write(json.dumps(dict(rank=r,step=step,**v))+'\n')
    def pick(k,success):
        if not active:return None
        j=counts.get(k,0);counts[k]=j+1
        if success:counts[k+'ok']=counts.get(k+'ok',0)+1
        if success and step in [1,10,25,50,75,90,100] and j//2 in [2,20,37]:return j
    def report(k,j,y,z):
        full=tuple(y.shape)
        a=y.detach().cpu().float().numpy()
        b=z.detach().cpu().float().numpy()
        atol,rtol,t=(.01,.016,.005) if y.dtype==torch.bfloat16 else (.0001,.002,.001)
        e=np.abs(a-b);fail=e>atol+rtol*np.abs(b)
        l2=float(np.sqrt(np.sum(e*e,dtype=np.float64)/max(np.sum(b*b,dtype=np.float64),1e-24)))
        ix=np.unravel_index(e.argmax(),e.shape)
        v=dict(op=k,call=j,shape=full,dtype=str(y.dtype),refdtype=str(z.dtype),finite=bool(np.isfinite(a).all() and np.isfinite(b).all()),n=e.size,bad=int(fail.sum()),max=float(e.max()),mae=float(e.mean()),l2=l2,ref=float(b[ix]),val=float(a[ix]),loc=list(map(int,ix)))
        if k.startswith('SK'):
            v.update(row=float(abs(a.sum(-1)-b.sum(-1)).max()),col=float(abs(a.sum(-2)-b.sum(-2)).max()),negative=int((a<0).sum()))
        emit(**v)
    orig=layer._branch_logits
    @functools.wraps(orig)
    def pre(self,streams,branch,dispatcher):
        y=orig(self,streams,branch,dispatcher)
        j=pick('PRE',hasattr(y,'branch_input'))
        if j is not None:
            h=self.mhc_handler
            logits=h.compute_logits(h.flatten(streams),functools.partial(self.mhc_norm,modality_dispatcher=dispatcher),getattr(self,'mhc_phi_fused_'+branch))
            report('PRE_input',j,y.branch_input,self._branch_input(streams,branch,logits))
            def gate(name,x):return getattr(self,'mhc_alpha_'+name+'_'+branch)*h.matmul_scale*x+getattr(self,'mhc_bias_'+name+'_'+branch).unsqueeze(0)
            report('PRE_post',j,y.post_coefficients,2*torch.sigmoid(gate('post',logits[1])))
            report('PRE_res',j,y.gated_residual,gate('res',logits[2].float()))
        return y
    layer._branch_logits=pre
    po=m.try_mhc_post_op
    def post(*args):
        y=po(*args)
        j=pick('POST',y is not None)
        if j is not None:report('POST',j,y,MHCMix.forward_native(*args))
        return y
    m.try_mhc_post_op=post
    sk=m.try_mhc_sinkhorn
    def sink(x,*,iterations,epsilon):
        y=sk(x,iterations=iterations,epsilon=epsilon)
        j=pick('SK',y is not None)
        if j is not None:
            z=sinkhorn_knopp(x,iterations,epsilon)
            zero=sinkhorn_knopp(x,iterations,0.)
            report('SK',j,y,z)
            report('SK_zero_vs_eager',j,zero,z)
            report('SK_op_vs_zero',j,y,zero)
            emit(call=j,epsilon=epsilon,iterations=iterations)
        return y
    m.try_mhc_sinkhorn=sink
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

