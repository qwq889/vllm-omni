from pathlib import Path
root=Path('vllm_omni/diffusion/models/magi2')
p=root/'modeling_magi2.py'
s=p.read_text()
key='        return dispatcher.undispatch(output)'
assert s.count(key)==1
p.write_text(s.replace(key,'''        result = dispatcher.undispatch(output)
        if torch.distributed.get_rank() == 2:
            import time
            time.sleep(2)
            print("FAILTEST rank=2 raising output projection OOM", flush=True)
            raise torch.OutOfMemoryError("FAILTEST injected output projection OOM")
        return result'''))
p=root/'sinkhorn_check.py'
s=p.read_text()
key='            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.group)'
assert s.count(key)==1
p.write_text(s.replace(key,'''            print(f"FAILTEST rank={group.rank} entering Sinkhorn vote", flush=True)
'''+key))
