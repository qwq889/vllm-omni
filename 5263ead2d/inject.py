from pathlib import Path
root=Path("vllm_omni/diffusion/models/magi2")
p=root/"preview_data_proxy.py"
s=p.read_text()
key="        self._validate_batch(data)"
assert s.count(key)==1
p.write_text(s.replace(key,key+'''
        if torch.distributed.get_rank() == 2:
            import time
            time.sleep(2)
            print("FAILTEST rank=2 raising input packing OOM", flush=True)
            raise torch.OutOfMemoryError("FAILTEST injected input packing OOM")
        print(f"FAILTEST rank={torch.distributed.get_rank()} packing", flush=True)'''))
p=root/"sinkhorn_check.py"
s=p.read_text()
key='            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.group)'
assert s.count(key)==1
p.write_text(s.replace(key,'''            print(f"FAILTEST rank={group.rank} entering Sinkhorn vote", flush=True)
'''+key))
