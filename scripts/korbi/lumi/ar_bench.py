"""All-reduce latency on one LUMI-G node: RCCL vs vLLM CustomAllreduce (torchrun --nproc-per-node 8)."""
import os, time

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
cpu_group = dist.new_group(backend="gloo")
sizes = [8 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024]  # bytes


def bench(fn, x, iters=200, graph=False):
    for _ in range(10):
        fn(x)
    torch.cuda.synchronize(); dist.barrier()
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(20):
                fn(x)
        torch.cuda.synchronize(); dist.barrier()
        t = time.perf_counter()
        for _ in range(iters // 20):
            g.replay()
        torch.cuda.synchronize()
    else:
        t = time.perf_counter()
        for _ in range(iters):
            fn(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e6


res = {}
for s in sizes:
    x = torch.randn(s // 2, device="cuda", dtype=torch.bfloat16)
    res[("rccl", s)] = bench(lambda t: dist.all_reduce(t), x)
    res[("rccl_graph", s)] = bench(lambda t: dist.all_reduce(t), x, graph=True)

try:
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    ca = CustomAllreduce(group=cpu_group, device=torch.device(f"cuda:{rank}"), max_size=8 * 1024 * 1024)
    if ca.disabled:
        raise RuntimeError("CustomAllreduce disabled")
    for s in sizes:
        x = torch.randn(s // 2, device="cuda", dtype=torch.bfloat16)
        ref = x.clone(); dist.all_reduce(ref)
        out = ca.custom_all_reduce(x)
        ok = out is not None and torch.allclose(out.float(), ref.float(), atol=1e-1, rtol=2e-2)
        res[("custom_ok", s)] = float(ok)
        with ca.capture():
            res[("custom_graph", s)] = bench(lambda t: ca.custom_all_reduce(t), x, graph=True)
except Exception as e:  # noqa: BLE001
    if rank == 0:
        print("custom allreduce failed:", repr(e)[:400])

if rank == 0:
    for (k, s), v in sorted(res.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"{k:13s} {s//1024:6d} KiB  {v:9.1f} us" if not k.endswith("ok") else f"{k:13s} {s//1024:6d} KiB  ok={bool(v)}")
dist.destroy_process_group()
