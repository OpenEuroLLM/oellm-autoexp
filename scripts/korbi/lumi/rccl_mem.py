"""VRAM cost of RCCL communicators on one LUMI-G node (torchrun --nproc-per-node 8)."""
import os
import torch, torch.distributed as dist
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
def used():
    f, t = torch.cuda.mem_get_info(); return (t - f) / 2**30
b0 = used()
dist.init_process_group("nccl"); x = torch.ones(1024, device="cuda")
dist.all_reduce(x); torch.cuda.synchronize(); b1 = used()
g2 = dist.new_group(list(range(8))); dist.all_reduce(x, group=g2); torch.cuda.synchronize(); b2 = used()
y = torch.empty(8 * 1024, device="cuda"); dist.all_gather_into_tensor(y, x, group=g2); torch.cuda.synchronize(); b3 = used()
if rank == 0:
    print(f"base {b0:.2f} GiB  +world comm {b1-b0:.2f}  +2nd comm {b2-b1:.2f}  +allgather {b3-b2:.2f}  env BUFFSIZE={os.environ.get('NCCL_BUFFSIZE')}", flush=True)
dist.destroy_process_group()
