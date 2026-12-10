#!/usr/bin/env python3
"""HBM and host-link bandwidth of one GPU (the inputs of rollout_capacity.py): device copy (read + write),
a streaming read (sum), pinned host -> device and device -> host copies, 1 GiB each, best of 5.

    CUDA_VISIBLE_DEVICES=0 python bw_probe.py
"""

import torch


def best(fn, n=5):
    torch.cuda.synchronize()
    out = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) / 1e3)
    return min(out)


def main():
    nbytes = 1 << 30
    x = torch.empty(nbytes // 2, dtype=torch.bfloat16, device="cuda").normal_()
    y = torch.empty_like(x)
    h = torch.empty(nbytes // 2, dtype=torch.bfloat16, pin_memory=True)
    t = best(lambda: y.copy_(x))
    print(f"{torch.cuda.get_device_name()}: device copy {2 * nbytes / t / 1e12:.2f} TB/s (read + write)")
    t = best(lambda: x.sum(dtype=torch.float32))
    print(f"  streaming read (sum) {nbytes / t / 1e12:.2f} TB/s")
    t = best(lambda: x.copy_(h, non_blocking=True))
    print(f"  pinned host -> device {nbytes / t / 1e9:.1f} GB/s")
    t = best(lambda: h.copy_(x, non_blocking=True))
    print(f"  device -> pinned host {nbytes / t / 1e9:.1f} GB/s")


if __name__ == "__main__":
    main()
