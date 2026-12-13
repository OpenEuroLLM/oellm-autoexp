"""CUDA driver-API IPC for the login-node probe: an owner process (no torch) allocates one buffer per GPU and
sleeps; workers map it into torch tensors (zero copy)."""
import ctypes
import signal
import sys

_cuda = None


def lib():
    global _cuda
    if _cuda is None:
        _cuda = ctypes.CDLL("libcuda.so.1")
        _check(_cuda.cuInit(0), "cuInit")
    return _cuda


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed: CUresult {rc}")


class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


def owner(gpu: int, nbytes: int, path: str):
    cu = lib()
    dev, ctx, ptr, h = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64(), _Handle()
    _check(cu.cuDeviceGet(ctypes.byref(dev), gpu), "cuDeviceGet")
    _check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    _check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    _check(cu.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), f"cuMemAlloc({nbytes})")
    _check(cu.cuMemsetD8_v2(ptr, 0, ctypes.c_size_t(nbytes)), "cuMemsetD8")
    _check(cu.cuIpcGetMemHandle(ctypes.byref(h), ptr), "cuIpcGetMemHandle")
    with open(path + ".tmp", "wb") as f:
        f.write(bytes(bytearray(h.reserved)))
    import os
    os.replace(path + ".tmp", path)
    print(f"[owner] gpu {gpu}: {nbytes / 2**30:.2f} GiB at {ptr.value:#x}", flush=True)
    while True:
        signal.pause()


class _CAI:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3,
                                         "strides": None}


_open = {}


def attach(gpu: int, nbytes: int, path: str):
    """The owner's buffer on ``gpu`` as a torch uint8 tensor (this process's primary context)."""
    import torch

    if gpu in _open:
        return _open[gpu]
    torch.cuda.set_device(gpu)
    torch.empty(1, device=f"cuda:{gpu}")  # the primary context exists and is current
    cu = lib()
    h = _Handle()
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) != 64:
        raise RuntimeError(f"{path}: {len(raw)} bytes, not a CUipcMemHandle")
    ctypes.memmove(ctypes.byref(h), raw, 64)
    ptr = ctypes.c_uint64()
    cu.cuIpcOpenMemHandle_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), _Handle, ctypes.c_uint]
    _check(cu.cuIpcOpenMemHandle_v2(ctypes.byref(ptr), h, 1), "cuIpcOpenMemHandle")
    t = torch.as_tensor(_CAI(ptr.value, nbytes), device=f"cuda:{gpu}")
    _open[gpu] = t
    return t


def blocking_sync(gpus):
    """Primary contexts that sleep instead of spinning while waiting for the GPU (CPU time is the login node's
    limit). Before torch creates the contexts."""
    cu = lib()
    for g in gpus:
        dev = ctypes.c_int()
        _check(cu.cuDeviceGet(ctypes.byref(dev), g), "cuDeviceGet")
        cu.cuDevicePrimaryCtxSetFlags_v2(dev, ctypes.c_uint(0x4))


if __name__ == "__main__":
    owner(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
