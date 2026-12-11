"""The fake-quant formats of megatron/core/quantization/int4_fake_quant.py against llama.cpp's own
quantizers (ggml_quantize_chunk + to_float of the local llama.cpp build, via ctypes), the Triton Q4_K
kernel against the torch reference, and the Q4_K_M recipe / QAT target selection."""

import ctypes
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "int4_fake_quant", ROOT / "submodules/Megatron-LM/megatron/core/quantization/int4_fake_quant.py"
)
fq = importlib.util.module_from_spec(_spec)
sys.modules["int4_fake_quant"] = fq
_spec.loader.exec_module(fq)

GGML_TYPES = {"q4_0": 2, "q5_0": 6, "q8_0": 8, "q4_k": 12, "q6_k": 14}
_LIB = None


def ggml():
    global _LIB
    if _LIB is None:
        for d in ("build-cpu/bin", "build-cuda/bin"):
            p = ROOT / "submodules/llama.cpp" / d / "libggml-base.so"
            if p.exists():
                lib = ctypes.CDLL(str(p))
                lib.ggml_quantize_chunk.restype = ctypes.c_size_t
                lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                    ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
                lib.ggml_row_size.restype = ctypes.c_size_t
                lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
                lib.ggml_get_type_traits.restype = ctypes.c_void_p
                lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
                _LIB = lib
                break
        else:
            pytest.skip("no local llama.cpp build (scripts/llamacpp/build.sh cpu)")
    return _LIB


class _Traits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float_ref", ctypes.c_void_p)]


def ggml_round_trip(x: np.ndarray, fmt: str) -> np.ndarray:
    lib = ggml()
    t = GGML_TYPES[fmt]
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, k = x.shape
    dst = np.zeros(lib.ggml_row_size(t, k) * nrows, dtype=np.uint8)
    lib.ggml_quantize_chunk(t, x.ctypes.data, dst.ctypes.data, 0, nrows, k, None)
    tr = _Traits.from_address(lib.ggml_get_type_traits(t))
    to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)
    y = np.zeros_like(x)
    to_float(dst.ctypes.data, y.ctypes.data, x.size)
    return y


def weights(rows=64, k=768, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, k, generator=g) * 0.02
    w += (torch.rand(rows, k, generator=g) < 0.002) * torch.randn(rows, k, generator=g) * 0.2  # outliers
    w[3, :256] = 0.0  # an all-zero super-block
    w[5, :32] = 0.013  # a constant sub-block
    w[7] = w[7].abs()  # an all-positive row (min > 0 -> 0)
    return w.to(torch.bfloat16).float()


@pytest.mark.parametrize("fmt", ["q4_0", "q5_0", "q8_0", "q4_k", "q6_k"])
def test_formats_match_ggml(fmt):
    w = weights()
    ref = torch.from_numpy(ggml_round_trip(w.numpy(), fmt))
    ours = fq.fake_quant(w, fmt)
    diff = (ours - ref).abs()
    step = (w.reshape(-1, 32).amax(-1) - w.reshape(-1, 32).amin(-1)).max() / 15
    # identical except where C's sequential fp32 sums / FMA contractions (build flags) break near-ties differently
    assert (diff > 1e-7).float().mean() < 2e-2, (fmt, (diff > 1e-7).float().mean())
    assert diff.max() <= step * 1.01
    # and the quantization error itself is the same to < 0.5 %
    e_ours, e_ref = (ours - w).pow(2).mean(), (ref - w).pow(2).mean()
    assert abs(e_ours / e_ref - 1) < 5e-3


def test_error_ordering():
    w = weights(rows=256, k=1024, seed=1)
    err = {f: ((fq.fake_quant(w, f) - w).pow(2).mean() / w.pow(2).mean()).item()
           for f in ("q8_0", "q6_k", "q5_0", "q4_k", "q4_0", "sym32", "asym32", "sym128")}
    assert err["q8_0"] < err["q6_k"] < err["q5_0"] < err["q4_k"] < err["q4_0"]
    assert err["q4_k"] < err["asym32"] < err["sym128"]


def test_idempotent_rtn():
    w = weights()
    for f in ("sym128", "sym32", "q8_0"):
        once = fq.fake_quant(w, f)
        assert torch.equal(fq.fake_quant(once, f), once)


@pytest.mark.skipif(not (torch.cuda.is_available() and fq.HAVE_TRITON), reason="needs CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_q4_k_matches_torch(dtype):
    w = weights(rows=96, k=2048, seed=2).to(dtype).cuda()
    ref = fq.fake_quant(w, "q4_k")
    got = w.clone()
    fq.fake_quant_(got, "q4_k")
    diff = (got.float() - ref.float()).abs()
    # Triton contracts to FMA and reduces in another order: near-ties of the grid search flip as between
    # ggml builds (-O3 -march=native vs -O0 differ in 72 % of the sub-block scales' low bits)
    assert (diff > 0).float().mean() < 3e-2, (diff > 0).float().mean()
    wf = w.float()
    e_got, e_ref = (got.float() - wf).pow(2).mean(), (ref.float() - wf).pow(2).mean()
    assert abs(e_got / e_ref - 1) < 5e-3
    # offsets: two weights of a flat buffer at unaligned offsets, the gap untouched
    buf = torch.randn(7 + w.numel() + 13 + 256 * 3, device="cuda").to(dtype)
    orig = buf.clone()
    buf[7 : 7 + w.numel()] = w.view(-1)
    offs = torch.cat([fq.super_block_offsets(7, w.numel(), "cuda"),
                      fq.super_block_offsets(7 + w.numel() + 13, 256 * 3, "cuda")])
    fq.q4_k_inplace_offsets(buf, offs)
    assert torch.equal(buf[7 : 7 + w.numel()], got.view(-1))
    assert torch.equal(buf[:7], orig[:7]) and torch.equal(buf[7 + w.numel() : 7 + w.numel() + 13],
                                                          orig[7 + w.numel() : 7 + w.numel() + 13])


def test_q4_k_m_recipe_and_targets():
    # 84B: 104 blocks, 48 MoE layers with a shared expert -> n_ffn_down 96
    assert fq.llama_q4_k_m_type("down", 0, 96) == "q6_k"
    assert fq.llama_q4_k_m_type("up", 0, 96) == "q4_k"
    assert fq.llama_q4_k_m_type("down", 13, 96) == "q4_k"
    assert fq.llama_q4_k_m_type("down", 14, 96) == "q6_k"  # (14 - 12) % 3 == 2
    assert fq.llama_q4_k_m_type("down", 90, 96) == "q6_k"
    assert fq.count_ffn_down("*ENLELVE*ELNELVE", 16, 8, True) == 12  # 6 MoE layers x (routed + shared)
    st = fq.QATState(fmt="q4_k_m", targets=["experts", "shared_experts"], n_ffn_down=96)
    assert st.format_of("module.decoder.layers.1.mlp.experts.linear_fc1.weight3") == "q4_k"
    assert st.format_of("module.decoder.layers.1.mlp.experts.linear_fc2.weight3") is None  # Q6_K: skipped
    assert st.format_of("module.decoder.layers.13.mlp.experts.linear_fc2.weight0") == "q4_k"
    assert st.format_of("module.decoder.layers.13.mlp.shared_experts.linear_fc2.weight") == "q4_k"
    assert st.format_of("module.decoder.layers.13.mlp.router.weight") is None
    assert st.format_of("module.decoder.layers.0.self_attention.linear_qkv.weight") is None
    st2 = fq.QATState(fmt="sym128", targets=["experts"], start_iter=10)
    assert st2.format_of("decoder.layers.13.mlp.experts.linear_fc2.weight0") == "sym128"
    st2.iteration = 9
    assert not st2.active() and st2.active(lookahead=1)
