"""FP4 (NVFP4 / MXFP4) expert quantization: Megatron's QAT fake quantization (int4_fake_quant.py) against the
serving quantizer + W4A16 MoE kernel of the vLLM fork (quantization/utils/oellm_fp4.py), bit for bit.

docs/nucleus_hybrid_posttraining/fp4_serving.md. CPU tests run anywhere; the kernel tests need a GPU + Triton.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
FORMATS = ("nvfp4", "nvfp4m", "mxfp4", "mxfp4u", "mxfp4m")
CUDA = torch.cuda.is_available()


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fq():
    return _load("int4_fake_quant_fp4test", ROOT / "submodules/Megatron-LM/megatron/core/quantization/int4_fake_quant.py")


@pytest.fixture(scope="module")
def vq():
    """oellm_fp4.py without importing vllm (only vllm.triton_utils is used)."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    stub = types.ModuleType("vllm.triton_utils")
    stub.tl, stub.triton = tl, triton
    saved = {k: sys.modules.get(k) for k in ("vllm", "vllm.triton_utils")}
    if "vllm" not in sys.modules:
        sys.modules["vllm"] = types.ModuleType("vllm")
    sys.modules["vllm.triton_utils"] = stub
    try:
        return _load("oellm_fp4_test", ROOT / "submodules/vllm/vllm/model_executor/layers/quantization/utils/oellm_fp4.py")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _weights(device="cpu", e=3, n=96, k=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(e, n, k, generator=g) * 0.02
    w[0, 3, :16] = 0.0  # an all-zero block
    w[0, 4, 16:32] = 0.01  # a constant block
    if e > 2:
        w[1, 5, 7] = 0.5  # an outlier (global scale, saturation)
        w[2] = torch.distributions.Laplace(0.0, 0.02).sample((n, k))
    return w.to(torch.bfloat16).to(device)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_megatron_equals_vllm_quantizer(fq, vq, fmt, device):
    """QAT's fake-quantized weights == the weights the vLLM kernel up-casts (packed round trip), bit for bit."""
    w = _weights(device)
    fake = fq.fake_quant(w, fmt)
    q, s, g = vq.quantize_experts(w, fmt)
    served = vq.dequantize_experts(q, s, g, fmt)
    assert torch.equal(fake, served)
    # and the codes / scale bytes themselves
    gl = fq.nvfp4_global_scale(w).reshape(-1) if fmt.startswith("nvfp4") else None
    for i in range(w.shape[0]):
        code, sb, _ = fq.fp4_rows(w[i].float(), fmt, None if gl is None else gl[i])
        assert torch.equal(sb, s[i])
        assert torch.equal(code[:, 0::2] | (code[:, 1::2] << 4), q[i])


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
@pytest.mark.parametrize("fmt", FORMATS)
def test_cpu_equals_gpu(fq, fmt):
    w = _weights()
    assert torch.equal(fq.fake_quant(w, fmt), fq.fake_quant(w.cuda(), fmt).cpu())


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_fake_quant_bit_exact(fq, fmt, dtype):
    """The QAT Triton kernel (fake_quant_ on CUDA) == the torch reference, bit for bit."""
    w = _weights("cuda", e=4, n=64, k=256).to(dtype)
    w[3] *= 1e-3  # another global scale
    ref = fq.fake_quant(w, fmt)
    out = fq.fake_quant_(w.clone(), fmt)
    assert torch.equal(out, ref), float((out != ref).float().mean())


@pytest.mark.parametrize("fmt", FORMATS)
def test_dequantized_values_are_bf16_exact(vq, fmt):
    """e2m1 x scale (x power-of-two global) has <= 6 significant bits: the up-cast is exact in bf16."""
    w = _weights()
    q, s, g = vq.quantize_experts(w, fmt)
    v32 = vq.dequantize_experts(q, s, g, fmt, dtype=torch.float32)
    assert torch.equal(v32.to(torch.bfloat16).float(), v32)
    if fmt.startswith("nvfp4"):
        m, _ = torch.frexp(g)
        assert torch.all(m == 0.5), "global scale must be a power of two"
        assert float((s.view(torch.float8_e4m3fn).float()).max()) <= 448.0


def test_error_ordering(fq):
    """Least-squares search beats amax scales; NVFP4 (16-blocks, E4M3 scales) beats MXFP4 (32, E8M0)."""
    w = _weights(e=4, n=256, k=512, seed=3)

    def rel(fmt):
        y = fq.fake_quant(w, fmt).float()
        return float((y - w.float()).norm() / w.float().norm())

    e = {f: rel(f) for f in FORMATS + ("q4_k", "sym128")}
    assert e["nvfp4m"] < e["nvfp4"] < e["mxfp4"]
    assert e["mxfp4m"] <= e["mxfp4"] and e["mxfp4m"] <= e["mxfp4u"]
    assert e["nvfp4"] < e["sym128"]
    assert fq.block_size("nvfp4") == 16 and fq.block_size("mxfp4m") == 32
    assert fq.bits_per_weight("nvfp4") == 4.5 and fq.bits_per_weight("mxfp4") == 4.25


def test_rne_ties(fq):
    """E2M1 rounding: nearest, ties to even, saturating at 6."""
    a = torch.tensor([0.25, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.01, 7.9, 100.0])
    vals = torch.tensor(fq.E2M1_VALUES)[fq._e2m1_code(a).long()]
    assert vals.tolist() == [0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 6.0]


def test_qat_state_accepts_fp4(fq):
    args = types.SimpleNamespace(qat_format="nvfp4", qat_targets=["experts"], qat_start_iter=0,
                                 qat_q6k_tensors="skip", hybrid_layer_pattern="*E", num_layers=2,
                                 num_experts=4, moe_shared_expert_intermediate_size=None)
    st = fq.configure(args)
    assert st.format_of("decoder.layers.1.mlp.experts.linear_fc1.weight3") == "nvfp4"
    assert st.format_of("decoder.layers.0.self_attention.linear_qkv.weight") is None
    w = _weights(e=1)[0].clone()
    n = fq.apply_to_params([("decoder.layers.1.mlp.experts.linear_fc2.weight0", w)])
    assert n == 1 and torch.equal(w, fq.fake_quant(_weights(e=1)[0], "nvfp4"))
    fq.configure(types.SimpleNamespace(qat_format="none", num_layers=2))


# ------------------------------------------------------------------------------------------- the MoE kernel


def _align(topk_ids, n_exp, bm):
    """moe_align_block_size in torch: token-slot ids grouped by expert, padded to bm with the sentinel."""
    flat = topk_ids.flatten()
    nvalid = flat.numel()
    ids, eids = [], []
    for e in range(n_exp):
        idx = (flat == e).nonzero().flatten().tolist()
        if not idx:
            continue
        idx += [nvalid] * ((-len(idx)) % bm)
        ids += idx
        eids += [e] * (len(idx) // bm)
    dev = topk_ids.device
    return (torch.tensor(ids, dtype=torch.int32, device=dev), torch.tensor(eids, dtype=torch.int32, device=dev),
            torch.tensor([len(ids)], dtype=torch.int32, device=dev))


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("bm,bk", [(16, 128), (64, 64), (16, 32)])
def test_fp4_moe_kernel(vq, fmt, bm, bk):
    """fp4_moe_kernel == a bf16 GEMM over the reference up-cast weights (both GEMMs of the MoE shape)."""
    import triton.language as tl

    torch.manual_seed(0)
    E, M, top = 8, 37, 2
    for n, k in ((192, 256), (256, 96 if fmt == "nvfp4" else 128)):
        w = (torch.randn(E, n, k, device="cuda") * 0.02).to(torch.bfloat16)
        q, s, g = vq.quantize_experts(w, fmt)
        wd = vq.dequantize_experts(q, s, g, fmt)
        a = torch.randn(M, k, device="cuda", dtype=torch.bfloat16)
        topk = torch.stack([torch.randperm(E, device="cuda")[:top] for _ in range(M)])
        tw = torch.rand(M, top, device="cuda")
        sid, eid, npad = _align(topk, E, bm)
        eid[eid == 5] = -1  # an expert of another EP rank: zeros
        out = torch.full((M, top, n), 7.0, device="cuda", dtype=torch.bfloat16)
        cfg = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": 1, "num_warps": 4,
               "num_stages": 2}
        vq.invoke_fp4_moe(a, vq.Fp4Weights(q, s, g, fmt), out, tw, sid, eid, npad, True, top, cfg, tl.bfloat16)
        ref = torch.einsum("mk,mtnk->mtn", a.float(), wd[topk].float()) * tw[..., None]
        ref[topk == 5] = 0.0
        err = float((out.float() - ref).abs().max() / ref.abs().max())
        assert err < 1e-2, (n, k, err)
