"""scripts/model_merging/merge_hf.py: weighted bf16 merge of HF safetensors
exports."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "model_merging" / "merge_hf.py"
spec = importlib.util.spec_from_file_location("merge_hf", SCRIPT)
merge_hf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_hf)


def _export(root, name, seed):
    g = torch.Generator().manual_seed(seed)
    d = root / name
    d.mkdir()
    # two shards, a bf16 matrix spanning more than one chunk, an fp32 vector
    st.save_file(
        {
            "a.weight": torch.randn(7, 5, generator=g).bfloat16(),
            "big.weight": torch.randn(3, 11, generator=g).bfloat16(),
        },
        str(d / "model-00001-of-00002.safetensors"),
    )
    st.save_file(
        {"norm.weight": torch.randn(9, generator=g)}, str(d / "model-00002-of-00002.safetensors")
    )
    (d / "config.json").write_text(json.dumps({"seed": seed}))
    return d


def _rne_bf16(x):
    """Independent reference: x (a python float) rounded to bf16, nearest-even (normal range)."""
    if x == 0:
        return x
    scale = 2.0 ** (math.frexp(x)[1] - 8)  # bf16 keeps 8 significant bits
    return round(x / scale) * scale  # round(): ties to even


def _chunk(xs, weights, dtype=torch.bfloat16):
    raws = [torch.tensor(x, dtype=dtype).view(torch.int16).numpy().tobytes() for x in xs]
    out = merge_hf.merge_chunk(raws, weights, "BF16")
    return torch.frombuffer(bytearray(out), dtype=torch.bfloat16).float().tolist()


def test_ties_go_to_even_and_cancellations_to_zero():
    # 1 and 1+2^-7 are adjacent bf16; their mean 1+2^-8 is an exact tie -> even (1.0);
    # (1+2^-7, 1+2^-6) -> 1+3*2^-8, tie -> even (1+2^-6)
    assert _chunk([[1.0, 1 + 2**-7], [1 + 2**-7, 1 + 2**-6]], [1, 1]) == [1.0, 1 + 2**-6]
    # a + (-a) + 0 == 0 exactly (fp32 per-term scaling left ~1e-11 here)
    a = 0.000560760498046875
    assert _chunk([[a], [-a], [0.0]], [1, 1, 1]) == [0.0]


@pytest.mark.parametrize(
    "spec_,expected",
    [
        ("uniform", [1, 1, 1]),
        ("linear", [1, 2, 3]),
        ("1,0,1", [1, 0, 1]),
    ],
)
def test_parse_weights(spec_, expected):
    assert merge_hf.parse_weights(spec_, 3) == pytest.approx(expected)


def test_parse_weights_rejects_bad():
    with pytest.raises(SystemExit):
        merge_hf.parse_weights("1,2", 3)
    with pytest.raises(SystemExit):
        merge_hf.parse_weights("1,-1,1", 3)


def test_merge_is_correctly_rounded(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_hf, "CHUNK", 8)  # force several chunks per tensor
    names = [_export(tmp_path, f"run_{i}k", seed=i).name for i in range(3)]
    monkeypatch.setattr(
        "sys.argv",
        ["merge_hf.py", "--root", str(tmp_path), "--out", "m", "--weights", "linear", *names],
    )
    merge_hf.main()

    out = tmp_path / "m"
    assert (out / ".convert_done").exists() and not (tmp_path / "m.partial").exists()
    info = json.loads((out / "MERGE_INFO.json").read_text())
    assert info["weights"] == pytest.approx([1 / 6, 2 / 6, 3 / 6])
    assert info["update_scale"] == pytest.approx([5 / 6, 3 / 6])
    assert json.loads((out / "config.json").read_text()) == {"seed": 2}  # last input's files

    ins = [
        {
            **st.load_file(str(tmp_path / n / "model-00001-of-00002.safetensors")),
            **st.load_file(str(tmp_path / n / "model-00002-of-00002.safetensors")),
        }
        for n in names
    ]
    got = {
        **st.load_file(str(out / "model-00001-of-00002.safetensors")),
        **st.load_file(str(out / "model-00002-of-00002.safetensors")),
    }
    for k, v in got.items():
        assert v.dtype == ins[-1][k].dtype
        exact = (sum(w * t[k].double() for t, w in zip(ins, [1, 2, 3])) / 6).flatten().tolist()
        if v.dtype == torch.bfloat16:  # the correctly rounded mean, element for element
            assert v.flatten().float().tolist() == [_rne_bf16(x) for x in exact], k
        else:
            assert torch.equal(v.flatten(), torch.tensor(exact, dtype=torch.float64).float()), k

    # a second run on a finished merge is a no-op
    merge_hf.main()


def test_refuses_foreign_output_and_mismatched_inputs(tmp_path, monkeypatch):
    names = [_export(tmp_path, f"r{i}", seed=i).name for i in range(2)]
    (tmp_path / "taken").mkdir()  # exists without .convert_done: someone else's
    monkeypatch.setattr(
        "sys.argv", ["merge_hf.py", "--root", str(tmp_path), "--out", "taken", *names]
    )
    with pytest.raises(SystemExit):
        merge_hf.main()
    st.save_file(
        {"other.weight": torch.zeros(2).bfloat16()},
        str(tmp_path / names[0] / "model-00001-of-00002.safetensors"),
    )
    monkeypatch.setattr("sys.argv", ["merge_hf.py", "--root", str(tmp_path), "--out", "m", *names])
    with pytest.raises(SystemExit):
        merge_hf.main()
    assert not (tmp_path / "m").exists()


def test_leftover_partial_is_redone(tmp_path, monkeypatch):
    names = [_export(tmp_path, f"r{i}", seed=i).name for i in range(2)]
    (tmp_path / "m.partial").mkdir()
    (tmp_path / "m.partial" / "junk").write_text("x")
    monkeypatch.setattr("sys.argv", ["merge_hf.py", "--root", str(tmp_path), "--out", "m", *names])
    merge_hf.main()
    assert not (tmp_path / "m" / "junk").exists() and (tmp_path / "m" / ".convert_done").exists()


# ---- the oellm_ambitious export's tensor kinds: big bf16 tables, fp32 parameters, integer buffers,
# FP8 expert stacks (E4M3 bytes as U8 + fp32 1 x 128 tile scales)


def _fp8_tiles(w):
    """Reference: oellm_autoexp/hf_export/export_ambitious.py fp8_tiles (scale = amax / 448 per 1 x 128 tile)."""
    xb = w.float().reshape(-1, 128)
    amax = xb.abs().amax(dim=1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    q = (xb / scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.view(w.shape), scale.view(*w.shape[:-1], w.shape[-1] // 128)


def _fp8_dequant(q, s):
    """Reference: modeling_oellm_ambitious _expert (Megatron's dequantize_unpack): bf16(e4m3 * scale)."""
    x = q.view(torch.float8_e4m3fn).float()
    return (x.view(*x.shape[:-1], -1, 128) * s[..., None]).view(x.shape).to(torch.bfloat16)


def _amb_export(root, name, seed, token_map=None):
    g = torch.Generator().manual_seed(seed)
    d = root / name
    d.mkdir()
    q, s = _fp8_tiles((0.02 * torch.randn(3, 4, 256, generator=g)).bfloat16())
    q[0, 0, :128] = 0  # an all-zero tile: scale 1
    s[0, 0, 0] = 1.0
    st.save_file(
        {
            # a bf16 "Engram table" far larger than the (patched) chunk, not a multiple of it
            "model.layers.2.mixer.table": torch.randn(250, 64, generator=g).bfloat16(),
            "model.layers.2.mixer.token_map": token_map
            if token_map is not None
            else torch.arange(97) * 3,
            "model.layers.2.mixer.sign_table": torch.ones(8, 4),
        },
        str(d / "model-00001-of-00002.safetensors"),
    )
    st.save_file(
        {
            "model.layers.0.mhc.phi": torch.randn(33, 7, generator=g)
            * 1e-3,  # fp32, below bf16 precision
            "model.layers.4.mixer.e_score_correction_bias": torch.randn(3, generator=g),
            # the scale tensor first in the file: the pair is merged at whichever half comes first
            "model.layers.4.mixer.down_proj_scale": s.contiguous(),
            "model.layers.4.mixer.down_proj": q.contiguous(),
        },
        str(d / "model-00002-of-00002.safetensors"),
    )
    (d / "config.json").write_text(json.dumps({"seed": seed}))
    (d / ".downstream_ready").write_text("")
    return d


def _load(d):
    return {k: v for f in sorted(d.glob("*.safetensors")) for k, v in st.load_file(str(f)).items()}


def _run(tmp_path, monkeypatch, names, weights="linear", out="m"):
    monkeypatch.setattr(
        "sys.argv",
        ["merge_hf.py", "--root", str(tmp_path), "--out", out, "--weights", weights, *names],
    )
    merge_hf.main()
    return tmp_path / out


def test_big_table_chunked_equals_full_precision_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_hf, "CHUNK", 1000)  # 16,000 elements: 16 chunks
    names = [_amb_export(tmp_path, f"e{i}", seed=i).name for i in range(4)]
    out = _run(tmp_path, monkeypatch, names, "linear")
    ins = [_load(tmp_path / n) for n in names]
    got = _load(out)["model.layers.2.mixer.table"]
    assert got.dtype == torch.bfloat16
    exact = (
        sum(w * t["model.layers.2.mixer.table"].double() for t, w in zip(ins, [1, 2, 3, 4])) / 10
    )
    assert got.flatten().float().tolist() == [_rne_bf16(x) for x in exact.flatten().tolist()]
    # the same bytes as a one-chunk merge
    monkeypatch.setattr(merge_hf, "CHUNK", 1 << 24)
    one = _run(tmp_path, monkeypatch, names, "linear", out="m_onechunk")
    assert torch.equal(
        _load(one)["model.layers.2.mixer.table"].view(torch.int16), got.view(torch.int16)
    )


def test_fp32_tensors_stay_fp32_and_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_hf, "CHUNK", 16)
    names = [_amb_export(tmp_path, f"e{i}", seed=i).name for i in range(4)]
    out = _run(tmp_path, monkeypatch, names, "uniform")
    ins, got = [_load(tmp_path / n) for n in names], _load(out)
    for k in (
        "model.layers.0.mhc.phi",
        "model.layers.4.mixer.e_score_correction_bias",
        "model.layers.2.mixer.sign_table",
    ):
        assert got[k].dtype == torch.float32, k
        exact = (
            sum(t[k].double() for t in ins) / 4
        )  # float64: exact for 4 fp32 terms of one magnitude
        assert torch.equal(got[k], exact.float()), k  # rounded once to fp32
        if k != "model.layers.2.mixer.sign_table":  # the constant +-1 table is exact in bf16 too
            assert not torch.equal(got[k], got[k].bfloat16().float()), (
                k
            )  # not squeezed through bf16
    assert torch.equal(got["model.layers.2.mixer.sign_table"], torch.ones(8, 4))


def test_integer_tensors_copied_and_mismatch_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_hf, "CHUNK", 10)
    names = [_amb_export(tmp_path, f"e{i}", seed=i).name for i in range(3)]
    out = _run(tmp_path, monkeypatch, names, "linear")
    got = _load(out)["model.layers.2.mixer.token_map"]
    assert got.dtype == torch.int64 and torch.equal(got, torch.arange(97) * 3)
    # dot files of an input are not the merge's; the merge writes its own marker
    assert not (out / ".downstream_ready").exists() and (out / ".convert_done").exists()

    bad = torch.arange(97) * 3
    bad[95] += 1  # one element, in the last chunk
    names2 = [
        _amb_export(tmp_path, "f0", seed=0).name,
        _amb_export(tmp_path, "f1", seed=1, token_map=bad).name,
    ]
    with pytest.raises(SystemExit, match="token_map"):
        _run(tmp_path, monkeypatch, names2, "uniform", out="m2")
    assert not (tmp_path / "m2").exists()


def test_fp8_experts_dequantized_merged_requantized(tmp_path, monkeypatch):
    monkeypatch.setattr(
        merge_hf, "CHUNK", 300
    )  # rounded down to whole tiles: 256 elements per chunk
    names = [_amb_export(tmp_path, f"e{i}", seed=i).name for i in range(4)]
    out = _run(tmp_path, monkeypatch, names, "linear")
    ins, got = [_load(tmp_path / n) for n in names], _load(out)
    q, s = got["model.layers.4.mixer.down_proj"], got["model.layers.4.mixer.down_proj_scale"]
    assert (
        q.dtype == torch.uint8
        and s.dtype == torch.float32
        and q.shape == (3, 4, 256)
        and s.shape == (3, 4, 2)
    )
    # reference: the models' weights (bf16(e4m3 * scale)), their exact weighted mean rounded once to bf16,
    # exported by fp8_tiles
    deq = [
        _fp8_dequant(t["model.layers.4.mixer.down_proj"], t["model.layers.4.mixer.down_proj_scale"])
        for t in ins
    ]
    exact = sum(w * x.double() for x, w in zip(deq, [1, 2, 3, 4])) / 10
    merged = torch.tensor([_rne_bf16(x) for x in exact.flatten().tolist()], dtype=torch.float64)
    ref_q, ref_s = _fp8_tiles(merged.view(exact.shape).bfloat16())
    assert torch.equal(s, ref_s) and torch.equal(q, ref_q)
    assert s[0, 0, 0] == 1.0 and not q[0, 0, :128].any()  # the all-zero tile stays zero, scale 1


def test_e4m3_encode_matches_torch_on_all_ties_and_codes():
    np = pytest.importorskip("numpy")
    vals = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    fin = vals[torch.isfinite(vals)]
    mids = (
        fin[:-1].double() + fin[1:].double()
    ) / 2  # exact ties between neighbours (positive part)
    x = torch.cat(
        [
            fin,
            mids.float(),
            torch.empty(20000).uniform_(-448, 448),
            torch.empty(20000).uniform_(-(2**-6), 2**-6),
        ]
    ).clamp(-448, 448)
    x = x[torch.isfinite(x)]
    ours = merge_hf.e4m3_encode(x.numpy().astype(np.float32))
    assert np.array_equal(ours, x.to(torch.float8_e4m3fn).view(torch.uint8).numpy())


def test_identical_inputs_merge_to_the_input(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setattr(merge_hf, "CHUNK", 256)
    a = _amb_export(tmp_path, "a", seed=7)
    shutil.copytree(a, tmp_path / "b")
    shutil.copytree(a, tmp_path / "c")
    out = _run(tmp_path, monkeypatch, ["a", "b", "c"], "linear")
    ref, got = _load(a), _load(out)
    for k, v in ref.items():  # every kind exact, the FP8 tiles too (no re-quantization drift)
        assert got[k].dtype == v.dtype and torch.equal(
            got[k].view(torch.uint8), v.view(torch.uint8)
        ), k
