#!/usr/bin/env python3
"""Smoke test of the teacher vLLM env (setup_vllm_teacher.sh, upstream vLLM 0.35.0) on one GPU: a teacher's real
config + tokenizer with DUMMY weights and the decoder cut to --layers layers (and the experts kept as configured),
so the architecture, its quantization kernels and the tokenizer / chat template load and generate without the
checkpoint (the full models need 2-8 nodes; see teacher_traces.md).

    $TEACHER_PY teacher_smoke.py --model <config dir> --layers 2 [--tp 1] [--extra '{"moe_backend": "marlin"}']
"""
import argparse
import json
import time



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--extra", default="{}", help="more LLM(...) kwargs as json")
    a = p.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    cfg = json.load(open(f"{a.model}/config.json"))
    def cut(c):
        """num_hidden_layers -> a.layers, and every per-layer list (layer types, indexer types, ...) cut with it."""
        n = c.get("num_hidden_layers")
        o = {"num_hidden_layers": a.layers}
        for k, v in c.items():
            if isinstance(v, list) and n and len(v) == n:
                o[k] = v[: a.layers]
        return o

    over = {}
    if "text_config" in cfg:  # multimodal wrappers (MiniMax-M3 VL, Kimi-K3.1)
        over["text_config"] = cut(cfg["text_config"])
        if "vision_config" in cfg:
            over["vision_config"] = {"num_hidden_layers": 1}
    else:
        over.update(cut(cfg))
    for k in ("num_nextn_predict_layers", "mtp_num_hidden_layers"):
        if k in cfg:
            over[k] = 0
    t0 = time.time()
    llm = LLM(model=a.model, trust_remote_code=True, load_format="dummy", hf_overrides=over, tensor_parallel_size=a.tp,
              max_model_len=a.max_model_len, gpu_memory_utilization=0.6, enforce_eager=True, max_num_seqs=4,
              **json.loads(a.extra))
    up = time.time() - t0
    msgs = [{"role": "user", "content": "Say hello in three languages."}]
    out = llm.chat(msgs, SamplingParams(max_tokens=16, temperature=0.0))
    print(f"TEACHER_SMOKE PASS vllm {vllm.__version__} {cfg['architectures']} layers={a.layers}: engine up {up:.0f} s, "
          f"{len(out[0].outputs[0].token_ids)} tokens generated (dummy weights): {out[0].outputs[0].text[:60]!r}")


if __name__ == "__main__":
    main()
