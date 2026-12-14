"""Measure the production lm-eval path and replay its vLLM requests on one node."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import statistics
import time


def emit(args, rank, **record):
    record.update(arm=args.arm, rank=rank)
    line = json.dumps(record)
    print(line, flush=True)
    with (args.out / f"{args.arm}.rank{rank}.jsonl").open("a") as out:
        out.write(line + "\n")


def score(args, rank):
    import lm_eval
    from oellm.runner.lm_eval_queue import main
    from vllm import LLM, SamplingParams

    evaluate = lm_eval.simple_evaluate
    generate = LLM.generate
    initialize = LLM.__init__

    def initialize_uncached(engine, *pos, **kwargs):
        kwargs["enable_prefix_caching"] = False
        initialize(engine, *pos, **kwargs)

    LLM.__init__ = initialize_uncached

    def measured_evaluate(*eval_args, **eval_kwargs):
        task = eval_kwargs["tasks"][0]
        calls = []

        def capture(engine, prompts, sampling_params=None, *pos, **kwargs):
            started = time.monotonic()
            result = generate(engine, prompts, sampling_params, *pos, **kwargs)
            calls.append((engine, prompts, sampling_params, time.monotonic() - started))
            return result

        LLM.generate = capture
        try:
            evaluate(*eval_args, **eval_kwargs)
            calls.clear()
            started = time.monotonic()
            result = evaluate(*eval_args, **eval_kwargs)
            harness_s = time.monotonic() - started
        finally:
            LLM.generate = generate
        if not calls:
            raise RuntimeError(f"No vLLM generate calls observed for {task}")
        engine = calls[0][0]
        prompts, params = [], []
        for _, batch, sampling, _ in calls:
            prompts.extend(batch)
            params.extend(sampling if isinstance(sampling, (tuple, list)) else [sampling] * len(batch))
        if not all(isinstance(p, dict) and "prompt_token_ids" in p for p in prompts):
            raise RuntimeError(f"Unexpected vLLM prompt representation for {task}")
        input_tokens = sum(len(p["prompt_token_ids"]) for p in prompts)
        emit(args, rank, task=task, phase="lm_eval", seconds=harness_s,
             engine_seconds=sum(call[3] for call in calls), input_tokens=input_tokens,
             requests=len(prompts), calls=len(calls),
             prompt_logprobs=sorted({str(p.prompt_logprobs) for p in params}))
        for label, inputs, sampling in (
            ("direct_prompt_logprobs", prompts, params),
            ("direct_prefill", prompts, SamplingParams(temperature=0, max_tokens=1, detokenize=False)),
        ):
            started = time.monotonic()
            outputs = generate(engine, inputs, sampling, use_tqdm=False)
            elapsed = time.monotonic() - started
            emit(args, rank, task=task, phase=label, seconds=elapsed,
                 input_tokens=input_tokens, requests=len(outputs))
        return result

    lm_eval.simple_evaluate = measured_evaluate
    main(["--model", args.model, "--root", str(args.out / "scoring" / args.arm),
          "--names", "vllm/hellaswag_de/0", "vllm/global_mmlu_full_de/5",
          "--limit", str(args.limit), "--tp", "1", "--dp", "4", "--ep", "1",
          "--gpu-mem", "0.88", "--max-num-seqs", "256", "--request-batch-size", "256",
          "--max-num-batched-tokens", str(args.budget * 4)])


class PromptsReady(Exception):
    pass


def decode_prompts(model):
    """Render the first pass through the staged Evalchemy classes without generation or grading."""
    from eval.chat_benchmarks.GPQADiamond.eval_instruct import GPQADiamondBenchmark
    from eval.chat_benchmarks.LiveCodeBench.eval_instruct import LiveCodeBenchBenchmark

    tokenizer = model.get_tokenizer()

    class TemplateModel:
        model_args = {"model": "ambitious"}
        rank = 0

        def apply_chat_template(self, messages):
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def capture(_model, instances):
        prompts.extend(instance.args[0] for instance in instances)
        raise PromptsReady

    for benchmark in (GPQADiamondBenchmark(), LiveCodeBenchBenchmark()):
        prompts = []
        benchmark.compute = capture
        try:
            benchmark.generate_responses(TemplateModel())
        except PromptsReady:
            pass
        if not prompts:
            raise RuntimeError(f"No prompts from {type(benchmark).__name__}")
        yield type(benchmark).__name__, prompts


def decode(args, rank, barrier):
    from vllm import LLM, SamplingParams

    dp = args.world_size
    started = time.monotonic()
    llm = LLM(model=args.model, trust_remote_code=True, dtype="bfloat16",
              tensor_parallel_size=4 // dp, enable_expert_parallel=True,
              max_model_len=8192, max_num_seqs=64, gpu_memory_utilization=0.8,
              max_num_batched_tokens=args.budget, enable_prefix_caching=False,
              enforce_eager=False, disable_log_stats=False)
    emit(args, rank, phase="startup", seconds=time.monotonic() - started)
    for task, prompts in decode_prompts(llm):
        # Repeat GPQA's prompts if fewer than 256 distinct documents are available.
        batch = [prompts[i % len(prompts)] for i in range(256)]
        mine = batch[rank::dp]
        if barrier:
            barrier.wait(timeout=1800)
        llm.generate(mine[:4], SamplingParams(temperature=0, max_tokens=16, ignore_eos=True), use_tqdm=False)
        if barrier:
            barrier.wait(timeout=1800)
        started = time.monotonic()
        outputs = llm.generate(mine, SamplingParams(temperature=0, max_tokens=256, ignore_eos=True), use_tqdm=False)
        elapsed = time.monotonic() - started
        per_request, ttft = [], []
        for output in outputs:
            metrics = output.metrics
            if metrics and metrics.last_token_ts > metrics.first_token_ts:
                per_request.append((len(output.outputs[0].token_ids) - 1) /
                                   (metrics.last_token_ts - metrics.first_token_ts))
                ttft.append(metrics.first_token_latency)
        emit(args, rank, task=task, phase="decode", seconds=elapsed, requests=len(outputs),
             input_tokens=sum(len(o.prompt_token_ids) for o in outputs),
             output_tokens=sum(len(o.outputs[0].token_ids) for o in outputs),
             timed_requests=len(per_request),
             median_post_first_tok_s=statistics.median(per_request) if per_request else None,
             median_ttft_s=statistics.median(ttft) if ttft else None)
    if barrier:
        barrier.wait(timeout=1800)
    llm.llm_engine.engine_core.shutdown()


def worker(args, rank, engine_port, evaluator_port, barrier):
    if args.world_size > 1:
        os.environ.update(OELLM_DP_RANK=str(rank), VLLM_DP_RANK=str(rank),
                          VLLM_DP_RANK_LOCAL=str(rank), VLLM_DP_SIZE=str(args.world_size),
                          VLLM_DP_MASTER_IP="127.0.0.1", VLLM_DP_MASTER_PORT=str(engine_port))
    if args.mode == "score":
        from datetime import timedelta
        import torch.distributed as dist

        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{evaluator_port}",
                                rank=rank, world_size=4, timeout=timedelta(minutes=30))
        try:
            score(args, rank)
        finally:
            dist.destroy_process_group()
    else:
        decode(args, rank, barrier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["score", "decode"])
    parser.add_argument("arm")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True, help="Per-rank scheduler tokens")
    parser.add_argument("--world-size", type=int, choices=[1, 4], default=4)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.world_size == 1:
        worker(args, 0, None, None, None)
        return
    with socket.socket() as engine, socket.socket() as evaluator:
        engine.bind(("127.0.0.1", 0))
        evaluator.bind(("127.0.0.1", 0))
        ports = engine.getsockname()[1], evaluator.getsockname()[1]
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    children = [ctx.Process(target=worker, args=(args, rank, *ports, barrier)) for rank in range(4)]
    for child in children:
        child.start()
    try:
        while any(child.is_alive() for child in children):
            if any(child.exitcode not in (0, None) for child in children):
                break
            time.sleep(0.5)
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join()
    if any(child.exitcode != 0 for child in children):
        raise SystemExit(f"Benchmark worker exit codes: {[child.exitcode for child in children]}")


if __name__ == "__main__":
    main()
