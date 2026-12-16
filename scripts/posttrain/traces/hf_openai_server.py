#!/usr/bin/env python3
"""Minimal OpenAI-compatible server on top of HF transformers, for pipeline smoke tests on one
small GPU (the workstation GPU, a login-node GPU) where vLLM is not installed. NOT for
production generation (no paged attention, no continuous batching).

    python scripts/posttrain/traces/hf_openai_server.py --model Qwen/Qwen3-1.7B --port 8100 [--name teacher]

Endpoints (the subset the trace pipeline uses, vLLM-compatible fields):
* GET  /v1/models
* POST /v1/chat/completions  {messages, n, temperature, top_p, max_tokens, seed, tools,
       chat_template_kwargs}: rendered with the model's chat template (tools through the
       template), ``n`` samples batched; Qwen-style ``<think>`` output is split into
       ``reasoning_content`` (like vLLM's qwen3 reasoning parser) and Hermes ``<tool_call>``
       JSON into ``tool_calls`` (like vLLM's hermes tool parser).
* POST /v1/completions {prompt: str | token ids, max_tokens, prompt_logprobs}: with
       ``prompt_logprobs`` returns vLLM's format (None, then {token_id: {logprob}} per token).
Chat requests are micro-batched across HTTP threads (``--max-batch`` prompts per ``generate``).
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def split_reasoning(text: str) -> tuple[str | None, str]:
    if "</think>" in text:
        head, _, tail = text.partition("</think>")
        return head.replace("<think>", "").strip(), tail.strip()
    if text.lstrip().startswith("<think>"):
        return text.lstrip()[7:].strip(), ""
    return None, text.strip()


def parse_calls(text: str):
    calls = []
    for i, m in enumerate(_CALL.finditer(text)):
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            continue
        args = obj.get("arguments", {})
        calls.append({"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                      "function": {"name": obj.get("name"),
                                   "arguments": args if isinstance(args, str) else json.dumps(args)}})
    return calls, _CALL.sub("", text).strip()


class Engine:
    def __init__(self, path: str, device: str, dtype: str):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype)).to(device).eval()
        self.device = device
        self.lock = threading.Lock()

    def _render(self, messages, tools, kwargs):
        msgs = []
        for m in messages:
            m = dict(m)
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:  # HF templates want dict arguments
                    fn = tc.get("function", {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except ValueError:
                            pass
            if m.get("role") == "assistant" and m.get("reasoning_content"):
                m["reasoning_content"] = m["reasoning_content"]
            if m.get("role") == "root":
                m["role"] = "system"
            msgs.append(m)
        return self.tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, tokenize=False,
                                            **(kwargs or {}))

    def start_batcher(self, max_batch: int = 64, wait_s: float = 0.05):
        """Chat requests from all HTTP threads are expanded into n prompts and generated together
        (one ``generate`` per batch: same temperature / top_p / max_tokens as the first request)."""
        import queue

        self.q: "queue.Queue" = queue.Queue()

        def loop():
            while True:
                first = self.q.get()
                batch = [first]
                t_end = time.time() + wait_s
                while sum(len(b["prompts"]) for b in batch) < max_batch:
                    try:
                        batch.append(self.q.get(timeout=max(0.0, t_end - time.time())))
                    except queue.Empty:
                        break
                try:
                    self._generate_batch(batch)
                except Exception as e:  # deliver the error to every waiter
                    for b in batch:
                        b["error"] = e
                        b["done"].set()
        threading.Thread(target=loop, daemon=True).start()

    def _generate_batch(self, batch):
        prompts = [p for b in batch for p in b["prompts"]]
        b0 = batch[0]["body"]
        enc = self.tok(prompts, return_tensors="pt", add_special_tokens=False, padding=True).to(self.device)
        temp = float(b0.get("temperature", 1.0))
        gen_kw = dict(max_new_tokens=max(int(b["body"].get("max_tokens") or 512) for b in batch),
                      do_sample=temp > 0, pad_token_id=self.tok.pad_token_id)
        if temp > 0:
            gen_kw.update(temperature=temp, top_p=float(b0.get("top_p", 1.0)))
        if b0.get("seed") is not None:
            torch.manual_seed(int(b0["seed"]))
        with self.lock, torch.no_grad():
            out = self.model.generate(**enc, **gen_kw).cpu()
            torch.cuda.empty_cache()  # two servers share one small GPU: give cached blocks back
        L = enc["input_ids"].shape[1]
        k = 0
        for b in batch:
            b["out"] = []
            cap = int(b["body"].get("max_tokens") or 512)
            for _ in b["prompts"]:
                b["out"].append(out[k, L:L + cap].tolist())
                k += 1
            b["prompt_tokens"] = int(enc["attention_mask"][k - 1].sum())
            b["done"].set()

    def chat(self, body):
        prompt = self._render(body["messages"], body.get("tools"), body.get("chat_template_kwargs"))
        n = int(body.get("n", 1))
        req = {"body": body, "prompts": [prompt] * n, "done": threading.Event()}
        self.q.put(req)
        req["done"].wait()
        if "error" in req:
            raise req["error"]
        choices = []
        completion_tokens = 0
        eos = {self.tok.eos_token_id, self.tok.pad_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        for i, ids in enumerate(req["out"]):
            finish = "length"
            for j, t in enumerate(ids):
                if t in eos:
                    ids, finish = ids[:j], "stop"
                    break
            completion_tokens += len(ids)
            text = self.tok.decode(ids, skip_special_tokens=False)
            text = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", text)
            reasoning, content = split_reasoning(text)
            calls, content = parse_calls(content) if body.get("tools") else ([], content)
            msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
            if calls:
                msg["tool_calls"] = calls
                finish = "tool_calls" if finish == "stop" else finish
            choices.append({"index": i, "message": msg, "finish_reason": finish})
        return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                "choices": choices, "usage": {"prompt_tokens": req["prompt_tokens"],
                                              "completion_tokens": completion_tokens}}

    def completions(self, body):
        prompt = body["prompt"]
        if body.get("prompt_logprobs") is None and int(body.get("max_tokens") or 16) > 1:
            return self._complete_generate(body)
        ids = prompt if isinstance(prompt, list) else self.tok(prompt, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device=self.device)
        with self.lock, torch.no_grad():
            logits = self.model(x).logits[0].float()
            torch.cuda.empty_cache()
        out = {"choices": [{"index": 0, "text": "", "finish_reason": "length"}],
               "usage": {"prompt_tokens": len(ids), "completion_tokens": 0}}
        if body.get("prompt_logprobs") is not None:
            lp = torch.log_softmax(logits[:-1], -1).gather(1, x[0, 1:, None])[:, 0].tolist()
            out["choices"][0]["prompt_logprobs"] = [None] + [{str(t): {"logprob": v, "rank": None}}
                                                             for t, v in zip(ids[1:], lp)]
        return out


def _complete_generate(self, body):  # noqa: E302 (bound to Engine below)
    """Plain-text generation for /v1/completions (token-id or text prompt; capeval / chatevals smoke tests):
    the ids are decoded and re-encoded by the batcher; text keeps special tokens (skip_special_tokens=false),
    stops at EOS / <|im_end|> / the request's stop strings."""
    prompt = body["prompt"]
    text_prompt = self.tok.decode(prompt, skip_special_tokens=False) if isinstance(prompt, list) else prompt
    n = int(body.get("n", 1))
    req = {"body": body, "prompts": [text_prompt] * n, "done": threading.Event()}
    self.q.put(req)
    req["done"].wait()
    if "error" in req:
        raise req["error"]
    eos = {self.tok.eos_token_id, self.tok.pad_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
    eos |= set(body.get("stop_token_ids") or [])
    choices, ctoks = [], 0
    for i, ids in enumerate(req["out"]):
        finish = "length"
        for j, t in enumerate(ids):
            if t in eos:
                ids, finish = ids[:j], "stop"
                break
        text = self.tok.decode(ids, skip_special_tokens=False)
        for st in body.get("stop") or []:
            k = text.find(st)
            if k >= 0:
                text, finish = text[:k], "stop"
        ctoks += len(ids)
        choices.append({"index": i, "text": text, "finish_reason": finish})
    return {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion", "created": int(time.time()),
            "choices": choices, "usage": {"prompt_tokens": req.get("prompt_tokens", 0), "completion_tokens": ctoks}}


Engine._complete_generate = _complete_generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-batch", type=int, default=64)
    a = ap.parse_args()
    eng = Engine(a.model, a.device, a.dtype)
    eng.start_batcher(a.max_batch)
    name = a.name or a.model

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"object": "list", "data": [{"id": name, "object": "model"}]})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/chat/completions"):
                    self._send(200, eng.chat(body))
                elif self.path.endswith("/completions"):
                    self._send(200, eng.completions(body))
                else:
                    self._send(404, {"error": self.path})
            except Exception as e:  # report, keep serving
                self._send(500, {"error": repr(e)[:1000]})

    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"serving {a.model} as {name} on {a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
