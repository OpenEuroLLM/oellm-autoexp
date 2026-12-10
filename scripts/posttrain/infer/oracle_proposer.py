"""Test proposer for vLLM speculative decoding (``{"method": "custom_class", "model":
"oracle_proposer.OracleProposer"}``): drafts the next k tokens of a reference greedy run (spec_decode_check.py
output, $ORACLE_REF) whenever the request's tokens so far equal a reference prefix. With probability
$ORACLE_CORRUPT (default 0.5) one draft position is replaced by a wrong token, so the verify step accepts every
length 1..k+1 and the CKDA / Engram state rollback is exercised for each. No drafts once a request leaves the
reference (numerical divergence)."""

import json
import os
import random


class OracleProposer:
    def __init__(self, vllm_config):
        self.k = vllm_config.speculative_config.num_speculative_tokens
        ref = json.load(open(os.environ["ORACLE_REF"]))
        self.seqs = [list(p) + list(g) for p, g in zip(ref["prompts"], ref["runs"]["0.0"]["gen"])]
        self.corrupt = float(os.environ.get("ORACLE_CORRUPT", "0.5"))
        self.rng = random.Random(0)

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        out = []
        for i, sampled in enumerate(sampled_token_ids):
            n = int(num_tokens_no_spec[i])
            if not sampled or n <= 0:
                out.append([])
                continue
            ctx = token_ids_cpu[i, :n].tolist()
            seq = next((s for s in self.seqs if len(s) > n and s[:n] == ctx), None)
            if seq is None:
                out.append([])
                continue
            d = list(seq[n : n + self.k])
            if d and self.rng.random() < self.corrupt:
                j = self.rng.randrange(len(d))
                d[j] = 100 + (d[j] + 7) % 800
            out.append(d)
        return out


class RepeatProposer:
    """Benchmark proposer: always drafts k tokens (the last token repeated), so every decode step verifies
    1 + k tokens per request -- measures the verify-step cost at a given batch (acceptance is incidental)."""

    def __init__(self, vllm_config):
        self.k = vllm_config.speculative_config.num_speculative_tokens

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        out = []
        for i, sampled in enumerate(sampled_token_ids):
            n = int(num_tokens_no_spec[i])
            out.append([int(token_ids_cpu[i, n - 1])] * self.k if sampled and n > 0 else [])
        return out
