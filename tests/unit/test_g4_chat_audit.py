"""scripts/posttrain/anneal/g4_chat_audit.py: ChatML share, masked loss fraction, hygiene and usable tokens on a tiny
synthetic G4 source (token ids of tokenizer-256k-agent's control tokens; no tokenizer needed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("g4_chat_audit", ROOT / "scripts/posttrain/anneal/g4_chat_audit.py")
ga = importlib.util.module_from_spec(_s)
sys.modules["g4_chat_audit"] = ga
_s.loader.exec_module(ga)

S, E, ASST, USER, NL, EOS, THINK, ETHINK = 19, 20, 300, 301, 123, 2, 18, 17


def _write(prefix: Path, docs: list[list[int]]) -> None:
    sys.path.insert(0, str(ROOT / "scripts" / "flag_decontam"))
    from common import write_index  # noqa: E402

    lengths = np.array([len(d) for d in docs], np.int32)
    pointers = np.concatenate([[0], np.cumsum(lengths[:-1]) * 4]).astype(np.int64)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_index(str(prefix) + ".idx", 4, lengths, pointers, np.arange(len(docs) + 1, dtype=np.int64))
    np.concatenate([np.array(d, np.int32) for d in docs]).tofile(str(prefix) + ".bin")


def _conv(answer: list[int], think: list[int] | None = None, close_think: bool = True) -> list[int]:
    t = [S, USER, NL, 500, 501, 502, 503, E, NL, S, ASST, NL]
    if think is not None:
        t += [THINK] + think + ([ETHINK] if close_think else [])
    return t + answer + [E, EOS]


def test_audit_counts(tmp_path):
    good = _conv([600, 601, 602, 603], think=[700, 701])          # 20 tokens, 9 loss tokens
    bad = _conv([600, 601], think=[700, 701, 702], close_think=False)
    empty = _conv([])                                             # assistant turn without an answer
    text = [800] * 20 + [EOS]                                     # plain text: not chat
    docs = [good] * 6 + [bad] * 2 + [empty] + [text]
    prefix = tmp_path / "data/G4src/shard_0000_text_document"
    _write(prefix, docs)
    inv = {"base": [[1.0, str(prefix), "G4src", "G4"], [1.0, "/x/other", "G1src", "G1"]],
           "shards": {str(prefix): [sum(map(len, docs)), sum(map(len, docs)), len(docs)]}}
    (tmp_path / "inv.json").write_text(json.dumps(inv))
    cfg_d = {"inventory": str(tmp_path / "inv.json"), "state": str(tmp_path / "state.json"), "docs_per_source": 100,
             "tokenizer": str(tmp_path / "no_tokenizer"),
             "chatml_ids": {"im_start": S, "im_end": E, "assistant": ASST, "nl": NL},
             "registry": {"G4src": {"kind": "chat", "generator": "Qwen3-32B", "decision": "ok_attribution"}}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg_d))
    cfg = ga.AuditConfig.load(str(tmp_path / "cfg.yaml"))
    assert ga.scan(cfg) == 0
    r = json.loads((tmp_path / "state.json").read_text())["sources"]["G4src"]
    assert r["docs"] == 10 and abs(r["chat_docs"] - 0.9) < 1e-9
    n_chat = 6 * len(good) + 2 * len(bad) + len(empty)
    assert abs(r["chat_tok"] - n_chat / (n_chat + len(text))) < 1e-9
    assert abs(r["bad_docs"] - 2 / 9) < 1e-9 and abs(r["unclosed_docs"] - 2 / 9) < 1e-9
    assert abs(r["empty_docs"] - 1 / 7) < 1e-9
    assert abs(r["think_docs"] - 8 / 9) < 1e-9
    assert r["trivial_prompt_docs"] == 0.0                         # 4 prompt tokens each
    # masked loss of the kept chat docs: good = think block + answer + <|im_end|>, empty = <|im_end|> only;
    # the final <eos> outside a turn keeps weight 1
    loss_good = (1 + 2 + 1 + 4 + 1) + 1
    assert abs(r["loss_frac_kept"] - (6 * loss_good + 2) / (6 * len(good) + len(empty))) < 1e-9
    out = tmp_path / "rep.json"
    assert ga.report(cfg, out_json=str(out)) == 0
    rep = json.loads(out.read_text())
    s = rep["sources"]["G4src"]
    assert s["clean"] and abs(s["masked_tokens"] - r["view_tokens"] * r["chat_tok"] * (1 - r["bad_tok"])) < 1e-6
    assert rep["totals"]["clean"][0] == rep["totals"]["all"][0] > 0


def test_trivial_prompt(tmp_path):
    noq = [S, USER, NL, 45, E, NL, S, ASST, NL, 600, 601, E, EOS]   # "user\n-": no question
    prefix = tmp_path / "d/shard_0000_text_document"
    _write(prefix, [noq] * 3 + [_conv([600])])
    n = 3 * len(noq) + len(_conv([600]))
    (tmp_path / "inv.json").write_text(json.dumps({"base": [[1.0, str(prefix), "s", "G4"]],
                                                    "shards": {str(prefix): [n, n, 4]}}))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump({
        "inventory": str(tmp_path / "inv.json"), "state": str(tmp_path / "st.json"), "tokenizer": "/nonexistent",
        "chatml_ids": {"im_start": S, "im_end": E, "assistant": ASST, "nl": NL}}))
    cfg = ga.AuditConfig.load(str(tmp_path / "cfg.yaml"))
    assert ga.scan(cfg) == 0
    r = json.loads((tmp_path / "st.json").read_text())["sources"]["s"]
    assert abs(r["trivial_prompt_docs"] - 0.75) < 1e-9


def test_drift_flags():
    assert ga.drift_flags("The answer is 42 " * 5 + "因为这个答案是", "")["answer_leak"] == 1
    assert ga.drift_flags("The answer is 42", "Let me think 所以我们需要计算")["reason_leak"] == 1
    assert ga.drift_flags("Ответ: сорок два, потому что так", "")["answer_nonlatin"] == 1
    assert ga.drift_flags("Die Antwort ist zweiundvierzig, weil", "Ich überlege")["answer_leak"] == 0
