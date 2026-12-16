"""Anneal source collectors (scripts/posttrain/anneal/collect): adapters, RC rendering + unanswerable rate, shard
writing + sidecars, decon, synthetic span-QA assembly, P0.5 set building. CPU only; the tokenizer tests need the
local tokenizer-256k-agent copy."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

COLLECT = Path(__file__).resolve().parents[2] / "scripts/posttrain/anneal/collect"
sys.path.insert(0, str(COLLECT))

import adapters  # noqa: E402
import build_p05_valid  # noqa: E402
import collect_lib as cl  # noqa: E402
import rc_render  # noqa: E402
import span_qa_synth  # noqa: E402

HAVE_TOK = os.path.isdir(cl.DEFAULT_TOKENIZER)


def _parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


def _src(**kw):
    return cl.SourceSpec(name="t", registry="t", adapter="x", **kw)


# ------------------------------------------------------------------------------------------------ adapters

def test_gsm8k_strips_calculator_and_sets_answer(tmp_path):
    f = _parquet(tmp_path / "g.parquet", [{"question": "Tom has 3 apples and buys 4. How many?",
                                           "answer": "He has 3+4=<<3+4=7>>7 apples.\n#### 7"}])
    (d,) = list(adapters.gsm8k(_src(), [f]))
    assert "<<" not in d.text and d.text.endswith("The answer is 7.")
    s, e = d.spans[0]
    assert d.text[s:e].startswith("He has 3+4=7 apples.")
    assert d.decon_text.startswith("Tom has")


def test_omr_keeps_post_think_solution_once_per_problem(tmp_path):
    row = {"problem": "Find x.", "generated_solution": "<think>long</think>\nx = 2, so \\boxed{2}.",
           "generation_model": "DeepSeek-R1", "problem_type": "has_answer_extracted", "expected_answer": "2",
           "problem_source": "aops"}
    bad = {**row, "generation_model": "gpt-4o"}
    f = _parquet(tmp_path / "o.parquet", [row, dict(row), bad])
    docs = list(adapters.omr_cot(_src(), [f]))
    assert len(docs) == 1 and "long" not in docs[0].text and "\\boxed{2}" in docs[0].text


def test_cuad_windows_answerable_inside_and_true_negatives(tmp_path):
    ctx = "\n".join(f"Clause {i}: text of clause number {i}." for i in range(400))
    target = "Clause 5: text of clause number 5."
    rows = [{"id": "a", "title": "K", "context": ctx, "question": 'Highlight ... "Law". Details: Which law?',
             "answers": {"text": [target], "answer_start": [ctx.index(target)]}},
            {"id": "b", "title": "K", "context": ctx, "question": "Details: Is there a cap?",
             "answers": {"text": [], "answer_start": []}}]
    f = _parquet(tmp_path / "c.parquet", rows)
    items = list(adapters.cuad(_src(options={"window_chars": 3000, "windows": 2}), [f]))
    assert items
    for it in items:
        qs = {q.question: q.answer for q in it.qas}
        assert qs["Is there a cap?"] is None                      # absent from the whole contract
        if "Which law?" in qs:
            assert qs["Which law?"] == target and target in it.context


def test_tydiqa_bytes_and_null_passages(tmp_path):
    doc = "Ünïcode intro paragraph that is long enough. " * 6 + "\n" + "Paris is the capital of France. " * 8
    b = doc.encode()
    p2 = b.index(b"Paris")
    cands = {"plaintext_start_byte": [0, p2], "plaintext_end_byte": [p2 - 1, len(b)]}
    pos = {"passage_answer_candidates": cands, "question_text": "What is the capital?", "document_title": "F",
           "language": "english", "document_plaintext": doc, "document_url": "u1",
           "annotations": {"passage_answer_candidate_index": [1], "minimal_answers_start_byte": [p2],
                           "minimal_answers_end_byte": [p2 + 5], "yes_no_answer": ["NONE"]}}
    neg = {**pos, "document_url": "u2", "question_text": "Who?",
           "annotations": {"passage_answer_candidate_index": [-1], "minimal_answers_start_byte": [-1],
                           "minimal_answers_end_byte": [-1], "yes_no_answer": ["NONE"]}}
    f = _parquet(tmp_path / "t.parquet", [pos, neg])
    a, n = list(adapters.tydiqa_primary(_src(), [f]))
    assert a.qas[0].answer == "Paris" and "Paris" in a.context
    assert n.qas[0].answer is None and len(n.context) >= 200


def test_chat_messages_parses_python_repr(tmp_path):
    p = tmp_path / "c.jsonl"
    m = [{"role": "system", "content": ""}, {"role": "user", "content": "Write 'hi' twice."},
         {"role": "assistant", "content": "hi hi", "reasoning_content": "easy"}]
    p.write_text(json.dumps({"uuid": "u", "messages": repr(m), "capability_target": "instruction_following"}) + "\n"
                 + json.dumps({"uuid": "v", "messages": m, "capability_target": "chat"}) + "\n")
    docs = list(adapters.chat_messages(_src(options={"where": {"capability_target": ["instruction_following"]}}),
                                       [str(p)]))
    assert [d.id for d in docs] == ["u"]
    assert docs[0].conv[0]["role"] == "user" and docs[0].conv[1]["reasoning_content"] == "easy"


# ------------------------------------------------------------------------------------------------ RC rendering

def _items(n_pos, n_neg):
    its = [adapters.RCItem(f"p{i}", f"ctx {i} the answer{i} here", [adapters.QA(f"q{i}?", f"answer{i}")])
           for i in range(n_pos)]
    its += [adapters.RCItem(f"n{i}", f"ctx neg {i}", [adapters.QA(f"nq{i}?", None, "none")]) for i in range(n_neg)]
    return its


def test_rate_filter_hits_target_and_keeps_answerable():
    out, st = rc_render.rate_filter(_items(780, 3000), 0.22)
    assert st["answerable"] == 780
    assert abs(st["unanswerable_rate"] - 0.22) < 0.03
    out2, st2 = rc_render.rate_filter(_items(100, 5), 0.22)
    assert st2["unanswerable"] == 5                        # below the target: all kept
    _, st3 = rc_render.rate_filter(_items(10, 10), 0.22, langs=["finnish"])
    assert st3["unanswerable"] == 0


def test_render_spans_are_the_answers():
    it = adapters.RCItem("x", "Berlin is the capital of Germany.",
                         [adapters.QA("Capital of Germany?", "Berlin"), adapters.QA("Population?", None, "none")])
    docs = list(rc_render.render([it], {"chatml_fraction": 0.0, "qas_per_doc": 4}))
    (d,) = docs
    got = [d.text[s:e] for s, e in d.spans]
    assert got[0] == "Berlin" and got[1] in rc_render.UNANSWERABLE
    (c,) = list(rc_render.render([it], {"chatml_fraction": 1.0}))
    assert c.conv[0]["role"] == "user" and "Berlin is the capital" in c.conv[0]["content"]
    assert [m["content"] for m in c.conv if m["role"] == "assistant"][0] == "Berlin"


# ------------------------------------------------------------------------------------------------ writer / decon

def test_shard_writer_roundtrip_with_sidecar(tmp_path):
    w = cl.ShardWriter(str(tmp_path / "s_text_document"), mask=True)
    w.add(np.array([5, 6, 2], np.int32), np.array([0, 1, 1], np.uint8))
    w.add(np.array([7, 2], np.int32), np.array([1, 1], np.uint8))
    st = w.finalize(source="t")
    assert st == {"docs": 2, "tokens": 5, "loss_tokens": 4}
    lengths, pointers = cl.read_index(str(tmp_path / "s_text_document.idx"))
    assert lengths.tolist() == [3, 2] and pointers.tolist() == [0, 12]
    assert (tmp_path / "s_text_document.lossmask").read_bytes() == bytes([0, 1, 1, 1, 1])
    meta = json.loads((tmp_path / "s_text_document.lossmask.json").read_text())
    assert meta["num_tokens"] == 5 and meta["bos_stored"] is False


def test_decon_ngram_and_short_items():
    d = cl.Decon(13)
    d.add_text("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.")
    d.add_text("What is 2+2?")
    assert d.hit("natalia SOLD clips to 48 of her friends in April, and then she sold half as many in June")
    assert d.hit("what is 2 + 2")
    assert not d.hit("Natalia sold clips to her friends.")


@pytest.mark.skipif(not HAVE_TOK, reason="tokenizer-256k-agent not available locally")
def test_tok_text_spans_and_chat():
    tok = cl.Tok()
    text = "Question: capital?\nAnswer: Paris is big"
    s = text.index("Paris")
    ids, lv = tok.text(text, [(s, len(text))])
    assert ids[-1] == tok.eos and lv[-1] == 1
    assert tok.hf.decode(ids[lv.astype(bool)][:-1].tolist()).strip() == "Paris is big"
    ids2, lv2 = tok.chat([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert ids2[0] != tok.bos and ids2[-1] == tok.eos and 0 < lv2.sum() < len(lv2)


# ------------------------------------------------------------------------------------------------ synthetic span QA

def test_span_qa_checks_and_assemble(tmp_path):
    assert span_qa_synth.check_qa("Ada Lovelace wrote notes in 1843.", "When did Ada Lovelace write notes?",
                                  "1843") is None
    assert span_qa_synth.check_qa("Ada wrote in 1843.", "When?", "1844") == "not_verbatim"
    assert span_qa_synth.check_qa("Ada wrote in 1843.", "Did Ada write in 1843 or later?", "1843") == \
        "answer_in_question"
    ps = [{"id": f"d{i}/p0", "doc": f"d{i}", "lang": "en",
           "text": f"The violin maker Antonio worked in Cremona in {1700 + i}. Violins from Cremona are famous "
                   f"for their varnish and sound, and workshop number {i} sold instruments to many courts."}
          for i in range(6)]
    pf, qf, of = tmp_path / "p.jsonl", tmp_path / "q.jsonl", tmp_path / "i.jsonl"
    pf.write_text("".join(json.dumps(p) + "\n" for p in ps))
    span_qa_synth.main(["generate", "--passages", str(pf), "--out", str(qf), "--teacher", "rule", "--k", "2"])
    span_qa_synth.main(["assemble", "--passages", str(pf), "--qa", str(qf), "--out", str(of), "--sim-lo", "0.0",
                        "--sim-hi", "1.01"])
    items = [json.loads(ln) for ln in of.read_text().splitlines()]
    assert items
    for it in items:
        for q in it["qas"]:
            if q["answer"] is not None:
                assert q["answer"] in it["context"]
            else:
                assert q["from"] != it["id"]
    assert any(q["answer"] is None for it in items for q in it["qas"])
    rc = list(adapters.rc_items(_src(), [str(of)]))
    assert len(rc) == len(items)


def test_split_passages_bounds():
    text = "\n\n".join(("Sentence number %d is here. " % i) * 8 for i in range(20))
    ps = span_qa_synth.split_passages(text, 300, 900)
    assert ps and all(300 <= len(p) <= 900 for p in ps)


# ------------------------------------------------------------------------------------------------ P0.5 sets

def _shard(prefix, docs, mask):
    w = cl.ShardWriter(prefix, mask=mask)
    for d in docs:
        w.add(np.asarray(d, np.int32), np.ones(len(d), np.uint8))
    w.finalize()


def test_p05_merge_and_language(tmp_path):
    _shard(str(tmp_path / "a/valid/x_text_document"), [[1] * 10, [2] * 5000, [3] * 7], True)
    _shard(str(tmp_path / "b/valid/y_text_document"), [[4] * 6, [5] * 8], True)
    sets = tmp_path / "sets.yaml"
    sets.write_text(
        "sets:\n"
        "  - {name: m, kind: merge, seq_length: 4096, target_tokens: 100, inputs: [{glob: '{r}/*/valid/*_text_document'}]}\n"
        "  - {name: de, kind: language, lang: deu_Latn, source: '{r}/ml_text_document', target_tokens: 100}\n")
    _shard(str(tmp_path / "ml_text_document"), [[7] * 4, [8] * 3, [9] * 5], False)
    np.savez(tmp_path / "ml.selection.npz", shard=np.array([0, 1, 0]), doc=np.array([0, 0, 1]),
             tokens=np.array([4, 3, 5]),
             prefixes=np.array(["/x/s3/hplt/megatron-lm/deu_Latn/shard_0000_text_document",
                                "/x/s3/hplt/megatron-lm/fra_Latn/shard_0000_text_document"]))
    out = tmp_path / "out"
    infos = build_p05_valid.main(["--spec", str(sets), "--root", f"r={tmp_path}", "--out", str(out)])
    assert infos["m"]["docs"] == 4 and infos["m"]["tokens"] == 31 and infos["m"]["masked"]   # 5000-token doc skipped
    assert infos["de"]["docs"] == 2 and infos["de"]["tokens"] == 9 and not infos["de"]["masked"]
    assert (out / "m_text_document.lossmask.json").exists() and not (out / "de_text_document.lossmask").exists()
    lines = (out / "p05_sets.txt").read_text().split("\n")
    assert lines[0].startswith("de 4096 ") and lines[1].startswith("m 4096 ")


def test_specs_load():
    root = Path(__file__).resolve().parents[2] / "config/posttrain/anneal_collect"
    for f in ("g2e.yaml", "g4_if.yaml", "g5_public.yaml", "g5_synthetic.yaml"):
        spec = cl.load_spec(str(root / f))
        assert all(s.adapter in adapters.ADAPTERS for s in spec.sources)
        assert all(s.revision or not s.repo for s in spec.sources)      # every HF source pinned
    assert build_p05_valid.load_sets(str(root / "p05_valid.yaml"))


def test_render_abstention_in_item_language():
    it = adapters.RCItem("f", "Helsinki on Suomen pääkaupunki.", [adapters.QA("Kuka?", None, "none")], lang="finnish")
    (d,) = list(rc_render.render([it], {"chatml_fraction": 0.0,
                                        "unanswerable_answers_by_lang": {"finnish": ["Teksti ei kerro sitä."]}}))
    s, e = d.spans[0]
    assert d.text[s:e] == "Teksti ei kerro sitä."
