"""Passage corpus for document-grounded spec prompts (scripts/posttrain/traces/passage_corpus.py;
semantic_breadth.md §5): passage cutting and filters, and the select stage (decon, dedup, source quotas, the domain
cap, the FinePDFs-Edu cap, attribution fields). No network: the fetch / classify outputs are written by hand."""

import gzip
import json
import random

import numpy as np
import passage_corpus as pc  # scripts/posttrain/traces (on sys.path via synthgen_helpers)

PROSE = ("The river delta formed over thousands of years as sediment settled where the current slowed, and farmers "
         "later drained the marshes to grow rice and vegetables along the new channels. ")


def test_cut_passages_and_filters():
    text = "\n\n".join([PROSE * 3, "| a | b |\n| 1 | 2 |\n| 3 | 4 |\n| 5 | 6 |", PROSE * 4, PROSE * 3])
    out = pc.cut_passages("d1", text, words=60, min_words=40, per_doc=2, seed=1)
    assert 1 <= len(out) <= 2 and all(len(t.split()) == 60 for t in out) and all("|" not in t for t in out)
    assert out == pc.cut_passages("d1", text, words=60, min_words=40, per_doc=2, seed=1)       # deterministic
    assert pc.passage_ok(PROSE * 2)
    assert not pc.passage_ok("Home\nAbout us\nLog in\nCart\nContact\nPrivacy policy and cookie settings")
    assert not pc.passage_ok("1234 5678 9012 " * 20)
    assert not pc.passage_ok(PROSE + " Accept all cookies. Read our privacy policy. Subscribe now!")
    assert pc.cut_passages("d2", "too short", 60, 40, 1, 1) == []


def _cfg(tmp_path):
    srcs = [{"name": "web_en", "lang": "en", "licence": "ODC-By", "share": 0.5, "dataset": "x/web"},
            {"name": "wiki_en", "lang": "en", "licence": "CC BY-SA", "share": 0.3, "dataset": "x/wiki"},
            {"name": "edu_en", "lang": "en", "licence": "ODC-By", "share": 0.2, "edu": True, "dataset": "x/edu"},
            {"name": "web_de", "lang": "de", "licence": "ODC-By", "share": 1.0, "dataset": "x/web2"}]
    return pc.PassageCorpusConfig(work=str(tmp_path), targets={"en": 40, "de": 10}, max_domain_share=0.25,
                                  max_edu_share=0.1, min_domain_sim=0.1, dedup_threshold=0.95,
                                  sources=[pc.SourceConfig(**s) for s in srcs])


def _write(tmp_path, cfg):
    rng = np.random.default_rng(0)
    names = np.array([f"dom{i}" for i in range(8)])
    for s in cfg.sources:
        n = 60
        rows = [{"id": f"{s.name}:{k}#0", "text": f"{s.name} passage number {k} " + " ".join(
                    random.Random(k * 7 + len(s.name)).choice(["alpha", "beta", "gamma", "delta"]) for _ in range(30)),
                 "lang": s.lang, "source": s.name, "dataset": s.dataset, "revision": "r1", "licence": s.licence,
                 "url": f"https://example.org/{s.name}/{k}", "title": None, "edu": s.edu} for k in range(n)]
        rows.append(dict(rows[0], id=f"{s.name}:dup#0"))                            # exact duplicate text
        (tmp_path / "cand").mkdir(exist_ok=True)
        (tmp_path / "cand" / f"{s.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (tmp_path / "decon").mkdir(exist_ok=True)
        (tmp_path / "decon" / f"{s.name}.tsv").write_text(f"{s.name}:1#0\tevalX\n")
        e = rng.normal(size=(len(rows), 16)).astype(np.float16)
        dom = np.array([0 if k % 2 == 0 else k % 8 for k in range(len(rows))], np.int16)   # dom0 over-represented
        sim = np.full(len(rows), 0.5, np.float32)
        sim[2] = 0.01                                                                      # off-domain
        (tmp_path / "class").mkdir(exist_ok=True)
        np.savez(tmp_path / "class" / f"{s.name}.npz", n=len(rows), emb=e, domain=dom, sim=sim, names=names)


def test_select_rules(tmp_path):
    cfg = _cfg(tmp_path)
    _write(tmp_path, cfg)
    man = pc.stage_select(cfg)
    rows = [json.loads(x) for x in gzip.open(tmp_path / "corpus.jsonl.gz", "rt")]
    ids = {r["id"] for r in rows}
    assert man["passages"] == len(rows) == 50
    assert not any(i.endswith(":1#0") or i.endswith(":2#0") for i in ids)              # decon / off-domain out
    assert man["drops"]["decon"] == 4 and man["drops"]["off_domain"] == 4 and man["drops"]["dup_exact"] == 4
    en = [r for r in rows if r["lang"] == "en"]
    assert len(en) == 40 and sum(r["lang"] == "de" for r in rows) == 10
    dom = {}
    for r in en:
        dom[r["domain"]] = dom.get(r["domain"], 0) + 1
    assert max(dom.values()) <= 10                                                     # 25 % domain cap
    assert sum(r["source"] == "edu_en" for r in rows) <= 5                             # edu <= 10 % of 50
    assert all(r["licence"] and r["url"] and r["dataset"] and r["revision"] for r in rows)
    assert "edu" not in rows[0] and man["groups"]["en"]["selected"] == 40
    assert man["licences"]["CC BY-SA"] == sum(r["source"] == "wiki_en" for r in rows)
