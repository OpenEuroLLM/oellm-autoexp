#!/usr/bin/env python3
"""Held-out eval splits of our tool environments (capeval, todo.md §1.3), disjoint from the RL train / val tasks
and from the data-generation items.

    # 1. signatures of the training-side sources (stdlib only; run where the big files are, e.g. the MN5 login):
    ssh marenostrum_new python3 - sigs /gpfs/.../rl_tasks/tool_envs/*.jsonl /gpfs/.../synth/_items/*.jsonl \\
        < scripts/posttrain/evals/build_heldout_envs.py > corpus_sigs.json
    # 2. generate + filter (workstation; the web / browser families need a local copy of the web store):
    python scripts/posttrain/evals/build_heldout_envs.py build --out <capeval data dir> --sigs corpus_sigs.json \\
        [--src <dir with more training-side jsonl>] [--web-store web.sqlite] [--eval-web-store <path on MN5>]

Writes ``tool_heldout_<family>.jsonl`` (web, data, repo, fs, browser, mcp) and ``tool_heldout_split.json`` (seeds,
generator source hashes, per-family held-out ids + content hashes, how many candidates each disjointness rule
removed). A candidate is dropped when
  * (web / browser) its normalized question occurs in a training-side prompt (substring: session items prefix
    follow-ups), or (fs / mcp, template prompts) its prompt AND all its files occur, or
  * one of its distinguishing files (data files, the mutated module of a repo task) has the same content as a file
    of a training-side item, or
  * (web / browser) its evidence chain equals a training-side chain.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SEED = 20261216  # held-out seed (RL tasks: build_tool_envs.sh SEED=0; sessions: their own seeds)
SIZES = {"web": 50, "data": 50, "repo": 40, "fs": 50, "browser": 30, "mcp": 40}
EVAL_WEB_STORE = "/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/simplewiki_v1/web.sqlite"
MCP_FAMILIES = ("count_lines", "move_file", "edit_config", "csv_total", "sort_unique", "json_update",
                "concat_parts", "find_definition")
README_NAMES = ("README.md", "README.txt")


def norm(s: str) -> str:
    return " ".join(str(s).split()).casefold()


def h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", "replace")).hexdigest()[:20]


def _walk(obj, sig: dict) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("prompt", "question", "content", "request") and isinstance(v, str) and len(v) >= 20:
                sig["prompts"].add(norm(v))
            elif k == "files" and isinstance(v, dict):
                for name, body in v.items():
                    if isinstance(body, str) and name.rsplit("/", 1)[-1] not in README_NAMES:
                        sig["files"].add(h(body))
            elif k == "evidence" and isinstance(v, list):
                sig["chains"].add(h(json.dumps([e.get("title") for e in v if isinstance(e, dict)])))
            if isinstance(v, (dict, list)):
                _walk(v, sig)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, sig)


def signatures(paths: list[str]) -> dict:
    import gzip

    sig = {"prompts": set(), "files": set(), "chains": set()}
    counts = {}
    for p in paths:
        n = 0
        opener = gzip.open if p.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    _walk(json.loads(line), sig)
                    n += 1
                except json.JSONDecodeError:
                    continue
        counts[p] = n
    return {"sources": counts, **{k: sorted(v) for k, v in sig.items()}}


# ------------------------------------------------------------------------------------------------ build

def _key_files(fam: str, t: dict) -> list[str]:
    files = (t.get("workspace") or {}).get("files") or {}
    if fam == "repo":
        return [files[p["file"]] for p in t.get("reference_patch", []) if p["file"] in files]
    if fam == "data":
        return [b for n, b in files.items() if n.rsplit("/", 1)[-1] not in README_NAMES]
    return []


def _collides(fam: str, t: dict, corpus: dict, blob: str) -> str | None:
    q = norm(t.get("question") or t.get("prompt") or "")
    first = q.split(".")[0] if fam in ("web", "browser") else q  # the question without the tool instructions
    if fam not in ("data", "repo") and (q in corpus["prompts"] or (len(first) >= 20 and first in blob)):
        # data / repo prompts are templates (the same question / bug report recurs over different datasets /
        # mutants): their identity is the files, checked below
        if fam in ("fs", "mcp"):  # template prompts repeat across seeds: also need the same files
            files = (t.get("workspace") or {}).get("files") or {}
            if all(h(b) in corpus["files"] for b in files.values()):
                return "prompt+files"
        else:
            return "prompt"
    if any(h(b) in corpus["files"] for b in _key_files(fam, t)):
        return "files"
    if t.get("evidence") and h(json.dumps([e.get("title") for e in t["evidence"]])) in corpus["chains"]:
        return "chain"
    return None


def _src_hash(mod) -> str:
    return hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()[:16]


def build(out: Path, src: Path | None = None, web_store: str | None = None, sigs: Path | None = None,
          eval_web_store: str = EVAL_WEB_STORE) -> dict:
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    from oellm_autoexp.rl import synth_fs
    from oellm_autoexp.rl.envs import data_analysis, repo_bugfix, web_multihop

    corpus = {"prompts": set(), "files": set(), "chains": set()}
    sources = {}
    if sigs:
        s = json.loads(Path(sigs).read_text())
        for k in corpus:
            corpus[k] |= set(s[k])
        sources.update(s.get("sources", {}))
    if src:
        s = signatures([str(p) for p in sorted(Path(src).glob("*.jsonl*"))])
        for k in corpus:
            corpus[k] |= set(s[k])
        sources.update(s["sources"])
    blob = "\x00".join(sorted(corpus["prompts"]))
    cands: dict[str, list[dict]] = {}
    over = 3  # generate extra candidates, keep the first SIZES[f] that survive
    cands["data"] = data_analysis.generate(SIZES["data"] * over, seed=SEED)
    # the mutant space of the 8 library repos is small and the RL split used most of it (954 validated single
    # mutants, 235 unused on 2026-12-16): enumerate all singles, keep unused ones (round-robin over repos)
    cands["repo"] = repo_bugfix.generate(1000, seed=SEED, two_bug_frac=0.0)
    cands["fs"] = synth_fs.generate(SIZES["fs"] * over, seed=SEED)
    cands["mcp"] = synth_fs.generate(SIZES["mcp"] * over, seed=SEED + 1, families=list(MCP_FAMILIES))
    gens = {"data": _src_hash(data_analysis), "repo": _src_hash(repo_bugfix), "fs": _src_hash(synth_fs),
            "mcp": _src_hash(synth_fs), "web": _src_hash(web_multihop), "browser": _src_hash(web_multihop)}
    if web_store:
        from oellm_autoexp.rl.web.store import PageStore

        graph = web_multihop.build_graph(web_multihop.iter_store(web_store))
        web = web_multihop.generate(graph, (SIZES["web"] + SIZES["browser"]) * over, seed=SEED)
        st = PageStore(web_store, readonly=True)
        web = [t for t in web if web_multihop.verify_against_store(t, st)["ok"]]
        cands["web"], cands["browser"] = web[0::2], web[1::2]
    split = {"seed": SEED, "generators": gens, "corpus_sources": sources,
             "corpus_sizes": {k: len(v) for k, v in corpus.items()}, "families": {}}
    out.mkdir(parents=True, exist_ok=True)
    for fam, tasks in cands.items():
        kept, dropped = [], {}
        seen = set()
        for t in tasks:
            why = _collides(fam, t, corpus, blob)
            ident = h(norm(t.get("prompt", "")) + "|" + "|".join(sorted(h(b) for b in
                      ((t.get("workspace") or {}).get("files") or {}).values())))
            if why is None and ident in seen:
                why = "duplicate"
            if why:
                dropped[why] = dropped.get(why, 0) + 1
                continue
            seen.add(ident)
            t = dict(t)
            t["source_id"] = t.get("id")
            t["id"] = f"heldout/{fam}/{len(kept)}"
            t["subfamily"] = t.get("family") or t.get("template") or fam
            t["content_hash"] = ident
            if fam == "browser":
                t["tools"] = ["browser"]
                t["prompt"] = t["prompt"].replace("Use web_search and web_fetch", "Use the browser tools")
                t["requires"] = {"web_store": eval_web_store, "chrome": True}
            elif fam == "web":
                t["requires"] = {"web_store": eval_web_store}
            elif fam == "mcp":
                t["tools"] = ["mcp"]
                t["mcp"] = [{"name": "fs", "command": ["python3", "-m", "oellm_autoexp.rl.mcp_servers.fs_server",
                                                       "--root", "."], "env": {}}]
                t["prompt"] += " Use the fs MCP tools for all file access."
            kept.append(t)
            if len(kept) >= SIZES[fam]:
                break
        with (out / f"tool_heldout_{fam}.jsonl").open("w", encoding="utf-8") as fh:
            for t in kept:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        split["families"][fam] = {"kept": len(kept), "candidates_seen": len(kept) + sum(dropped.values()),
                                  "dropped": dropped, "ids": [t["id"] for t in kept],
                                  "source_ids": [t["source_id"] for t in kept],
                                  "content_hashes": [t["content_hash"] for t in kept]}
        print(f"[heldout] {fam}: kept {len(kept)}, dropped {dropped}", flush=True)
    if not web_store:
        split["families"]["web"] = split["families"]["browser"] = {"kept": 0, "note": "no --web-store given"}
    (out / "tool_heldout_split.json").write_text(json.dumps(split, indent=1) + "\n")
    return split


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sigs":
        json.dump(signatures(argv[1:]), sys.stdout)
        return 0
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--sigs", type=Path, default=None)
    ap.add_argument("--web-store", default=None)
    ap.add_argument("--eval-web-store", default=EVAL_WEB_STORE)
    a = ap.parse_args(argv)
    build(a.out, a.src, a.web_store, a.sigs, a.eval_web_store)
    return 0


if __name__ == "__main__":
    sys.exit(main())
