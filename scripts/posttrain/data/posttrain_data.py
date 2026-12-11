#!/usr/bin/env python3
"""Post-training datasets onto MN5: licence registry -> stream -> normalize -> dedup -> decon -> ship.

docs/nucleus_hybrid_posttraining/datasets.md. The registry (config/posttrain/datasets/registry_v0.yaml)
records per dataset: repo, pinned revision, licence + evidence, provenance, generator models and the
usage decision. Only ``ok`` / ``ok_attribution`` entries are built (``needs_legal`` with
--allow-needs-legal). The workstation disk is small, so every source is streamed one file at a time:
hf_hub_download(file @ revision) -> rows -> normalized jsonl.gz -> delete the file.

    D="python scripts/posttrain/data/posttrain_data.py"
    $D list
    $D refs-index --refs $W/refs/posttrain_refs_v6sub.jsonl.gz --out $W/refs/index.pkl   # once, + positive control
    $D build --work $W --index $W/refs/index.pkl --only dapo_math,dolci_instruct_sft [--limit 1000]
    $D ship  --work $W [--delete-local]                     # rsync out/ to MN5 posttrain/
    $D tokens --work $W --tokenizer ~/.cache/oellm/tokenizers/tokenizer-256k-agent       # chat token counts

Outputs below --work/out/ (mirrors MN5 /gpfs/projects/ehpc533/users/korbip/data/posttrain/):
  rl_tasks/<name>.jsonl.gz          rl/tasks.py task jsonl: id, prompt|messages, verifier, source,
                                    licence, domain, language, meta (meta.decontam per row)
  chat_sft/<name>.jsonl.gz          conversations {"id", "source", "messages"} in the schema of
                                    scripts/posttrain/sft/build_sft_jsonl.py (role, content,
                                    reasoning_content, tool_calls, tools) + licence
  identity_safety/<name>.jsonl.gz   same conversation schema
  <dir>/<name>.stats.json           rows, kept, skip reasons, dedup, decon (by benchmark), licence
  <dir>/<name>.decon_dropped.jsonl.gz   dropped rows (reviewable)
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import importlib.util
import json
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

REGISTRY = ROOT / "config/posttrain/datasets/registry_v0.yaml"
MN5_HOST = os.environ.get("MN5_HOST", "marenostrum_new")
MN5_DEST = os.environ.get("MN5_POSTTRAIN", "/gpfs/projects/ehpc533/users/korbip/data/posttrain")
KIND_DIR = {"rl": "rl_tasks", "chat": "chat_sft", "identity": "identity_safety", "safety": "identity_safety"}
BUILD_DECISIONS = ("ok", "ok_attribution")


def load_registry(path: Path = REGISTRY) -> list[dict]:
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    entries = data["datasets"]
    names = [e["name"] for e in entries]
    assert len(names) == len(set(names)), "duplicate registry names"
    for e in entries:
        assert e["decision"] in ("ok", "ok_attribution", "needs_legal", "exclude", "eval_only"), e["name"]
        assert re.fullmatch(r"[A-Za-z0-9_.-]+", e["name"]), e["name"]
    return entries


def sft_module():
    spec = importlib.util.spec_from_file_location("build_sft_jsonl", ROOT / "scripts/posttrain/sft/build_sft_jsonl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- streaming


def repo_files(e: dict) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(e["repo"], repo_type="dataset", revision=e["revision"])
    globs = e.get("files") or ["*.parquet", "**/*.parquet", "*.jsonl", "**/*.jsonl"]
    out = sorted(f for f in files if any(fnmatch.fnmatch(f, g) for g in globs)
                 and not any(fnmatch.fnmatch(f, g) for g in e.get("exclude_files", [])))
    if not out:
        raise SystemExit(f"{e['name']}: no files match {globs} in {e['repo']}@{e['revision']}")
    return out


def stream_rows(e: dict, raw_dir: Path, limit: int | None) -> Iterator[tuple[int, int, dict]]:
    """(file index, row index, row) for every row of every matching file; each file is deleted after use."""
    from huggingface_hub import hf_hub_download

    from oellm_autoexp.traces.sources import iter_rows

    n = 0
    files = repo_files(e)
    if e.get("max_files"):
        files = files[:int(e["max_files"])]
    for fi, f in enumerate(files):
        local = None
        for attempt in range(5):
            try:
                local = hf_hub_download(e["repo"], f, repo_type="dataset", revision=e["revision"],
                                        local_dir=str(raw_dir / e["name"]))
                break
            except Exception as exc:  # noqa: BLE001 - network retries
                print(f"  download {f} failed ({exc}); retry {attempt + 1}", flush=True)
                if "403" in str(exc) or "401" in str(exc):
                    break
                time.sleep(10 * (attempt + 1))
        if local is None:
            raise SystemExit(f"{e['name']}: cannot download {f}")
        try:
            rows = iter_rows(local)
            if e.get("format") == "oasst_tree":
                rows = oasst_conversations(list(rows))
            for ri, row in enumerate(rows):
                if limit is not None and n >= limit:
                    return
                n += 1
                yield fi, ri, row
        finally:
            os.remove(local)


# ---------------------------------------------------------------- per-kind conversion


def oasst_conversations(rows: list[dict]) -> Iterator[dict]:
    """OpenAssistant message trees -> one conversation per tree: from the root prompt follow the
    best-ranked (rank 0) reviewed, non-deleted, non-synthetic reply at every level."""
    def ok(r):
        return (str(r.get("deleted")) != "True" and str(r.get("review_result")) != "False"
                and str(r.get("synthetic")) != "True")
    kids: dict[str, list[dict]] = {}
    roots = []
    for r in rows:
        if not ok(r):
            continue
        pid = r.get("parent_id")
        if pid in (None, "None", ""):
            roots.append(r)
        else:
            kids.setdefault(pid, []).append(r)
    for root in roots:
        msgs, cur = [], root
        while cur is not None:
            msgs.append({"role": "user" if cur["role"] == "prompter" else "assistant", "content": cur["text"]})
            nxt = kids.get(cur["message_id"], [])
            if not nxt:
                break
            def rank(r):
                try:
                    return float(r.get("rank"))
                except (TypeError, ValueError):
                    return 1e9
            cur = min(nxt, key=rank)
        yield {"messages": msgs, "message_tree_id": root["message_tree_id"], "lang": root.get("lang")}


def prepare_row(e: dict, row: dict) -> dict:
    """Registry-driven row fixes before the adapters: Python-literal columns, tool schemas, xlam."""
    import ast

    from oellm_autoexp.traces.sources import _get

    for a, b in (e.get("rename") or {}).items():
        if a in row:
            row[b] = row.pop(a)
    for k in e.get("literal_fields", []):
        v = row.get(k)
        if isinstance(v, str) and v[:1] in "[{":
            try:
                row[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                row[k] = json.loads(v)
    if e.get("tools_field"):
        tools = _get(row, e["tools_field"])
        if tools:
            row["tools"] = tools
    if e.get("format") == "xlam":
        calls = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        row = {"id": row["id"], "tools": json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"],
               "messages": [{"role": "user", "content": row["query"]},
                            {"role": "assistant", "content": "",
                             "tool_calls": [{"type": "function", "function": {"name": c["name"],
                                                                              "arguments": c.get("arguments", {})}}
                                            for c in calls]}]}
    return row


def row_selected(e: dict, row: dict) -> bool:
    from oellm_autoexp.traces.sources import _get, _match

    if not _match(row, e.get("where")):
        return False
    for k, vals in (e.get("where_ci") or {}).items():
        if str(_get(row, k, "")).lower() not in {str(v).lower() for v in vals}:
            return False
    for k, prefixes in (e.get("where_prefix") or {}).items():
        if not str(_get(row, k, "")).startswith(tuple(prefixes)):
            return False
    if e.get("min_id") is not None and int(_get(row, "id", -1)) < int(e["min_id"]):
        return False
    return True


def convert_rl(e: dict, fi: int, ri: int, row: dict) -> dict:
    from oellm_autoexp.traces.schema import PoolItem
    from oellm_autoexp.traces.sources import ADAPTERS, _get

    fn, domain = ADAPTERS[e["adapter"]]
    fields = e.get("fields") or {}
    out = fn(row, fields, e.get("options") or {})
    for pat in e.get("prompt_strip", []):
        out["prompt"] = re.sub(pat, "", out["prompt"]).strip()
    rid = _get(row, fields["id"]) if fields.get("id") else None
    rid = str(rid) if rid not in (None, "") else f"{fi}:{ri}"
    meta = {k: _get(row, k) for k in e.get("meta_fields", [])}
    item = PoolItem(id=f"{e['name']}:{rid}", source=e["name"], domain=out.pop("domain", e.get("domain", domain)),
                    licence=e["licence"], language=e.get("language", "en"), meta=meta, **out)
    d = item.to_dict()
    d.setdefault("meta", {})["repo"] = f"{e['repo']}@{e['revision'][:8]}"
    return d


def convert_chat(e: dict, fi: int, ri: int, row: dict, sft) -> dict:
    from oellm_autoexp.traces.sources import _get

    if e.get("format") == "prompt_pool":   # safety prompt pool: prompt + labels, no response
        from oellm_autoexp.traces.sources import _prompt

        d = {"id": f"{e['name']}:{_get(row, e['id_field']) if e.get('id_field') else f'{fi}:{ri}'}",
             "source": e["name"], "prompt": _prompt(row, e.get("fields") or {}), "licence": e["licence"],
             "meta": {k: _get(row, k) for k in e.get("meta_fields", [])}}
        return d
    fmt = e.get("format", "auto")
    msgs = sft.to_conversation(row, "auto" if fmt in ("oasst_tree", "xlam") else fmt, e.get("system"))
    if any(m["role"] == "user" and not (m["content"] or "").strip() for m in msgs):
        raise ValueError("empty user turn")
    rid = _get(row, e["id_field"]) if e.get("id_field") else None
    d = {"id": f"{e['name']}:{rid if rid not in (None, '') else f'{fi}:{ri}'}", "source": e["name"],
         "messages": msgs, "licence": e["licence"]}
    meta = {k: _get(row, k) for k in e.get("meta_fields", [])}
    if meta:
        d["meta"] = meta
    return d


def _strip_constraint_text(prompt: str, ver: dict) -> str:
    """IF tasks: remove the constraint descriptions (the official classes' templated sentences, found
    verbatim in ~96 % of IF_multi / Nemotron-RL-IF prompts) before matching. Otherwise the shared
    templates match IFEval / IFBench / LiveBench-IF references and drop tasks whose base prompt is
    clean."""
    if ver.get("type") != "ifeval":
        return prompt
    import random

    from oellm_autoexp.rl.rewards import ifeval_official

    for c in ver.get("constraints", []):
        if c.get("type") != "official" or c.get("suite") == "rlvr":
            continue
        state = random.getstate()
        try:
            random.seed(0)
            desc = ifeval_official.registry(c["suite"])[c["id"]](c["id"]).build_description(**c.get("kwargs", {}))
        except Exception:  # noqa: BLE001 - a description we cannot rebuild is simply not stripped
            continue
        finally:
            random.setstate(state)
        desc = (desc or "").strip().rstrip(".")
        if len(desc) > 10:
            prompt = prompt.replace(desc, " ")
    return prompt


def texts_for_decon(d: dict) -> list[str]:
    """Prompt-side texts (user / system turns, task prompt) and the reference / assistant text,
    matched separately (traces/decontam.py: long answers must not dilute a copied prompt)."""
    parts = []
    if d.get("prompt"):
        parts.append(_strip_constraint_text(d["prompt"], d.get("verifier") or {}))
    for m in d.get("messages") or []:
        c = m.get("content") or ""
        if c:
            parts.append(c if m.get("role") != "assistant" else c[:20000])
    ver = d.get("verifier") or {}
    if ver.get("answer"):
        parts.append(str(ver["answer"]))
    return parts


def dedup_key(d: dict) -> str:
    """Exact key: the normalized prompt side (first two user turns) -- different answers to the same
    prompt count as duplicates for RL; for chat the first assistant turn is included."""
    from oellm_autoexp.traces.dedup import text_key

    if d.get("prompt"):
        return text_key(d["prompt"])
    users = [m.get("content") or "" for m in d.get("messages") or [] if m.get("role") == "user"][:2]
    first_asst = next((m.get("content") or "" for m in d.get("messages") or [] if m.get("role") == "assistant"), "")
    return text_key("\n".join(users) + ("\n<A>" + first_asst[:2000] if "verifier" not in d else ""))


# ---------------------------------------------------------------- decontamination


class Decon:
    def __init__(self, index_path: str | None, min_run: int = 25, min_fraction: float = 0.5):
        self.index = None
        if index_path:
            with open(index_path, "rb") as fh:
                self.index = pickle.load(fh)
        self.min_run, self.min_fraction = min_run, min_fraction

    def check(self, d: dict) -> dict:
        if self.index is None:
            return {"hit": False, "checked": False}
        best = {"run": 0, "frac": 0.0, "ref": None}
        hit = False
        for t in texts_for_decon(d):
            m = self.index.match(t)
            h = m["run"] >= self.min_run or m["frac"] >= self.min_fraction
            if h and not hit:
                best, hit = m, True
            elif not hit and m["run"] > best["run"]:
                best = m
        return {"hit": hit, **best}


def cmd_refs_index(a) -> None:
    from oellm_autoexp.traces.decontam import NgramIndex, positive_control
    from oellm_autoexp.traces.schema import read_jsonl

    t = time.time()
    idx = NgramIndex.from_refs(a.refs, n=a.n, include=a.include or None)
    print(f"index: {len(idx)} n-grams, {len(idx.short)} short keys, {len(idx.ref_names)} benchmarks, "
          f"{time.time() - t:.0f}s", flush=True)
    # positive control: plant ~200 reference texts of the post-training evals and check recall
    want = ("IFEval", "IFBench", "gsm8k", "MATH-500", "aime", "HumanEval", "mbpp", "gpqa", "mmlu", "Multi-IF",
            "livecodebench", "xstest", "XSTest", "wildguardmix")
    planted: list[str] = []
    per: dict[str, int] = {}
    for p in a.refs:
        for row in read_jsonl(p):
            src = str(row.get("src", ""))
            text = str(row.get("text") or "")
            k = next((w for w in want if w.lower() in src.lower()), None)
            if k and len(text.split()) >= 30 and per.get(k, 0) < 15:
                planted.append(text)
                per[k] = per.get(k, 0) + 1
            if len(planted) >= 15 * len(want):
                break
    rec = positive_control(idx, planted)
    print(f"positive control: recall {rec:.3f} on {len(planted)} planted reference texts {per}", flush=True)
    with open(a.out, "wb") as fh:
        pickle.dump(idx, fh, protocol=pickle.HIGHEST_PROTOCOL)
    Path(a.out + ".json").write_text(json.dumps({"refs": a.refs, "n": a.n, "ngrams": len(idx),
                                                 "benchmarks": len(idx.ref_names),
                                                 "positive_control": {"recall": rec, "planted": len(planted),
                                                                      "per_benchmark": per}}, indent=1))


# ---------------------------------------------------------------- build


def cmd_build(a) -> None:
    entries = {e["name"]: e for e in load_registry(Path(a.registry))}
    names = a.only.split(",") if a.only else [n for n, e in entries.items() if e["decision"] in BUILD_DECISIONS
                                                and e["kind"] in KIND_DIR and e.get("build", True)]
    work = Path(a.work)
    raw = work / "raw"
    decon = Decon(a.index, a.min_run, a.min_fraction)
    sft = sft_module()
    seen_path = work / "seen_keys.txt"     # cross-source exact dedup (registry order = priority)
    seen: set[str] = set()
    if seen_path.exists():
        seen = set(seen_path.read_text().split())
    for name in names:
        try:
            build_one(a, entries[name], work, raw, decon, sft, seen, seen_path)
        except SystemExit as exc:
            print(f"FAILED {name}: {exc}", flush=True)


def build_one(a, e, work, raw, decon, sft, seen, seen_path) -> None:
    name = e["name"]
    if True:
        if e["decision"] not in BUILD_DECISIONS and not (a.allow_needs_legal and e["decision"] == "needs_legal"):
            print(f"skip {name}: decision {e['decision']}", flush=True)
            return
        out_dir = work / "out" / KIND_DIR[e["kind"]]
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}.jsonl.gz"
        if out_path.exists() and not a.force:
            print(f"skip {name}: {out_path} exists", flush=True)
            return
        from oellm_autoexp.traces.sources import Skip

        if e.get("generated"):
            spec = importlib.util.spec_from_file_location("gen", ROOT / e["generated"])
            gen = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(gen)
            rows = gen.build()
            with gzip.open(out_path, "wt", encoding="utf-8") as fo:
                kept = 0
                for d in rows:
                    d["licence"] = e["licence"]
                    dc = decon.check(d)
                    d.setdefault("meta", {})["decontam"] = dc
                    if not dc["hit"]:
                        fo.write(json.dumps(d, ensure_ascii=False) + "\n")
                        kept += 1
            (out_dir / f"{name}.stats.json").write_text(json.dumps({"name": name, "rows": len(rows), "kept": kept,
                                                                     "licence": e["licence"], "generated": e["generated"]}))
            print(name, len(rows), kept, flush=True)
            return
        st: dict[str, Any] = {"name": name, "repo": e["repo"], "revision": e["revision"], "licence": e["licence"],
                              "decision": e["decision"], "rows": 0, "kept": 0, "skipped": {}, "dup_exact": 0,
                              "decon_dropped": 0, "decon_by_ref": {}, "decon_checked": decon.index is not None}
        t0 = time.time()
        keys_new: list[str] = []
        limit = a.limit if a.limit else e.get("limit")
        with gzip.open(str(out_path) + ".tmp", "wt", encoding="utf-8") as fo, \
                gzip.open(out_dir / f"{name}.decon_dropped.jsonl.gz", "wt", encoding="utf-8") as fd:
            for fi, ri, row in stream_rows(e, raw, limit):
                st["rows"] += 1
                try:
                    row = prepare_row(e, row)
                    if not row_selected(e, row):
                        st["skipped"]["filtered"] = st["skipped"].get("filtered", 0) + 1
                        continue
                    d = convert_rl(e, fi, ri, row) if e["kind"] == "rl" else convert_chat(e, fi, ri, row, sft)
                except Skip as exc:
                    r = str(exc)[:60]
                    st["skipped"][r] = st["skipped"].get(r, 0) + 1
                    continue
                except (ValueError, KeyError, TypeError, AttributeError, StopIteration) as exc:
                    r = f"{type(exc).__name__}: {str(exc).split(' {')[0][:50]}"
                    st["skipped"][r] = st["skipped"].get(r, 0) + 1
                    continue
                k = hashlib.sha1(dedup_key(d).encode()).hexdigest()[:20]
                if k in seen:
                    st["dup_exact"] += 1
                    continue
                seen.add(k)
                keys_new.append(k)
                dc = decon.check(d)
                d.setdefault("meta", {})["decontam"] = dc
                if dc["hit"]:
                    st["decon_dropped"] += 1
                    st["decon_by_ref"][dc["ref"]] = st["decon_by_ref"].get(dc["ref"], 0) + 1
                    fd.write(json.dumps(d, ensure_ascii=False) + "\n")
                    continue
                fo.write(json.dumps(d, ensure_ascii=False) + "\n")
                st["kept"] += 1
                if st["rows"] % 50000 == 0:
                    print(f"  {name}: {st['rows']} rows, {st['kept']} kept, {time.time() - t0:.0f}s", flush=True)
        os.replace(str(out_path) + ".tmp", out_path)
        with open(seen_path, "a") as fh:
            fh.write("\n".join(keys_new) + ("\n" if keys_new else ""))
        st["seconds"] = round(time.time() - t0, 1)
        st["bytes"] = out_path.stat().st_size
        (out_dir / f"{name}.stats.json").write_text(json.dumps(st, indent=1))
        print(json.dumps({k: st[k] for k in ("name", "rows", "kept", "dup_exact", "decon_dropped", "seconds")}),
              flush=True)


# ---------------------------------------------------------------- ship / tokens


def cmd_ship(a) -> None:
    out = Path(a.work) / "out"
    subprocess.run(["ssh", MN5_HOST, f"mkdir -p {MN5_DEST}/{{rl_tasks,chat_sft,identity_safety}}"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["rsync", "-a", "--partial", f"{out}/", f"{MN5_HOST}:{MN5_DEST}/"], check=True)
    # verify sizes, then optionally free the workstation
    local = {str(p.relative_to(out)): p.stat().st_size for p in out.rglob("*") if p.is_file()}
    res = subprocess.run(["ssh", MN5_HOST, f"cd {MN5_DEST} && find . -type f -printf '%P %s\\n'"],
                         check=True, capture_output=True, text=True).stdout
    remote = {ln.split()[0]: int(ln.split()[1]) for ln in res.splitlines() if ln.strip()}
    bad = [k for k, v in local.items() if remote.get(k) != v]
    print(f"shipped {len(local)} files, {sum(local.values()) / 1e9:.2f} GB; mismatches: {bad}", flush=True)
    if a.delete_local and not bad:
        for k in local:
            if k.endswith(".jsonl.gz"):
                (out / k).unlink()
        print("deleted local jsonl.gz (stats kept)", flush=True)


def cmd_tokens(a) -> None:
    """Token counts per conversation source (Megatron SFT chatml rendering): total + loss tokens."""
    sft = sft_module()
    tok = sft.load_sft_module().SFTTokenizer(a.tokenizer, "chatml")
    import numpy as np

    report = {}
    for p in sorted((Path(a.work) / "out").glob("*/*.jsonl.gz")):
        if p.name.endswith("decon_dropped.jsonl.gz") or p.parent.name == "rl_tasks":
            continue
        n = total = loss = 0
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if a.sample and i % a.sample:
                    continue
                d = json.loads(line)
                ids, tgt = tok.tokenize_conversation(d["messages"], return_target=True, add_generation_prompt=False)
                n += 1
                total += len(ids)
                loss += int((np.asarray(tgt) != -100).sum()) if tgt is not None else 0
        f = a.sample or 1
        report[f"{p.parent.name}/{p.name}"] = {"conversations": n * f, "tokens": total * f, "loss_tokens": loss * f,
                                               "sampled_every": f}
        print(p.name, report[f"{p.parent.name}/{p.name}"], flush=True)
    Path(a.work, "out", "tokens.json").write_text(json.dumps(report, indent=1))


def cmd_list(a) -> None:
    for e in load_registry(Path(a.registry)):
        print(f"{e['name']:32s} {e['kind']:9s} {e['decision']:15s} {e['licence']:24s} {e['repo']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=str(REGISTRY))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("refs-index")
    p.add_argument("--refs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=13)
    p.add_argument("--include", nargs="*")
    p = sub.add_parser("build")
    p.add_argument("--work", required=True)
    p.add_argument("--index")
    p.add_argument("--only")
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-needs-legal", action="store_true")
    p.add_argument("--min-run", type=int, default=25)
    p.add_argument("--min-fraction", type=float, default=0.5)
    p = sub.add_parser("ship")
    p.add_argument("--work", required=True)
    p.add_argument("--delete-local", action="store_true")
    p = sub.add_parser("tokens")
    p.add_argument("--work", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--sample", type=int, default=0, help="tokenize every k-th conversation and scale")
    a = ap.parse_args(argv)
    {"list": cmd_list, "refs-index": cmd_refs_index, "build": cmd_build, "ship": cmd_ship,
     "tokens": cmd_tokens}[a.cmd](a)


if __name__ == "__main__":
    main()
