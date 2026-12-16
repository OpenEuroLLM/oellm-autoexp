#!/usr/bin/env python3
"""Read-only launch preflight of the anneal (todo.md §4.5; posttraining_improvement.md "one read-only preflight").

For every target of a typed config (config/posttrain/anneal_preflight/*.yaml: a run config + overrides) it renders
the run exactly as run_autoexp.py would (same Hydra composition, same snapshot: run it from the snapshot you will
enqueue from) and resolves every launch input against the filesystem:

  render          the config composes and resolves (the Megatron arguments below are the rendered ones)
  snapshot        SYNC_STAMP of this checkout (the Megatron rev) >= the required rev (git ancestry where the snapshot
                  has git metadata, else the required Megatron flags in megatron/training/arguments.py)
  checkpoint      the load dir's tracker + its iter dir (.metadata); main_decay: tracker == the decay start (the main
                  run saved there and stopped); branch arms: the arm's seeded tracker, else the protected branch copy,
                  else the main run's iter_<branch_it> that protect_branch_ckpt.sh would link
  mix             data_args_path exists, its manifest passes build_anneal_mix.py --verify (tokens, two phases)
  mix prefixes    every prefix: .idx + .bin; chat prefixes (masked): .lossmask + .lossmask.json (num_tokens ==
                  the .idx tokens); .docgroup.npz counted (optional)
  packing plans   every --packing-plan-path dir has complete.json
  index bundle    the --dataloader-index-bundle files (if set)
  valid sets      every --fixed-valid-data-path prefix (+ sidecar for chat sets); the P0.5 sets of the config:
                  present, and wired into the run (aux.extra_valid_paths)
  tokenizer       --tokenizer-model exists
  exports         eval export views: .downstream_ready, a chat template, generation_config eos ids include the
                  ids of every config `stop_tokens` entry (<eos>, <|im_end|>)
  start condition every condition of job.start_condition evaluated as the monitor would (file / shell test /
                  command: the mix gate) -- all read-only

    python scripts/posttrain/anneal/anneal_preflight.py --config config/posttrain/anneal_preflight/v1.yaml \
        [--target NAME ...] [--dry-run-root DIR] [--json OUT]
exit 0 = no FAIL. --dry-run-root DIR maps every absolute path to DIR/<path> (a local mock tree; the tests).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import build_anneal_mix as bam  # noqa: E402

# prefixes that MUST carry a loss-mask sidecar (masked chat); any other prefix with a .lossmask is checked too
CHAT_RE = re.compile(r"/chat_sft[^/]*/|-masked/")




def idx_tokens(prefix: str) -> tuple[int, int]:
    """(tokens, documents) from a .idx without numpy (the autoexp env on the MN5 login has none)."""
    import array
    import struct

    with open(prefix + ".idx", "rb") as f:
        head = f.read(34)
        assert head[:9] == b"MMIDIDX\x00\x00", prefix
        seq_count, doc_count = struct.unpack("<QQ", head[18:34])
        a = array.array("i")
        a.frombytes(f.read(4 * seq_count))
    assert a.itemsize == 4 and len(a) == seq_count, prefix
    return sum(a), doc_count - 1


def read_mix(path: str) -> list[tuple[float, str]]:
    rows = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            w, p = line.split()[:2]
            rows.append((float(w), p))
    return rows


# ------------------------------------------------------------------------------------------------ typed config
@dataclass
class Target:
    name: str
    config: str
    overrides: list = field(default_factory=list)
    kind: str = "branch"                  # branch | main_decay | none


@dataclass
class PreflightConfig:
    targets: list
    required_megatron_rev: str = "a6313753b"
    required_megatron_flags: list = field(default_factory=list)
    p05_valid: dict = field(default_factory=dict)       # {name: prefix}
    exports: list = field(default_factory=list)
    stop_tokens: list = field(default_factory=lambda: ["<eos>", "<|im_end|>"])
    max_prefixes: int = 0                               # 0 = every prefix of a mix

    @staticmethod
    def load(path: str) -> "PreflightConfig":
        d = yaml.safe_load(open(path))
        unknown = set(d) - set(PreflightConfig.__dataclass_fields__)
        if unknown:
            raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
        d["targets"] = [Target(**t) for t in d["targets"]]
        for t in d["targets"]:
            assert t.kind in ("branch", "main_decay", "none"), t.kind
        return PreflightConfig(**d)


# ------------------------------------------------------------------------------------------------ helpers
class Report:
    def __init__(self, target: str):
        self.target = target
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, item: str, detail: str = "") -> None:
        assert status in ("PASS", "FAIL", "WARN", "INFO"), status
        self.rows.append((status, item, detail))

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for s, _, _ in self.rows)


def P(path: str, root: str) -> str:
    """A path on the checked filesystem (--dry-run-root maps absolute paths under DIR)."""
    if root and path and os.path.isabs(path) and not path.startswith(root):
        return os.path.join(root, path.lstrip("/"))
    return path


def render(target: Target) -> dict:
    """The resolved config of a target, as run_autoexp.py composes it (from this checkout)."""
    import oellm_autoexp  # noqa: F401  (installs the hydra_fast omegaconf shim first, as run_autoexp.py)
    import oellm_autoexp.backends.megatron_backend  # noqa: F401  (registers argsmegatron)
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from oellm_autoexp.hydra_staged_sweep.config.resolvers import register_default_resolvers

    register_default_resolvers()
    with initialize_config_dir(version_base=None, config_dir=os.path.join(ROOT, "config")):
        cfg = compose(config_name=target.config, overrides=list(target.overrides))
    return OmegaConf.to_container(cfg, resolve=True)


def megatron_rev() -> tuple[str | None, str]:
    stamp = os.path.join(ROOT, "SYNC_STAMP")
    if os.path.exists(stamp):
        for line in open(stamp):
            f = line.split()
            if f and f[0] == "submodules/Megatron-LM":
                return f[2], f"SYNC_STAMP: {line.strip()}"
    try:
        rev = subprocess.run(["git", "-C", os.path.join(ROOT, "submodules/Megatron-LM"), "rev-parse", "--short",
                              "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
        return rev or None, "git (no SYNC_STAMP: a live checkout)"
    except (OSError, subprocess.SubprocessError):
        return None, "no SYNC_STAMP, no git"


def check_snapshot(cfg: PreflightConfig, rep: Report) -> None:
    rev, src = megatron_rev()
    mdir = os.path.join(ROOT, "submodules/Megatron-LM")
    anc = None
    if rev:
        try:
            r = subprocess.run(["git", "-C", mdir, "merge-base", "--is-ancestor", cfg.required_megatron_rev, rev],
                               capture_output=True, text=True, timeout=60)
            anc = {0: True, 1: False}.get(r.returncode)
        except (OSError, subprocess.SubprocessError):
            anc = None
    args_py = os.path.join(mdir, "megatron/training/arguments.py")
    text = open(args_py).read() if os.path.exists(args_py) else ""
    missing = [f for f in cfg.required_megatron_flags if f"'{f}'" not in text and f'"{f}"' not in text]
    if anc is True and not missing:
        rep.add("PASS", "snapshot Megatron", f"{rev} contains {cfg.required_megatron_rev} ({src})")
    elif anc is False:
        rep.add("FAIL", "snapshot Megatron", f"{rev} does NOT contain {cfg.required_megatron_rev} ({src})")
    elif missing:
        rep.add("FAIL", "snapshot Megatron", f"{rev}: flags missing in arguments.py: {missing} ({src})")
    else:
        rep.add("PASS", "snapshot Megatron", f"{rev}: no git ancestry here, all {len(cfg.required_megatron_flags)} "
                f"required flags present ({src})")
    stamp = os.path.join(ROOT, "SYNC_STAMP")
    if os.path.exists(stamp):
        dirty = [ln.split()[0] for ln in open(stamp) if ln.strip() and not ln.strip().endswith("dirty=da39a3ee5e6b")]
        rep.add("INFO", "snapshot SYNC_STAMP", f"{ROOT}; repos with uncommitted changes: {dirty or 'none'}")
    else:
        rep.add("WARN", "snapshot SYNC_STAMP", f"{ROOT} has no SYNC_STAMP (not a synced snapshot)")


def tracker(d: str) -> int | None:
    t = os.path.join(d, "latest_checkpointed_iteration.txt")
    if not os.path.exists(t):
        return None
    s = open(t).read().strip()
    return int(s) if s.isdigit() else None


def check_ckpt(target: Target, c: dict, rep: Report, root: str) -> None:
    m, aux = c["backend"]["megatron"], c.get("aux", {})
    load = m.get("load")
    it = tracker(P(load, root)) if load else None
    br = int(aux.get("branch_it", 0) or 0)
    if target.kind == "main_decay":
        if it is None:
            rep.add("FAIL", "checkpoint (main run)", f"no tracker in {load}")
            return
        it_dir = os.path.join(P(load, root), f"iter_{it:07d}")
        meta = os.path.exists(os.path.join(it_dir, ".metadata"))
        if it == br and meta:
            rep.add("PASS", "checkpoint (main run)", f"tracker {it} == decay start, {it_dir} complete")
        elif it < br:
            rep.add("WARN", "checkpoint (main run)", f"tracker {it} < decay start {br}: the main run must save at {br} "
                    f"and stop there (exit_interval) before this phase starts")
        elif it > br:
            rep.add("FAIL", "checkpoint (main run)", f"tracker {it} > decay start {br}: the new phase would resume "
                    f"mid-phase (unless this decay phase itself saved it)")
        else:
            rep.add("FAIL", "checkpoint (main run)", f"tracker {it} but {it_dir}/.metadata missing")
        return
    if target.kind == "none":
        return
    if it is not None:
        rep.add("PASS", "checkpoint (arm)", f"{load}: seeded, tracker {it}")
        return
    bc = aux.get("branch_ckpt")
    bit = tracker(P(bc, root)) if bc else None
    main = aux.get("main_ckpt")
    src = os.path.join(P(main, root), f"iter_{br:07d}") if main else ""
    if bit is not None:
        rep.add("WARN", "checkpoint (arm)", f"{load}: not seeded; protected copy {bc} at {bit} exists "
                f"(protect_branch_ckpt.sh IT={br} seed {load})")
    elif src and os.path.exists(os.path.join(src, ".metadata")):
        rep.add("WARN", "checkpoint (arm)", f"{load}: not seeded, no protected copy {bc}; the main run's {src} "
                f"exists (protect_branch_ckpt.sh IT={br} protect + seed; the user's decision, todo §4.2)")
    else:
        rep.add("FAIL", "checkpoint (arm)", f"{load}: not seeded, no {bc}, no main-run save iter_{br:07d} in {main}")


def check_prefix(p: str, root: str, chat: bool) -> list[str]:
    q = P(p, root)
    miss = [ext for ext in (".idx", ".bin") if not os.path.exists(q + ext)]
    if miss:
        return [f"{p}: missing {','.join(miss)}"]
    if chat:
        if not (os.path.exists(q + ".lossmask") and os.path.exists(q + ".lossmask.json")):
            return [f"{p}: chat prefix without .lossmask / .lossmask.json"]
        try:
            lm = json.load(open(q + ".lossmask.json"))
            tok, _ = idx_tokens(q)
            n = int(lm.get("num_tokens", -1))
            size = os.path.getsize(q + ".lossmask")
            # a view (.idx subset of the .bin) keeps the full sidecar: compare against the .bin
            bin_tokens = os.path.getsize(q + ".bin") // 4
            if n not in (tok, bin_tokens) or size != n:
                return [f"{p}: sidecar num_tokens {n} / {size} bytes vs .idx {tok} / .bin {bin_tokens} tokens"]
        except Exception as e:  # noqa: BLE001
            return [f"{p}: sidecar unreadable ({e})"]
    return []


def check_mix(cfg: PreflightConfig, target: Target, c: dict, rep: Report, root: str) -> None:
    m, aux = c["backend"]["megatron"], c.get("aux", {})
    mix = m.get("data_args_path")
    if not mix:
        rep.add("INFO", "mix", "no data_args_path (data_path in the config)")
        return
    q = P(mix, root)
    if not os.path.exists(q):
        rep.add("FAIL", "mix", f"{mix} missing (build_anneal_mix.py)")
        return
    rows = read_mix(q)
    rep.add("PASS", "mix", f"{mix}: {len(rows)} prefixes, weights sum {sum(w for w, _ in rows):.4f}")
    if target.kind != "none":
        tokens = aux.get("decay_tokens", aux.get("anneal_tokens"))
        two = str(aux.get("two_phase", "False")) == "True"
        late = aux.get("late_mix") if two else None
        early = aux.get("anneal_mix") if two else mix
        probs = bam.verify_manifest(P(early, root), float(tokens) if tokens else None,
                                    P(late, root) if late else None, aux.get("late_frac") if late else None)
        if probs:
            rep.add("FAIL", "mix manifest", "; ".join(probs)[:600])
        else:
            rep.add("PASS", "mix manifest", f"{early}{' + ' + late if late else ''} at {float(tokens):.4g} tokens")
    sel = rows if not cfg.max_prefixes else rows[: cfg.max_prefixes]
    bad, nchat, ngroups = [], 0, 0
    for _, p in sel:
        chat = bool(CHAT_RE.search(p)) or os.path.exists(P(p, root) + ".lossmask")
        nchat += chat
        bad += check_prefix(p, root, chat)
        ngroups += os.path.exists(P(p, root) + ".docgroup.npz")
    if bad:
        rep.add("FAIL", "mix prefixes", f"{len(bad)} of {len(sel)} bad, e.g. {bad[:3]}")
    else:
        rep.add("PASS", "mix prefixes", f"{len(sel)} prefixes (.idx/.bin), {nchat} chat with valid sidecars")
    rep.add("INFO", "doc groups", f"{ngroups} prefixes with .docgroup.npz")


def check_plans(c: dict, rep: Report, root: str) -> None:
    m = c["backend"]["megatron"]
    plans = m.get("packing_plan_path") or []
    if isinstance(plans, str):
        plans = [plans]
    for p in plans:
        ok = os.path.exists(os.path.join(P(p, root), "complete.json"))
        rep.add("PASS" if ok else "FAIL", "packing plan", f"{p}/complete.json" + ("" if ok else " missing "
                "(prepare_anneal_chat_plan.py cache / plan / check)"))
    if not plans:
        rep.add("INFO", "packing plan", "none")
    b = m.get("dataloader_index_bundle")
    if b:
        got = [f for f in os.listdir(os.path.dirname(P(b, root)) or ".") if f.startswith(os.path.basename(b))] \
            if os.path.isdir(os.path.dirname(P(b, root))) else []
        rep.add("PASS" if got else "FAIL", "index bundle", f"{b}: {len(got)} files")
    else:
        rep.add("INFO", "index bundle", "none (the new blend's indices are built by rank 0 / prepare_cache)")


def check_valid(cfg: PreflightConfig, c: dict, rep: Report, root: str) -> None:
    m = c["backend"]["megatron"]
    paths = m.get("fixed_valid_data_path") or []
    names = m.get("validation_set_names") or []
    bad = []
    for p in paths:
        bad += check_prefix(p, root, bool(CHAT_RE.search(p)) or os.path.exists(P(p, root) + ".lossmask"))
    rep.add("FAIL" if bad else "PASS", "fixed valid sets", f"{len(paths)} sets {names}" + (f": {bad}" if bad else ""))
    for n, p in cfg.p05_valid.items():
        q = P(p, root)
        have = os.path.exists(q + ".idx") and os.path.exists(q + ".bin")
        wired = p in paths
        if have and wired:
            rep.add("PASS", f"P0.5 set {n}", p)
        elif have:
            rep.add("WARN", f"P0.5 set {n}", f"{p} exists but is not in the run (aux.extra_valid_paths)")
        else:
            rep.add("FAIL" if wired else "WARN", f"P0.5 set {n}", f"{p} missing")


def check_misc(cfg: PreflightConfig, c: dict, rep: Report, root: str) -> None:
    m = c["backend"]["megatron"]
    for key in ("tokenizer_model", "data_cache_path"):
        v = m.get(key)
        if v:
            rep.add("PASS" if os.path.exists(P(v, root)) else "FAIL", key, v)
    flags = {"dataloader_loss_mask_sidecar": True, "loss_token_floor": None, "log_loss_groups": None,
             "weight_avg_shape": None, "phase_transition_iterations": None}
    rep.add("INFO", "rendered", ", ".join(f"{k}={m.get(k)}" for k in flags) +
            f", train_iters={m.get('train_iters')}, exit_interval={m.get('exit_interval')}, lr {m.get('lr')} -> "
            f"{m.get('min_lr')} ({m.get('lr_decay_style')}, wsd {m.get('lr_wsd_decay_iters')})")


def check_exports(cfg: PreflightConfig, rep: Report, root: str) -> None:
    for e in cfg.exports:
        q = P(e, root)
        if not os.path.isdir(q):
            rep.add("FAIL", "export", f"{e} missing")
            continue
        probs = []
        if not os.path.exists(os.path.join(q, ".downstream_ready")):
            probs.append("no .downstream_ready")
        tc = os.path.join(q, "tokenizer_config.json")
        has_tmpl = os.path.exists(os.path.join(q, "chat_template.jinja")) or (
            os.path.exists(tc) and "chat_template" in json.load(open(tc)))
        if not has_tmpl:
            probs.append("no chat template")
        ids = {}
        at = os.path.join(q, "added_tokens.json")
        if os.path.exists(at):
            ids.update(json.load(open(at)))
        tj = os.path.join(q, "tokenizer.json")
        if os.path.exists(tj) and any(t not in ids for t in cfg.stop_tokens):
            for t in json.load(open(tj)).get("added_tokens", []):
                ids.setdefault(t["content"], t["id"])
        gen = json.load(open(os.path.join(q, "generation_config.json"))) if os.path.exists(
            os.path.join(q, "generation_config.json")) else {}
        eos = gen.get("eos_token_id")
        eos = set(eos if isinstance(eos, list) else [eos])
        for t in cfg.stop_tokens:
            if t not in ids:
                probs.append(f"{t} not in the tokenizer")
            elif ids[t] not in eos:
                probs.append(f"{t} ({ids[t]}) not in generation_config eos {sorted(x for x in eos if x is not None)}")
        rep.add("FAIL" if probs else "PASS", "export", f"{e}" + (f": {'; '.join(probs)}" if probs else
                f": ready, chat template, eos {sorted(eos)}"))


def check_start(c: dict, rep: Report, root: str) -> None:
    sc = (c.get("job") or {}).get("start_condition")
    if not sc:
        rep.add("INFO", "start condition", "none")
        return
    conds = sc.get("conditions", [sc]) if sc.get("class_name") in ("AndCondition", "CompositeCondition") else [sc]
    for cd in conds:
        k = cd.get("class_name")
        if k == "FileExistsCondition":
            ok = os.path.exists(P(cd["path"], root))
            rep.add("PASS" if ok else "FAIL", "start: file", cd["path"])
        elif k == "ShellCommandCondition":
            cmd = cd["command"]
            if root:
                cmd = re.sub(r"(?<![\w./])(/gpfs/\S+)", lambda mm: P(mm.group(1), root), cmd)
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
            rep.add("PASS" if r.returncode == 0 else "FAIL", "start: shell", f"{cd['command'][:160]} -> rc {r.returncode}")
        elif k == "CommandCondition":
            def mp(x):
                x = str(x)
                if x.startswith("--") and "=/" in x:
                    k, v = x.split("=", 1)
                    return f"{k}={P(v, root)}"
                return P(x, root) if x.startswith("/gpfs/") else x
            cmd = [mp(x) for x in cd["command"]]
            if cmd and (cmd[0] == "python" or not os.path.exists(cmd[0])):
                cmd[0] = sys.executable          # e.g. the MN5 autoexp_env path in a local check
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            msg = (r.stdout + r.stderr).strip().splitlines()
            rep.add("PASS" if r.returncode == 0 else "FAIL", "start: command",
                    f"{' '.join(str(x) for x in cd['command'][:4])} ... -> rc {r.returncode}"
                    + (f" ({msg[-1][:200]})" if msg else ""))
        else:
            rep.add("WARN", "start condition", f"{k} not evaluated by the preflight")


def run_target(cfg: PreflightConfig, t: Target, root: str) -> Report:
    rep = Report(t.name)
    try:
        c = render(t)
    except Exception as e:  # noqa: BLE001
        rep.add("FAIL", "render", f"{t.config} {t.overrides}: {type(e).__name__}: {str(e)[:300]}")
        return rep
    rep.add("PASS", "render", f"{t.config} {' '.join(t.overrides)} -> job {c['job']['name']}")
    check_ckpt(t, c, rep, root)
    check_mix(cfg, t, c, rep, root)
    check_plans(c, rep, root)
    check_valid(cfg, c, rep, root)
    check_misc(cfg, c, rep, root)
    check_start(c, rep, root)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--target", action="append", default=[])
    ap.add_argument("--dry-run-root", default=os.environ.get("AUTOEXP_DRY_RUN_ROOT", ""))
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    cfg = PreflightConfig.load(a.config)
    root = os.path.abspath(a.dry_run_root) if a.dry_run_root else ""
    reps = []
    common = Report("common")
    check_snapshot(cfg, common)
    check_exports(cfg, common, root)
    reps.append(common)
    for t in cfg.targets:
        if a.target and t.name not in a.target:
            continue
        reps.append(run_target(cfg, t, root))
    out = []
    for r in reps:
        out.append(f"\n## {r.target}\n\n| status | item | detail |\n|---|---|---|")
        out += [f"| {s} | {i} | {d.replace('|', '/')} |" for s, i, d in r.rows]
    nfail = sum(r.failed for r in reps)
    out.append(f"\nPREFLIGHT {'PASS' if not nfail else 'FAIL'}: " +
               ", ".join(f"{r.target} {'FAIL' if r.failed else 'ok'}" for r in reps))
    print("\n".join(out), flush=True)
    if a.json:
        bam.write_atomic(a.json, json.dumps([{"target": r.target, "rows": r.rows} for r in reps], indent=1))
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
