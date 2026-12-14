"""Generate sweep500m/trial_{adam,muon,muown_classical}.yaml from sweep100m/grid_<optimizer>.yaml.

Usage: python3 gen_sweep500m.py <path to opt_scale>

Same construction as ../sweep250m/gen_sweep250m.py. The 500M files are the 100M grid files with these changes, each applied as a checked text
replacement (the script stops if a line it expects is missing or ambiguous):
  model        1152 wide, 6 blocks (100M: 640 x 4, 250M: 896 x 5); same block, experts and vocabulary
  parallelism  8 nodes, experts split over the 4 GPUs of a node, HybridEP dispatcher,
               micro-batch 4 (smoke test 18 at 500M)
  NCCL         NCCL_P2P_PXN_LEVEL=0 and NCCL_NET_GDR_LEVEL=SYS: without them the first checkpoint
               save on several nodes crashes (smoke tests 20 / 21, LOG.md 2026-11-21)
  restarts     no clean stop at 11.5 h (the monitor would not resubmit it); a job that reaches the
               12 h limit is killed and resubmitted, and resumes from its rolling checkpoint
  step counts  scaled by the active parameter count, so the budgets are again 20 / 40 / 80
               tokens per active parameter
  data reader  dataloader_type single for the stable run and the cooldowns, so a cooldown
               continues in the sample list where its branch checkpoint stopped and reads no
               sequence the stable run had read before that point (../data_order_check)
  names        hyb500m_* job names and output folders
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sweep100m"))
from gen_ext8x import LOG_EVENTS  # noqa: E402  restart rules with the time-limit rule, no clean-stop rule

root = sys.argv[1]
OPTS = ["adam", "muon", "muown_classical"]

H, BLOCKS = 1152, 6
ACTIVE = 485_795_000        # active parameters without the embedding, (60.2 h^2 + 939 h) x blocks
# Steps at batch 256 (the files scale them by 256 / batch). 1x budget = 20 x ACTIVE tokens =
# 9264 steps of 256 x 4096 tokens; a cooldown is the last 20 %. All are multiples of 4.
BR1, END1, BR2, END2, BR4, END4 = 7412, 9264, 14824, 18528, 29648, 37056
EVAL = 1056                 # evaluation every 1056 steps at batch 256 (about BR1 / 7); cooldowns: half
ROLL = 1852                 # rolling checkpoint every 1852 steps at batch 256 (about 40 min at 8 nodes)
GBS = [1024]
NODES = 8
OUT = "/e/project1/e-aif-2026sc04-211/users/slaing"   # output root: project file system (20 TB quota)
COST = 535                  # GPU-h per ladder at batch 1024, 8 nodes (smoke test 18 x 1.1 restarts x 1.1 for 8 nodes)

TRIAL = {                   # two learning rates per optimizer: the 100M batch-512 optimum at 4x
    # (AdamW 2e-3, Muon / Muown 4e-3) and one step lower (larger model). beta / momentum 0.9: best
    # at batch 512 at 100M for all three (AdamW: the 100M token-horizon rule would suggest ~0.8 at
    # batch 1024; untested, so 0.9).
    "adam": dict(val="0.9", lrs=["1.e-3", "2.e-3"]),
    "muon": dict(val="0.9", lrs=["2.e-3", "4.e-3"]),
    "muown_classical": dict(val="0.9", lrs=["2.e-3", "4.e-3"]),
}
STAGES = ["stable", "cooldown1x", "cooldown2x", "cooldown4x", "score1x", "score2x", "score4x"]


def sub(t, a, b, n=1):
    assert t.count(a) == n, (a[:70], t.count(a), n)
    return t.replace(a, b)


def body(opt):
    t = open(f"{root}/sweep100m/grid_{opt}.yaml").read()
    t = t[t.index("defaults:\n"):t.index("sweep:\n")]
    hk = "beta" if opt == "adam" else "mom"
    # names, folders, tags
    t = t.replace("hyb100m_sweep", "hyb500m_sweep")
    t = sub(t, 'WANDB_TAGS: "jupiter,sweep,grid,hybrid_gdn_moe,hyb100m,', 'WANDB_TAGS: "jupiter,sweep500m,trial,hybrid_gdn_moe,hyb500m,')
    # restart rules: time-limit rule, no clean-stop rule
    i, j = t.index("  log_events:"), t.index("\nbackend:")
    t = t[:i] + LOG_EVENTS + t[j + len("\nbackend:"):]
    t = sub(t, "    exit_duration_in_mins: 690             # clean save + exit 30 min before the 12 h limit\n",
            "    exit_duration_in_mins: null            # no clean stop: 12 h limit -> killed, resubmitted, resumes from the rolling checkpoint\n")
    # NCCL: multi-node checkpoint save (smoke tests 20 / 21)
    t = sub(t, '    FLA_TENSOR_CACHE_SIZE: "64"\n',
            '    FLA_TENSOR_CACHE_SIZE: "64"\n'
            "    # Without these the first checkpoint save on several nodes crashes (NCCL Error 3 in\n"
            "    # gather_object: PXN refuses host buffers under the JUPITER default NCCL_NET_GDR_LEVEL=2).\n"
            "    # Smoke tests 20 / 21, LOG.md 2026-11-21. Keep only what test 21 confirms.\n"
            '    NCCL_P2P_PXN_LEVEL: "0"\n    NCCL_NET_GDR_LEVEL: SYS\n')
    # output on the project file system (checkpoints, tensorboard, wandb); logs, data index cache,
    # Megatron checkout and pyext stay under base (scratch)
    t = sub(t, "    base: ${oc.env:OPT_SCALE_BASE,/e/scratch/e-aif-2026sc04-211/users/slaing}\n",
            "    base: ${oc.env:OPT_SCALE_BASE,/e/scratch/e-aif-2026sc04-211/users/slaing}\n"
            "    # Where the 500M runs write their output folders (about 55 GB per checkpoint, about 450 GB\n"
            "    # per ladder). Project file system, not scratch. Override with OPT_SCALE_OUT.\n"
            f"    out_base: ${{oc.env:OPT_SCALE_OUT,{OUT}}}\n")
    t = sub(t, '  base_output_dir: "${backend.aux.base}/experiments/opt_scale/hyb500m_sweep/${job.name}"\n',
            '  base_output_dir: "${backend.aux.out_base}/experiments/opt_scale/hyb500m_sweep/${job.name}"\n')
    # model
    t = sub(t, "--hybrid-layer-pattern LELELE*ELELELE*ELELELE*ELELELE*E\n", "--hybrid-layer-pattern " + "LELELE*E" * BLOCKS + "\n")
    t = sub(t, "    # --- model: identical to smoke_test/06_hybrid100m_team_arch.yaml ---\n",
            f"    # --- model: the 100M block, {H} wide, {BLOCKS} blocks ({8 * BLOCKS} layers); about {ACTIVE / 1e6:.0f}M active parameters ---\n")
    t = sub(t, "    hidden_size: 640\n", f"    hidden_size: {H}\n")
    t = sub(t, "    ffn_hidden_size: 1920\n", f"    ffn_hidden_size: {3 * H}\n")
    t = sub(t, "    num_attention_heads: 10\n", f"    num_attention_heads: {H // 64}\n")
    t = sub(t, "    linear_num_key_heads: 10\n", f"    linear_num_key_heads: {H // 64}\n")
    t = sub(t, "    linear_num_value_heads: 20\n", f"    linear_num_value_heads: {H // 32}\n")
    t = sub(t, "    moe_ffn_hidden_size: 320\n", f"    moe_ffn_hidden_size: {H // 2}\n")
    t = sub(t, "    moe_shared_expert_intermediate_size: 320\n", f"    moe_shared_expert_intermediate_size: {H // 2}\n")
    # parallelism
    t = sub(t, "    moe_token_dispatcher_type: alltoall\n    expert_model_parallel_size: 1\n",
            "    # experts split over the 4 GPUs of a node (24 each), HybridEP dispatcher: fastest of\n"
            "    # smoke test 18 (about 25k tokens/s/GPU at 500M); the 8 nodes are data-parallel replicas\n"
            "    moe_token_dispatcher_type: flex\n    moe_flex_dispatcher_backend: hybridep\n    expert_model_parallel_size: 4\n")
    t = sub(t, "    micro_batch_size: 16         # with Liger (test 12: 91% GPU memory, 2.5x faster than 4)\n",
            "    micro_batch_size: 4          # smoke test 18 at 500M; 8 runs out of memory\n")
    t = sub(t, "    nodes: 1\n", f"    nodes: {NODES}\n")
    # data reader
    t = sub(t, "    seq_length: 4096\n",
            "    # In-order reader: a cooldown continues in the sample list where its branch checkpoint\n"
            "    # stopped, so it reads nothing the stable run had read before that point. (With 'cyclic'\n"
            "    # the order depends on train_iters and a cooldown rereads data: ../data_order_check.)\n"
            "    # 'single' does not wrap around on the validation data: cooldowns evaluate at half the\n"
            "    # interval of the stable run (see the stage block), which sizes their validation set generously.\n"
            "    dataloader_type: single\n    seq_length: 4096\n")
    # step counts
    t = sub(t, "    # stable: 6168 / 6168 (no cooldown); 1x: 1542 -> 1928; 2x: 3084 -> 3855; 4x: 6168 -> 7710.\n"
               "    branch256: 6168\n    end256: 6168\n",
            f"    # stable: {BR4} / {BR4} (no cooldown); 1x: {BR1} -> {END1}; 2x: {BR2} -> {END2}; 4x: {BR4} -> {END4}.\n"
            f"    branch256: {BR4}\n    end256: {BR4}\n")
    t = sub(t, "    # 100M model: 193 / 96 / 50 steps at batch 128 / 256 / 512.\n    warmup_tokens: 101061472\n",
            f"    # 500M model: {round(ACTIVE / (1024 * 4096))} steps at batch 1024.\n    warmup_tokens: {ACTIVE}\n")
    t = sub(t, "    eval_interval: \"${oc.eval:'240 * 256 // ${backend.aux.gbs}'}\"\n",
            f"    eval_interval: \"${{oc.eval:'{EVAL} * 256 // ${{backend.aux.gbs}}'}}\"   # every {EVAL * 256 * 4096 / 1e6:.0f}M tokens\n")
    t = sub(t, "      - \"${oc.eval:'round(1542 * 256 / ${backend.aux.gbs})'}\"\n      - \"${oc.eval:'round(3084 * 256 / ${backend.aux.gbs})'}\"\n",
            f"      - \"${{oc.eval:'round({BR1} * 256 / ${{backend.aux.gbs}})'}}\"\n      - \"${{oc.eval:'round({BR2} * 256 / ${{backend.aux.gbs}})'}}\"\n")
    t = sub(t, "    non_persistent_save_interval: \"${oc.eval:'round(514 * 256 / ${backend.aux.gbs})'}\"\n",
            f"    non_persistent_save_interval: \"${{oc.eval:'round({ROLL} * 256 / ${{backend.aux.gbs}})'}}\"\n")
    t = sub(t, "    time: \"12:00:00\"           # stable (JUPITER max = 12 h); others override\n",
            "    time: \"12:00:00\"           # stable: about 11-12 h at 8 nodes, so often 2 jobs; others override\n")
    assert "6168" not in t and "1542" not in t and "640" not in t.split("megatron:\n", 1)[1].split("# --- data")[0], opt
    return t, hk


def stages(opt, hk):
    """The stage block of the 100M grid file with the 500M step counts and time limits."""
    t = open(f"{root}/sweep100m/grid_{opt}.yaml").read()
    s = t[t.index("    # stage: stable + 3 cooldown branches"):]
    s = s.replace("hyb100m_rescore", "hyb500m_rescore")
    s = sub(s, 'job.base_output_dir: "\\\\${backend.aux.base}/experiments/opt_scale/hyb500m_rescore/',
            'job.base_output_dir: "\\\\${backend.aux.out_base}/experiments/opt_scale/hyb500m_rescore/')
    s = sub(s, "            backend.megatron.override_opt_param_scheduler: true\n            job.start_condition:\n              class_name: FileExistsCondition\n              # .metadata",
            "            backend.megatron.override_opt_param_scheduler: true\n"
            f"            backend.megatron.eval_interval: \"\\\\${{oc.eval:'{EVAL // 2} * 256 // \\\\${{backend.aux.gbs}}'}}\"   # half the stable interval (reader 'single')\n"
            "            job.start_condition:\n              class_name: FileExistsCondition\n              # .metadata")
    s = sub(s, '{stage: cooldown1x, backend.aux.branch256: 1542, backend.aux.end256: 1928, slurm.sbatch.time: "02:00:00"}',
            f'{{stage: cooldown1x, backend.aux.branch256: {BR1}, backend.aux.end256: {END1}, slurm.sbatch.time: "02:00:00"}}')
    s = sub(s, '{stage: cooldown2x, backend.aux.branch256: 3084, backend.aux.end256: 3855, slurm.sbatch.time: "03:00:00"}',
            f'{{stage: cooldown2x, backend.aux.branch256: {BR2}, backend.aux.end256: {END2}, slurm.sbatch.time: "03:30:00"}}')
    s = sub(s, '{stage: cooldown4x, backend.aux.branch256: 6168, backend.aux.end256: 7710, slurm.sbatch.time: "05:00:00"}',
            f'{{stage: cooldown4x, backend.aux.branch256: {BR4}, backend.aux.end256: {END4}, slurm.sbatch.time: "06:00:00"}}')
    for a, b, c, d in ((1542, 1928, BR1, END1), (3084, 3855, BR2, END2), (6168, 7710, BR4, END4)):
        s = sub(s, f"              backend.aux.branch256: {a}\n              backend.aux.end256: {b}\n",
                f"              backend.aux.branch256: {c}\n              backend.aux.end256: {d}\n")
    assert not re.search(r"\b(1542|1928|3084|3855|6168|7710)\b", s), opt
    return s


def header(opt):
    o, ns = TRIAL[opt], len(STAGES)
    hp = "beta1 = beta2" if opt == "adam" else "momentum"
    n = len(GBS) * len(o["lrs"])
    return "\n".join([
        "# @package _global_",
        "#",
        f"# sweep500m trial / {opt}: first ladders at about 500M active parameters. Two learning",
        f"# rates at one batch size. Purpose: check that the ladder works at this size on 8 nodes",
        "# (save, load, restart at the 12 h limit), measure its real cost, get the first results.",
        "#",
        f"#   model        : {H} wide, {BLOCKS} blocks ({8 * BLOCKS} layers), about {ACTIVE / 1e6:.0f}M active / about 5B total parameters",
        f"#   batch size   : {', '.join(map(str, GBS))} sequences of 4096 tokens",
        f"#   learning rate: {', '.join(o['lrs'])}",
        f"#   {hp:<13}: {o['val']}",
        f"#   budgets      : 1x / 2x / 4x = 20 / 40 / 80 tokens per active parameter = {END1 * 256 * 4096 / 1e9:.1f}B / {END2 * 256 * 4096 / 1e9:.1f}B / {END4 * 256 * 4096 / 1e9:.1f}B tokens",
        f"#   machine      : {NODES} nodes ({4 * NODES} GPUs) per job, experts split inside each node, HybridEP,",
        "#                  NCCL settings for the multi-node checkpoint save (see backend.env)",
        "#   data reader  : in order ('single'), so cooldowns do not reread data of the stable run",
        f"#   output       : {OUT}/experiments/opt_scale/hyb500m_sweep and hyb500m_rescore",
        "#                  (project file system; about 450 GB per ladder). Logs stay in $OPT_SCALE_BASE/logs.",
        "#   everything else as sweep100m (schedule, weight decay, clipping, validation, scoring)",
        f"# = {n} settings x {ns} jobs (stable, 3 cooldowns, 3 scoring jobs) = {n * ns} jobs, about {COST} GPU-h per",
        f"#   setting -> about {n * COST:,} GPU-h for the whole file. Stable run: about 11-12 h, often 2 jobs.",
        "#",
        "# Not exercised before this file: any 500M ladder; 8 nodes; the NCCL settings in a long run.",
        "# The first job of a new size builds the data index (20-30 min); jobs that start at the same",
        "# time wait for it.",
        "#",
        f"# Job index = lr_i x {ns} + stage_i",
        "#   stage_i: " + ", ".join(f"{i} {s}" for i, s in enumerate(STAGES)),
        "#   lr_i   : " + ", ".join(f"{i} {lr}" for i, lr in enumerate(o["lrs"])),
        "#",
        "# Check for every cooldown: the log line 'successfully loaded checkpoint ... at iteration N'",
        "# must show the step in ckpt_step.",
        "# Submit inside tmux (the monitor must keep running to start the cooldowns and scoring jobs):",
        f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/sweep500m/trial_{opt} --dry-run",
        f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/sweep500m/trial_{opt}",
        "# Generated by gen_sweep500m.py from ../sweep100m/grid_" + opt + ".yaml.",
        "",
        "",
    ])


def sweep(opt, hk):
    o = TRIAL[opt]
    s = "sweep:\n  type: product\n  groups:\n"
    s += "    # batch size\n    - type: list\n      configs:\n"
    s += "".join(f"        - {{backend.aux.gbs: {g}}}\n" for g in GBS)
    s += f"    # learning rate, {'beta1 = beta2' if opt == 'adam' else 'momentum'}\n    - type: list\n      configs:\n"
    s += "".join(f"        - {{backend.megatron.lr: {lr}, backend.aux.{hk}: {o['val']}}}\n" for lr in o["lrs"])
    return s + stages(opt, hk)


for opt in OPTS:
    b, hk = body(opt)
    open(f"{root}/sweep500m/trial_{opt}.yaml", "w").write(header(opt) + b + sweep(opt, hk))
print("written")
