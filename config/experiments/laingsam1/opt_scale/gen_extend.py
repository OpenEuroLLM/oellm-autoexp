"""Generate the 2026-11-23 extensions of the 250M and 500M sweeps from their existing config files.

Usage:  python3 gen_extend.py        (run in opt_scale/; reads sweep250m/grid_<opt>.yaml and
                                      sweep500m/trial_<opt>.yaml, never changes them)
Writes
  sweep250m/more_<opt>.yaml    new 1x / 2x / 4x ladders: batch 1024, and one more learning rate at
                               beta / momentum 0.95 (the best 2x / 4x points sat at the edge of its 2 lrs)
  sweep250m/ext8x_<opt>.yaml   the 8x budget (160 tokens per parameter) for the best settings, by
                               continuing their finished stable runs (as sweep100m/gen_ext8x.py)
  sweep500m/grid_<opt>.yaml    new 1x / 2x / 4x ladders: batch 512, and the learning rates that
                               bracket the two tried at batch 1024

Differences to the files they are made from:
  - output goes to scratch (the project file system is at 19.1 of 20 TB); OPT_SCALE_OUT overrides.
    The 8x runs only read the old stable checkpoints on project, through a symbolic link.
  - no cooldown cancel_condition (it cancelled cooldowns before they were submitted, STATUS B1)
The restart rules (incl. NODE_FAIL) and "no clean stop" are already in the source files.
"""
import re

SCRATCH = "/e/scratch/e-aif-2026sc04-211/users/slaing"
PROJECT = "/e/project1/e-aif-2026sc04-211/users/slaing"
OPTS = ["adam", "muon", "muown_classical"]
# 0.975 (added on Sam's reading of the 250M grids: 0.95, the highest value run, is best at 2x / 4x for AdamW and
# Muown): 2 lrs at batch 256 and 512, the best lr and one step lower (a higher beta / momentum pairs with a lower lr)
MU = [(1024, "2.e-3", "0.9"), (1024, "4.e-3", "0.9"), (1024, "8.e-3", "0.9"), (256, "1.e-3", "0.95"), (512, "1.e-3", "0.95"),
      (256, "1.e-3", "0.975"), (256, "2.e-3", "0.975"), (512, "1.e-3", "0.975"), (512, "2.e-3", "0.975")]
MORE250 = {
    "adam": [(1024, "1.e-3", "0.9"), (1024, "2.e-3", "0.9"), (1024, "4.e-3", "0.9"), (256, "5.e-4", "0.95"), (512, "5.e-4", "0.95"),
             (256, "5.e-4", "0.975"), (256, "1.e-3", "0.975"), (512, "5.e-4", "0.975"), (512, "1.e-3", "0.975")],
    "muon": MU, "muown_classical": MU,
}
# best at 4x per optimizer (first entry) + the neighbours that are likely best at 8x (the best lr falls with budget)
EXT250 = {
    "adam": [(256, "1.e-3", "0.95"), (256, "1.e-3", "0.9"), (256, "5.e-4", "0.9")],
    "muon": [(256, "2.e-3", "0.9"), (512, "2.e-3", "0.9"), (256, "1.e-3", "0.9")],
    "muown_classical": [(256, "2.e-3", "0.95"), (256, "2.e-3", "0.9")],
}
# 500M, small grid at batch 1024 (2026-11-23): close the lr direction at 0.9 (AdamW's 4x best is its lower lr,
# everything else sits at the higher one) and add the 0.95 row at each optimizer's best lr(s).
GRID500 = {
    "adam": [(1024, "5.e-4", "0.9"), (1024, "4.e-3", "0.9"), (1024, "1.e-3", "0.95"), (1024, "2.e-3", "0.95")],
    "muon": [(1024, "8.e-3", "0.9"), (1024, "4.e-3", "0.95")],
    "muown_classical": [(1024, "8.e-3", "0.9"), (1024, "4.e-3", "0.95")],
}
# 500M, second part of the batch-1024 grid for Muon / Muown (2026-11-23 late): makes the three optimizers symmetric.
# With GRID500 every optimizer then has 4 lrs at 0.9 (factor 2, Muon / Muown shifted up by 2x) and 2 lrs at 0.95.
GRID500B = {
    "adam": [],
    "muon": [(1024, "1.e-3", "0.9"), (1024, "2.e-3", "0.95")],
    "muown_classical": [(1024, "1.e-3", "0.9"), (1024, "2.e-3", "0.95")],
}
# 500M, batch 2048 ablation: the best lr at batch 1024 and one step higher (the best lr rises with batch size)
BS2048_500 = {
    "adam": [(2048, "2.e-3", "0.9"), (2048, "4.e-3", "0.9")],
    "muon": [(2048, "4.e-3", "0.9"), (2048, "8.e-3", "0.9")],
    "muown_classical": [(2048, "4.e-3", "0.9"), (2048, "8.e-3", "0.9")],
}
# 500M, batch 512: 3 lrs per optimizer, one step lower than at batch 1024 (the best lr falls with batch size)
BS512_500 = {
    "adam": [(512, "5.e-4", "0.9"), (512, "1.e-3", "0.9"), (512, "2.e-3", "0.9")],
    "muon": [(512, "1.e-3", "0.9"), (512, "2.e-3", "0.9"), (512, "4.e-3", "0.9")],
    "muown_classical": [(512, "1.e-3", "0.9"), (512, "2.e-3", "0.9"), (512, "4.e-3", "0.9")],
}
# 500M 8x: the existing batch-1024 settings that are best (or within 0.002 of it) at 4x
EXT500 = {
    "adam": [(1024, "1.e-3", "0.9")],
    "muon": [(1024, "4.e-3", "0.9"), (1024, "2.e-3", "0.9")],
    "muown_classical": [(1024, "4.e-3", "0.9")],
}
CANCEL = ('            job.cancel_condition:\n              class_name: LogPatternCondition\n'
          '              log_path: "\\\\${sibling.stable.job.log_path_current}"\n'
          '              pattern: "FATAL ERROR|OutOfMemoryError"\n')


def sub(t, a, b, n=1):
    assert t.count(a) == n, (a[:70], t.count(a), n)
    return t.replace(a, b)


def parts(src):
    t = open(src).read()
    body = t[t.index("defaults:\n"):t.index("sweep:\n")]
    stages = t[t.index("    # stage: stable + 3 cooldown branches"):]
    body = sub(body, f"    out_base: ${{oc.env:OPT_SCALE_OUT,{PROJECT}}}\n",
               "    # 2026-11-23: scratch, not project (project is full). Copy what should outlive the 90-day purge.\n"
               f"    out_base: ${{oc.env:OPT_SCALE_OUT,{SCRATCH}}}\n")
    return body, stages


def settings_block(opt, sets):
    hk = "beta" if opt == "adam" else "mom"
    s = "sweep:\n  type: product\n  groups:\n"
    s += f"    # setting: batch size, learning rate, {'beta1 = beta2' if opt == 'adam' else 'momentum'}\n    - type: list\n      configs:\n"
    return s + "".join(f"        - {{backend.aux.gbs: {b}, backend.megatron.lr: {lr}, backend.aux.{hk}: {v}}}\n" for b, lr, v in sets)


def listing(opt, sets, per):
    hp = "beta" if opt == "adam" else "momentum"
    return "".join(f"#   setting {i}: batch {b}, lr {lr}, {hp} {v}   (jobs {i * per}-{i * per + per - 1})\n" for i, (b, lr, v) in enumerate(sets))


# Second part of the 8x sets (2026-11-23 late): the same number of 8x settings for every optimizer.
# 500M: 2 lrs each (EXT500 had 1 / 2 / 1). 250M: 3 each (EXT250 had 3 / 3 / 2).
EXT500B = {"adam": [(1024, "2.e-3", "0.9")], "muon": [], "muown_classical": [(1024, "2.e-3", "0.9")]}
EXT250B = {"adam": [], "muon": [], "muown_classical": [(256, "1.e-3", "0.9")]}


def ladders(size, src, out, sets_by_opt, what, tag_old, tag_new, cost, score_gbs=None):
    for opt in OPTS:
        if not sets_by_opt.get(opt):
            continue
        body, stages = parts(src.format(opt=opt))
        body = sub(body, f'WANDB_TAGS: "jupiter,{tag_old},', f'WANDB_TAGS: "jupiter,{tag_new},')
        stages = sub(stages, CANCEL, "            # no cancel_condition (it cancelled cooldowns before they were submitted)\n")
        if score_gbs:   # 25,600 is not a multiple of the training batch: score at a batch size that divides it
            stages = sub(stages, "            backend.megatron.eval_iters: \"\\\\${oc.eval:'25600 // \\\\${backend.aux.gbs}'}\"\n",
                         f"            backend.megatron.eval_iters: {25600 // score_gbs}   # x {score_gbs} = 25,600 sequences, the fixed set\n"
                         f"            backend.megatron.global_batch_size: {score_gbs}   # scoring only: 25,600 is not a multiple of the training batch\n")
        sets = sets_by_opt[opt]
        name = out.format(opt=opt)
        head = ("# @package _global_\n#\n"
                f"# {name} : {what}\n"
                f"# One WSD ladder per setting (stable, cooldown 1x / 2x / 4x, 3 fixed-set scores), everything else as\n"
                f"# {src.format(opt=opt)}. Output on scratch. {len(sets)} settings x 7 jobs = {7 * len(sets)} jobs, about {cost} GPU-h per setting.\n#\n"
                "# Job index = setting_i x 7 + stage_i   (0 stable, 1-3 cooldown 1x/2x/4x, 4-6 score 1x/2x/4x)\n"
                + listing(opt, sets, 7) +
                "#\n# Submit inside tmux (the monitor starts the cooldowns and scoring jobs):\n"
                f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/{name[:-5]} --dry-run\n"
                f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/{name[:-5]}\n"
                "# Generated by gen_extend.py.\n\n")
        open(name, "w").write(head + body + settings_block(opt, sets) + stages)
        print(f"{name}: {len(sets)} settings, {7 * len(sets)} jobs")


def ext8x(size, src, out, sets_by_opt, br4, end4, evalint, tag_old):
    BR, END = 2 * br4, 2 * end4
    for opt in OPTS:
        if not sets_by_opt.get(opt):
            continue
        body, _ = parts(src.format(opt=opt))
        hk = "beta" if opt == "adam" else "mom"
        name_tpl = re.search(r'\n  name: "(hyb%dm_sweep_[^"]+_\$\{stage\})"' % size, body)[1]
        orig_stable = name_tpl.replace("${stage}", "stable")
        body = sub(body, f'WANDB_TAGS: "jupiter,{tag_old},', f'WANDB_TAGS: "jupiter,sweep{size}m,ext8x,')
        body = sub(body, "\n  launcher_script:",
                   "\n"
                   "    # The grid's stable run this setting continues (on project; read only).\n"
                   f"    src_ckpt: \"${{oc.env:OPT_SCALE_SRC,{PROJECT}}}/experiments/opt_scale/hyb{size}m_sweep/{orig_stable}/ckpt\"\n"
                   f"    src_iter: \"${{oc.eval:'round({br4} * 256 / ${{backend.aux.gbs}})'}}\"\n"
                   "    seed_cmd: \"\"       # stable8x: link the original final checkpoint into its own ckpt/ once\n"
                   "\n  launcher_script:")
        body = sub(body, "  launcher_cmd: \"\\\n    mkdir -p ${job.base_output_dir} ;",
                   "  launcher_cmd: \"\\\n    mkdir -p ${job.base_output_dir} ; ${backend.aux.seed_cmd}")
        zf = "\\${oc.eval:'str(\\${backend.aux.src_iter}).zfill(7)'}"
        seed = ("mkdir -p \\${job.base_output_dir}/ckpt ; "
                "[ -e \\${job.base_output_dir}/ckpt/latest_checkpointed_iteration.txt ] || "
                f"{{ ln -sfn \\${{backend.aux.src_ckpt}}/iter_{zf} \\${{job.base_output_dir}}/ckpt/iter_{zf} && "
                "echo \\${backend.aux.src_iter} > \\${job.base_output_dir}/ckpt/latest_checkpointed_iteration.txt ; } ;")
        rescore_name = name_tpl.replace(f"hyb{size}m_sweep_", f"hyb{size}m_rescore_").replace("${", "\\${")
        sets = sets_by_opt[opt]
        block = f'''    # stage: extended stable run, 8x cooldown, scoring
    - type: list
      configs:
        # continues the grid's stable run (constant lr) from its final step ({br4} at batch 256) to step {BR}
        - stage: stable8x
          backend.aux.branch256: {BR}
          backend.aux.end256: {BR}
          backend.aux.seed_cmd: "{seed}"
          backend.megatron.override_opt_param_scheduler: true   # train_iters differs from the checkpoint
          backend.megatron.save_extra_steps: []
          job.start_condition:
            class_name: FileExistsCondition
            path: "\\${{backend.aux.src_ckpt}}/iter_{zf}/.metadata"
        - stage: cooldown8x
          backend.aux.branch256: {BR}
          backend.aux.end256: {END}
          backend.megatron.save_extra_steps: []
          backend.megatron.non_persistent_save_interval: null   # restarts from its branch point
          backend.megatron.non_persistent_ckpt_type: null       # load exactly ckpt_step
          backend.megatron.load: "\\${{sibling.stable8x.job.base_output_dir}}/ckpt"
          backend.megatron.ckpt_step: "\\${{backend.aux.start_iter}}"
          backend.megatron.override_opt_param_scheduler: true
          backend.megatron.eval_interval: "\\${{oc.eval:'{evalint // 2} * 256 // \\${{backend.aux.gbs}}'}}"   # half the stable interval (reader 'single')
          slurm.sbatch.time: "08:00:00"
          job.start_condition:
            class_name: FileExistsCondition
            path: "\\${{sibling.stable8x.job.base_output_dir}}/ckpt/iter_\\${{oc.eval:'str(\\${{backend.aux.start_iter}}).zfill(7)'}}/.metadata"
        # scoring only, as score1x-4x of the grid
        - stage: score8x
          backend.aux.branch256: {BR}
          backend.aux.end256: {END}
          backend.megatron.skip_train: true
          backend.megatron.eval_iters: "\\${{oc.eval:'25600 // \\${{backend.aux.gbs}}'}}"
          backend.megatron.save_extra_steps: []
          backend.megatron.non_persistent_save_interval: null
          backend.megatron.non_persistent_ckpt_type: null
          backend.megatron.override_opt_param_scheduler: true
          backend.megatron.ckpt_step: "\\${{backend.megatron.train_iters}}"
          backend.megatron.load: "\\${{sibling.cooldown8x.job.base_output_dir}}/ckpt"
          slurm.sbatch.time: "01:00:00"
          job.name: "{rescore_name}"
          job.base_output_dir: "\\${{backend.aux.out_base}}/experiments/opt_scale/hyb{size}m_rescore/\\${{job.name}}"
          job.start_condition:
            class_name: FileExistsCondition
            path: "\\${{sibling.cooldown8x.job.base_output_dir}}/ckpt/iter_\\${{oc.eval:'str(\\${{backend.megatron.train_iters}}).zfill(7)'}}/.metadata"
'''.replace("\\${", "\\\\${")   # inside the sweep block interpolations are escaped as \\${...} in the YAML file
        name = out.format(opt=opt)
        head = ("# @package _global_\n#\n"
                f"# {name} : the 8x budget (160 tokens per active parameter) at {size}M for {len(sets)} settings,\n"
                f"# by continuing their finished stable runs from the 4x point (step {br4} at batch 256) to step {BR},\n"
                f"# then a linear cooldown to step {END} and a fixed-set score. Same design as sweep100m/gen_ext8x.py:\n"
                "# own folders (on scratch), a symbolic link to the original final checkpoint (on project, read only).\n"
                f"# {len(sets)} settings x 3 jobs = {3 * len(sets)} jobs.\n#\n"
                "# Job index = setting_i x 3 + stage_i   (0 stable8x, 1 cooldown8x, 2 score8x)\n"
                + listing(opt, sets, 3) +
                "#\n# Check: stable8x 'successfully loaded checkpoint ... at iteration' = the 4x step, lr unchanged.\n"
                "# Submit inside tmux (the monitor starts the cooldowns and scoring jobs):\n"
                f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/{name[:-5]} --dry-run\n"
                f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/{name[:-5]}\n"
                "# Generated by gen_extend.py.\n\n")
        open(name, "w").write(head + body + settings_block(opt, sets) + block)
        print(f"{name}: {len(sets)} settings, {3 * len(sets)} jobs")


if __name__ == "__main__":
    ladders(250, "sweep250m/grid_{opt}.yaml", "sweep250m/more_{opt}.yaml", MORE250,
            "250M, batch 1024 (3 lrs), one more lr at beta / momentum 0.95, and 0.975 at 2 lrs (batch 256, 512)", "sweep250m,grid", "sweep250m,more", "150-185")
    ext8x(250, "sweep250m/grid_{opt}.yaml", "sweep250m/ext8x_{opt}.yaml", EXT250, 15008, 18752, 536, "sweep250m,grid")
    ladders(500, "sweep500m/trial_{opt}.yaml", "sweep500m/grid_{opt}.yaml", GRID500,
            "500M, batch 1024: the lrs that close the grid at beta / momentum 0.9, and the 0.95 row at the best lr(s)", "sweep500m,trial", "sweep500m,grid", "535")
    ladders(500, "sweep500m/trial_{opt}.yaml", "sweep500m/grid2_{opt}.yaml", GRID500B,
            "500M, batch 1024: the lower lr at momentum 0.9 and a second lr at 0.95, so Muon / Muown match AdamW's grid", "sweep500m,trial", "sweep500m,grid", "535")
    ladders(500, "sweep500m/trial_{opt}.yaml", "sweep500m/bs2048_{opt}.yaml", BS2048_500,
            "500M, batch 2048 ablation (2 lrs); scored at batch 1024 so the fixed set is the same 25,600 sequences", "sweep500m,trial", "sweep500m,bs2048", "535", score_gbs=1024)
    ladders(500, "sweep500m/trial_{opt}.yaml", "sweep500m/bs512_{opt}.yaml", BS512_500,
            "500M, batch 512 (3 lrs at beta / momentum 0.9): a second batch size below 1024", "sweep500m,trial", "sweep500m,bs512", "535")
    ext8x(500, "sweep500m/trial_{opt}.yaml", "sweep500m/ext8x_{opt}.yaml", EXT500, 29648, 37056, 1056, "sweep500m,trial")
    ext8x(500, "sweep500m/trial_{opt}.yaml", "sweep500m/ext8xb_{opt}.yaml", EXT500B, 29648, 37056, 1056, "sweep500m,trial")
    ext8x(250, "sweep250m/grid_{opt}.yaml", "sweep250m/ext8xb_{opt}.yaml", EXT250B, 15008, 18752, 536, "sweep250m,grid")
