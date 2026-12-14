"""Generate ext8x_<opt>.yaml: the 8x budget (160 tokens per active parameter) for 16 settings of
the 100M grid, by continuing their finished stable runs instead of training from scratch.

Usage:  python3 gen_ext8x.py      (run in this folder; reads grid_<opt>.yaml, writes ext8x_<opt>.yaml
                                  from SETTINGS and ext8x_grid_<opt>.yaml from SETTINGS_GRID)

Per setting three jobs:
  stable8x    continues the stable run from its final checkpoint (step 6168 at batch 256) at the
              same constant learning rate to step 12336 (twice as many tokens). It has its own
              folder <setting>_stable8x; before the first start its ckpt/ gets a symbolic link to the
              original stable run's final checkpoint, so the original folder is only read, never
              written, and a resubmitted stable8x resumes from its own newer checkpoints.
  cooldown8x  linear cooldown from step 12336 to 15420 (the last 20 %), as the 1x-4x cooldowns.
  score8x     the cooldown's final checkpoint on the fixed validation set (25,600 sequences), as
              score1x-4x.
Differences to the 1x-4x ladders (on purpose):
  - data reader 'single' (in order) in stable8x and cooldown8x: the grid's cyclic reader rereads
    data in long runs (cost 0.003 at 4x, more at 8x). The 8x numbers therefore differ slightly in
    method from 1x-4x.
  - no clean stop at 11.5 h (exit_duration_in_mins off): the monitor does not resubmit after a
    clean stop (Megatron prints it to .out, the rule reads .err). A stable8x that hits the 12 h
    limit is killed, the "time_limit" rule resubmits it, and it resumes from its rolling
    checkpoint (at most ~40 min lost).
Weight decay stays 0.1 (as the grid) so 8x compares with 1x-4x.
"""
import re

BR, END = 12336, 15420   # steps at batch 256: 8x branch (= end of the extended stable) and end
SRC_STABLE = 6168        # final step of the existing stable runs at batch 256

# (batch, lr, beta / momentum), chosen 2026-11-22 from the 1x-4x fixed-set scores (0.95 grid via
# its cooldown evals, offset-corrected). Per optimizer: 3 lrs at batch 256 bracketing the best lr
# predicted for 8x (it drifts down with budget), the higher beta / momentum that is still closing
# its gap, batch 512 (gap to batch 256 halves per budget doubling), and for AdamW the current 4x
# best (batch 128, beta 0.975). Dropped: beta/momentum 0.8 (worse everywhere), batch 128 for the
# Muon family (falling behind), lr 8e-3 (best lr moves down). AdamW untied (0.9, 0.95) is not
# expressible from grid_adam.yaml (different name and flags) and is left out here.
SETTINGS = {
    "adam": [(256, "5.e-4", "0.95"), (256, "1.e-3", "0.95"), (256, "2.e-3", "0.95"),
             (256, "2.e-3", "0.975"), (512, "2.e-3", "0.9"), (128, "1.e-3", "0.975")],
    "muon": [(256, "1.e-3", "0.9"), (256, "2.e-3", "0.9"), (256, "4.e-3", "0.9"),
             (256, "2.e-3", "0.95"), (512, "4.e-3", "0.9")],
    "muown_classical": [(256, "1.e-3", "0.9"), (256, "2.e-3", "0.9"), (256, "4.e-3", "0.9"),
                        (256, "4.e-3", "0.95"), (512, "4.e-3", "0.9")],
}

# Second set, added 2026-11-23 -> ext8x_grid_<opt>.yaml. With SETTINGS it completes, per optimizer, a
# 3 batch sizes x 3 learning rates grid at 8x (lrs one factor-2 step below the 4x best at batch 128,
# around it at 256, one step above at 512, since the best lr falls with budget and rises with batch)
# plus a beta / momentum line (0.8 or 0.9 / best / 0.95 / 0.975) at batch 256. AdamW at beta 0.95
# (its 4x best at batch 256), Muon / Muown at momentum 0.9. Only settings not in SETTINGS.
SETTINGS_GRID = {
    "adam": [(128, "5.e-4", "0.95"), (128, "1.e-3", "0.95"), (128, "2.e-3", "0.95"),
             (512, "1.e-3", "0.95"), (512, "2.e-3", "0.95"), (512, "4.e-3", "0.95"),
             (256, "1.e-3", "0.9"), (256, "1.e-3", "0.975")],
    "muon": [(128, "1.e-3", "0.9"), (128, "2.e-3", "0.9"), (128, "4.e-3", "0.9"),
             (512, "2.e-3", "0.9"), (512, "8.e-3", "0.9"),
             (256, "2.e-3", "0.8"), (256, "2.e-3", "0.975")],
    "muown_classical": [(128, "1.e-3", "0.9"), (128, "2.e-3", "0.9"), (128, "4.e-3", "0.9"),
                        (512, "2.e-3", "0.9"), (512, "8.e-3", "0.9"),
                        (256, "4.e-3", "0.8"), (256, "4.e-3", "0.975")],
}

LOG_EVENTS = '''  # Restart rules as sweep250m (capped at 3 submissions per job). No clean-stop rule: the clean
  # stop is switched off here (see the header).
  log_events:
    - name: finished_training
      pattern: "[after training is done]"
      pattern_type: substring
      action: {class_name: FinishAction, reason: "Training finished"}
    - name: error
      pattern: "Exited with exit code 1"
      pattern_type: substring
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "exit code 1"}
    - name: time_limit
      pattern: "DUE TO TIME LIMIT"
      pattern_type: substring
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "time limit"}
    - name: bus_error
      pattern: "Unexpected bus error encountered in worker."
      pattern_type: substring
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "bus error"}
    - name: nan_loss
      pattern: "message='found NaN in local forward loss calculation"
      pattern_type: substring
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "NaN loss"}
    - name: connection_failure
      pattern: "Application launch failed: Communication connection failure"
      pattern_type: substring
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "connection failure"}
    - name: host_oom   # data-loader worker / process killed by the kernel OOM killer
      pattern: "DataLoader worker .* (is killed by signal|exited unexpectedly)|Signal 9 \\\\(SIGKILL\\\\)"
      pattern_type: regex
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "host OOM"}
    - name: segmentation_fault
      pattern: "Fatal Python error: Segmentation fault"
      pattern_type: substring
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "segfault"}
  state_events:
    - name: failed
      transition: ["RUNNING", "FAILED"]
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "job failed"}
    - name: cancelled
      transition: ["RUNNING", "CANCELLED"]
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "job cancelled"}
    - name: node_fail   # the grid had no rule for this: one 250M cooldown stayed dead after NODE_FAIL
      transition: ["RUNNING", "NODE_FAIL"]
      condition: {class_name: MaxAttemptsCondition, max_attempts: 3}
      action: {class_name: RestartAction, reason: "node failure"}

backend:'''


def rep(s, old, new, count=1):
    assert s.count(old) == count, (old[:80], s.count(old))
    return s.replace(old, new)


def make(opt, sets=None, out=None):
    sets = sets if sets is not None else SETTINGS[opt]
    out = out or f"ext8x_{opt}"
    src = open(f"grid_{opt}.yaml").read()
    hp = "beta" if opt == "adam" else "mom"
    name_tpl = re.search(r'\n  name: "(hyb100m_sweep_[^"]+_\$\{stage\})"', src)[1]
    orig_stable = name_tpl.replace("${stage}", "stable")
    n = len(sets)

    head = (
        "# @package _global_\n#\n"
        f"# sweep100m ext8x / {opt}: the 8x budget (160 tokens per active parameter, 16.2B tokens) for\n"
        f"# {n} settings of the grid, by continuing their finished stable runs. See gen_ext8x.py for the\n"
        "# design (own folders, symbolic link to the original checkpoint, in-order data reader,\n"
        "# no clean stop). Weight decay 0.1 as the grid.\n#\n"
        f"# Job index = setting_i x 3 + stage_i      ({n} settings x 3 = {3 * n} jobs)\n"
        "#   stage_i  : 0 stable8x (6168 -> 12336 at batch 256), 1 cooldown8x (12336 -> 15420), 2 score8x\n"
        "#   setting_i: " + ", ".join(f"{i} (batch {b}, lr {lr}, {hp} {v})" for i, (b, lr, v) in enumerate(sets)) + "\n"
        "# Cost: about 46 GPU-h per setting (stable 6168 more steps ~29 + cooldown ~17, at batch 256).\n"
        "# Reads (never writes) the grid's stable folders hyb100m_sweep/<setting>_stable/ckpt.\n#\n"
        "# Submit inside tmux (the monitor starts the cooldowns and scoring jobs):\n"
        f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/sweep100m/{out} --dry-run\n"
        f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/sweep100m/{out}\n"
        "# Generated by gen_ext8x.py from grid_" + opt + ".yaml.\n\n"
    )
    body = src[src.index("defaults:"):]

    # restart rules
    i, j = body.index("  log_events:"), body.index("\nbackend:")
    body = body[:i] + LOG_EVENTS + body[j + len("\nbackend:"):]
    body = rep(body, "/job: auto_restart   # monitor resubmits on time limit / crash (resumes from latest ckpt)",
               "/job: auto_restart   # monitor resubmits on time limit / crash (resumes from latest ckpt)")

    # aux: seed command (only stable8x sets it) and the original stable folder
    body = rep(body, "\n  launcher_script:",
               "\n"
               "    # The grid's stable run this setting continues (read only).\n"
               f"    src_ckpt: \"${{backend.aux.base}}/experiments/opt_scale/hyb100m_sweep/{orig_stable}/ckpt\"\n"
               f"    src_iter: \"${{oc.eval:'round({SRC_STABLE} * 256 / ${{backend.aux.gbs}})'}}\"\n"
               "    seed_cmd: \"\"       # stable8x: link the original final checkpoint into its own ckpt/ once\n"
               "\n  launcher_script:")
    body = rep(body, "    exit_duration_in_mins: 690             # clean save + exit 30 min before the 12 h limit\n",
               "    exit_duration_in_mins: null            # no clean stop (see the header); 12 h limit -> resubmit\n")
    body = rep(body, "  launcher_cmd: \"\\\n    mkdir -p ${job.base_output_dir} ;",
               "  launcher_cmd: \"\\\n    mkdir -p ${job.base_output_dir} ; ${backend.aux.seed_cmd}")
    body = re.sub(r'WANDB_TAGS: "jupiter,sweep,grid,', 'WANDB_TAGS: "jupiter,sweep,ext8x,', body)
    assert "ext8x," in body

    # sweep block
    i = body.index("sweep:\n")
    settings = "".join(
        f"        - {{backend.aux.gbs: {b}, backend.megatron.lr: {lr}, backend.aux.{hp}: {v}}}\n" for b, lr, v in sets)
    zf = "\\${oc.eval:'str(\\${backend.aux.src_iter}).zfill(7)'}"
    seed = ("mkdir -p \\${job.base_output_dir}/ckpt ; "
            "[ -e \\${job.base_output_dir}/ckpt/latest_checkpointed_iteration.txt ] || "
            f"{{ ln -sfn \\${{backend.aux.src_ckpt}}/iter_{zf} \\${{job.base_output_dir}}/ckpt/iter_{zf} && "
            "echo \\${backend.aux.src_iter} > \\${job.base_output_dir}/ckpt/latest_checkpointed_iteration.txt ; } ;")
    rescore_name = name_tpl.replace("hyb100m_sweep_", "hyb100m_rescore_").replace("${", "\\${")
    block = f'''sweep:
  type: product
  groups:
    # setting: batch size, learning rate, {hp}
    - type: list
      configs:
{settings}    # stage: extended stable run, 8x cooldown, scoring
    - type: list
      configs:
        # continues the grid's stable run (constant lr) from its final step to step {BR} (batch 256)
        - stage: stable8x
          backend.aux.branch256: {BR}
          backend.aux.end256: {BR}
          backend.aux.seed_cmd: "{seed}"
          backend.megatron.dataloader_type: single   # in order: no data reread (see the header)
          backend.megatron.override_opt_param_scheduler: true   # train_iters differs from the checkpoint
          backend.megatron.save_extra_steps: []
          job.start_condition:
            class_name: FileExistsCondition
            path: "\\${{backend.aux.src_ckpt}}/iter_{zf}/.metadata"
        - stage: cooldown8x
          backend.aux.branch256: {BR}
          backend.aux.end256: {END}
          backend.megatron.dataloader_type: single
          backend.megatron.save_extra_steps: []
          backend.megatron.non_persistent_save_interval: null   # restarts from its branch point
          backend.megatron.non_persistent_ckpt_type: null       # load exactly ckpt_step (see grid)
          backend.megatron.load: "\\${{sibling.stable8x.job.base_output_dir}}/ckpt"
          backend.megatron.ckpt_step: "\\${{backend.aux.start_iter}}"
          backend.megatron.override_opt_param_scheduler: true
          slurm.sbatch.time: "08:00:00"
          job.start_condition:
            class_name: FileExistsCondition
            path: "\\${{sibling.stable8x.job.base_output_dir}}/ckpt/iter_\\${{oc.eval:'str(\\${{backend.aux.start_iter}}).zfill(7)'}}/.metadata"
          # no cancel_condition: in the grid it marked 4 cooldowns 'cancelled' before they were ever
          # submitted (2026-11-20/21); without it a cooldown simply waits for its branch checkpoint
        # scoring only, as score1x-4x of the grid
        - stage: score8x
          backend.aux.branch256: {BR}
          backend.aux.end256: {END}
          backend.megatron.skip_train: true
          backend.megatron.dataloader_type: single
          backend.megatron.eval_iters: "\\${{oc.eval:'25600 // \\${{backend.aux.gbs}}'}}"
          backend.megatron.save_extra_steps: []
          backend.megatron.non_persistent_save_interval: null
          backend.megatron.non_persistent_ckpt_type: null
          backend.megatron.override_opt_param_scheduler: true
          backend.megatron.ckpt_step: "\\${{backend.megatron.train_iters}}"
          backend.megatron.load: "\\${{sibling.cooldown8x.job.base_output_dir}}/ckpt"
          slurm.sbatch.time: "01:00:00"
          job.name: "{rescore_name}"
          job.base_output_dir: "\\${{backend.aux.base}}/experiments/opt_scale/hyb100m_rescore/\\${{job.name}}"
          job.start_condition:
            class_name: FileExistsCondition
            path: "\\${{sibling.cooldown8x.job.base_output_dir}}/ckpt/iter_\\${{oc.eval:'str(\\${{backend.megatron.train_iters}}).zfill(7)'}}/.metadata"
'''
    # inside the sweep block, interpolations are escaped as \\${...} in the YAML file (resolved per
    # job, as in the grid files); the f-string above produced a single backslash
    block = block.replace("\\${", "\\\\${")
    body = body[:i] + block
    open(f"{out}.yaml", "w").write(head + body)
    print(f"{out}.yaml: {n} settings, {3 * n} jobs")


if __name__ == "__main__":
    for o in SETTINGS:
        make(o)
        make(o, SETTINGS_GRID[o], f"ext8x_grid_{o}")
