#!/bin/bash
# Local (run_autoexp.py --local) variant of base.sbatch: no srun -- workstation steps (downloads; MN5 has no internet).
{sbatch_directives}

{env_exports}

echo "Launching job {job_name}"
bash -c '{launcher_cmd} {command}'
