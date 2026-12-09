#!/usr/bin/env bash
# Per-time evaluation (src/eval_per_time.py) of trained checkpoints, 1 x GH200.
# Submit from the repo root, naming the runs to evaluate (kind:checkpoint_dir):
#   RUNS="dualedsr:outputs/checkpoints/dualedsr_mixing_6265950 dualhat:outputs/checkpoints/dualhat_mixing_6265951" \
#     sbatch -A <project>-gpu slurm/arrhenius/eval_per_time.sh
# Optional: MIXING_H5 (default the HR 64^3, 512-per-time file), N_PER_TIME (default 128), OUT.
#SBATCH -p gpu
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -J eval_per_time
#SBATCH -o slurm/logs/eval_per_time_%j.out
#SBATCH -e slurm/logs/eval_per_time_%j.err

set -eo pipefail  # no -u: Lmod module functions use unset variables
type ml >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
cd "$SLURM_SUBMIT_DIR"
if [ -n "${VIRTUAL_ENV:-}" ]; then deactivate 2>/dev/null || true; fi
module purge 2>/dev/null || true
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v -E '/venv|/software/sse2' | paste -sd: -)"
GPU_PY_MOD="$(cat venv-gpu/.module 2>/dev/null || true)"
if [ -z "$GPU_PY_MOD" ]; then
    GPU_PY_MOD="$(module -t avail 2>&1 | grep -E '^GPU/.*Python/3' | sort -V | tail -1 || true)"
fi
if [ -n "$GPU_PY_MOD" ]; then ml "$GPU_PY_MOD" && echo "Loaded $GPU_PY_MOD"; fi
source venv-gpu/bin/activate

if [ -z "${RUNS:-}" ]; then echo "set RUNS=\"kind:checkpoint_dir ...\"" >&2; exit 1; fi
RUN_ARGS=()
for r in $RUNS; do RUN_ARGS+=(--run "$r"); done

python -u src/eval_per_time.py \
    --h5 "${MIXING_H5:-data/jhtdb_mixing/mixing_density_hr64_cpv512.h5}" \
    --n_per_time "${N_PER_TIME:-128}" \
    --out "${OUT:-outputs/eval/per_time_${SLURM_JOB_ID}.csv}" \
    "${RUN_ARGS[@]}"
