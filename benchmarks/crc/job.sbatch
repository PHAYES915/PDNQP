#!/bin/bash
#SBATCH --job-name=pdnqp-cutest107-crc-outer-v1
#SBATCH --clusters=gpu
#SBATCH --partition=a100_nvlink
#SBATCH --constraint=a100&80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --time=00:01:00
#SBATCH --output=crc-%j.out

# The controller supplies the verified walltime and a durable allocation receipt.
set -euo pipefail
[[ $# -ge 2 && ${SLURM_RESTART_COUNT:-0} == 0 ]]
run=$1
python=$2
shift 2
[[ -f "$run/allocation.json" ]]
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
        if [[ -r "$init" ]]; then source "$init"; break; fi
    done
fi
module purge
if (( $# )); then module load "$@"; fi
module list 2>&1
export SLURM_EXPORT_ENV=ALL OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores "$python" -u benchmarks/crc/campaign.py run "$run"
