#!/bin/bash
#SBATCH --clusters=gpu
#SBATCH --partition=a100_nvlink
#SBATCH --qos=gpu-a100_nvlink-s
#SBATCH --constraint=80g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:32:00
#SBATCH --no-requeue
#SBATCH --output=outer-%j.out
set -euo pipefail
phase=${1:?expected experiment phase}
data=$(realpath "${2:?expected frozen data directory}")
if ! type module >/dev/null 2>&1; then source /etc/profile.d/lmod.sh; fi
module purge
module load python/ondemand-jupyter-python3.11 cuda/12.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "SETUP $phase $SLURM_JOB_ID $SLURMD_NODENAME $(date -Is)"
sha256sum --quiet -c SHA256SUMS
(cd "$data" && sha256sum --quiet -c "$OLDPWD/MODELS.sha256")
output="$PWD/results-$SLURM_JOB_ID"
mkdir "$output"
scratch=$(mktemp -d "${SLURM_SCRATCH:-/scratch/slurm-$SLURM_JOB_ID}/pdnqp-outer.XXXXXX")
module list
cmake --version | head -n 1
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
exec srun --ntasks=1 --cpu-bind=cores python3 -u benchmarks/crc/outer_ab.py "$phase" "$data" "$output" "$scratch"
