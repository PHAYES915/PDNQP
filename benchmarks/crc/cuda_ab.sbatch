#!/bin/bash
#SBATCH --clusters=gpu
#SBATCH --partition=a100_nvlink
#SBATCH --qos=gpu-a100_nvlink-s
#SBATCH --account=ohinder
#SBATCH --job-name=pdnqp-cuda-ab-v1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=cuda-ab-%j.out

set -euo pipefail
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
        if [[ -r "$init" ]]; then source "$init"; break; fi
    done
fi
module purge
module load python/ondemand-jupyter-python3.11 cuda/12.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

baseline=$1
output="$PWD/results-$SLURM_JOB_ID"
mkdir "$output"
scratch=$(mktemp -d "${SLURM_SCRATCH:-/scratch/slurm-$SLURM_JOB_ID}/pdnqp-cuda-ab.XXXXXX")
sha256sum -c SHA256SUMS
if [[ ! -f reference.tgz ]]; then
    sha256sum "$baseline"/src/* > "$output/baseline-source.sha256"
fi
module list
nvidia-smi
nsys --version
srun --ntasks=1 --cpu-bind=cores python3 -u cuda_ab.py \
    "$baseline" "$PWD/tuned.tgz" "$output" "$scratch"
