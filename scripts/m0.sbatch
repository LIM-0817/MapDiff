#!/usr/bin/env bash
#SBATCH --job-name=potts-m0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=m0-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
python compare_dd.py --device cuda --data data/cath42/processed \
    --out results/m0_seed42 --epochs 100 --batch 8 --seed 42 --workers 4 "$@"
