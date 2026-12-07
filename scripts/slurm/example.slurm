#!/bin/bash
# The job script we used: all four diagnostics (plus the mismatched-reference
# control) for one open-source model on one GPU. Adjust the partition and the
# paths to your cluster.
#   sbatch --export=ALL,MODEL=qwen2.5-vl-7b scripts/slurm/example.slurm
#SBATCH --job-name=facs-bench
#SBATCH --partition=gpu-b300-288g-ellis
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=4-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
MODEL=${MODEL:-qwen2.5-vl-7b}

export FACS_BENCH_DATASET_ROOT=/path/to/datasets
export HF_HUB_CACHE=/path/to/huggingface/hub

python scripts/run_diagnosis.py --model "$MODEL" --mismatched --results-dir results
