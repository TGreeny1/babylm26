#!/bin/bash
# Short end-to-end test on one H100, with the paper's GPU settings
# (flash-attention 3, --bs 16, --max_seq_len 2048) but only 5000 examples.
# It also checks that --resume works, which the full run depends on.
# Submit from the repo root:   sbatch lrz/smoke.sbatch
#SBATCH --job-name babylm-smoke
#SBATCH --partition lrz-hgx-h100-94x4
#SBATCH --gres gpu:1
#SBATCH --cpus-per-task 16
#SBATCH --time 00:45:00
#SBATCH --output lrz/logs/%x-%j.out

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate babylm26
export TQDM_MININTERVAL=30          # keep the progress bar from flooding the log file

OUT="$HOME/babylm26-runs/smoke-$SLURM_JOB_ID"
COMMON=(--model_size small --max_examples 5000 --cpus "${SLURM_CPUS_PER_TASK:-16}"
        --eval_steps 100 --log_steps 10 --warmup_steps 50
        --save_babylm_checkpoints --output_path "$OUT")

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| bf16', torch.cuda.is_bf16_supported())"

echo "=== Part 1: one epoch, fresh start ==="
python -u train.py "${COMMON[@]}" --epochs 1

echo "=== Part 2: resume from the last checkpoint and run a second epoch ==="
python -u train.py "${COMMON[@]}" --epochs 2 --resume

echo "=== Checkpoints written ==="
ls "$OUT"
