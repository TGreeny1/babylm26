#!/bin/bash
# Full training run, matching the README's command for Qwenfant:
#   python train.py --tokenizer leukas/Qwenfant-0.1B --dataset leukas/Qwenfood \
#       --save_babylm_checkpoints --model_size small
# Safe to submit repeatedly: it resumes from the newest checkpoint in RUN_DIR,
# and exits straight away once the final checkpoint (chck_1000M) exists.
# Use lrz/submit_chain.sh to queue several back-to-back 2-day jobs.
#
# Submit from the repo root, e.g.:
#   sbatch lrz/train.sbatch                                  # small (0.1B)
#   sbatch --export=ALL,MODEL_SIZE=base lrz/train.sbatch      # base
#SBATCH --job-name babylm-train
#SBATCH --partition lrz-hgx-h100-94x4
#SBATCH --gres gpu:1
#SBATCH --cpus-per-task 16
#SBATCH --time 2-00:00:00
#SBATCH --output lrz/logs/%x-%j.out

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate babylm26
export TQDM_MININTERVAL=60

MODEL_SIZE="${MODEL_SIZE:-small}"
RUN_DIR="${RUN_DIR:-$HOME/babylm26-runs/qwenfant-$MODEL_SIZE}"

if [ -d "$RUN_DIR/chck_1000M" ]; then
    echo "Final checkpoint already exists in $RUN_DIR — training is finished, nothing to do."
    exit 0
fi

RESUME=()
if compgen -G "$RUN_DIR/*/train_state.json" > /dev/null; then
    RESUME=(--resume)
    echo "Found checkpoints in $RUN_DIR — resuming from the newest one."
fi

echo "Job $SLURM_JOB_ID on $(hostname): model_size=$MODEL_SIZE run_dir=$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

python -u train.py \
    --tokenizer leukas/Qwenfant-0.1B \
    --dataset leukas/Qwenfood \
    --model_size "$MODEL_SIZE" \
    --save_babylm_checkpoints \
    --output_path "$RUN_DIR" \
    --cpus "${SLURM_CPUS_PER_TASK:-16}" \
    ${RESUME[@]+"${RESUME[@]}"} \
    ${EXTRA_ARGS:-}
