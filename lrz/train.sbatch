#!/bin/bash
# Full training run, matching the README's command for Qwenfant:
#   python train.py --tokenizer leukas/Qwenfant-0.1B --dataset leukas/Qwenfood \
#       --save_babylm_checkpoints --model_size small
# Safe to submit repeatedly: it resumes from the newest checkpoint in RUN_DIR,
# and exits straight away once the final checkpoint (chck_1000M) exists.
# Use lrz/submit_chain.sh to queue several back-to-back 2-day jobs.
#
# Settings come from environment variables (defaults reproduce Qwenfant):
#   MODEL_SIZE  small | base | large                  (default small)
#   RUN_NAME    folder under ~/babylm26-runs          (default qwenfant-$MODEL_SIZE)
#   TOKENIZER   hub id or folder                      (default leukas/Qwenfant-0.1B)
#   DATASET     hub id or folder saved by data.py     (default leukas/Qwenfood)
#   SEED        random seed                           (default 0)
#   INIT_FROM   checkpoint to start from, weights only (e.g. the English stage's chck_1000M)
#   EXTRA_ARGS  any other train.py flags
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
RUN_NAME="${RUN_NAME:-qwenfant-$MODEL_SIZE}"
RUN_DIR="${RUN_DIR:-$HOME/babylm26-runs/$RUN_NAME}"
TOKENIZER="${TOKENIZER:-leukas/Qwenfant-0.1B}"
DATASET="${DATASET:-leukas/Qwenfood}"
SEED="${SEED:-0}"

if [ -d "$RUN_DIR/chck_1000M" ]; then
    echo "Final checkpoint already exists in $RUN_DIR — training is finished, nothing to do."
    exit 0
fi

RESUME=()
if compgen -G "$RUN_DIR/*/train_state.json" > /dev/null; then
    RESUME=(--resume)
    echo "Found checkpoints in $RUN_DIR — resuming from the newest one."
fi

INIT=()
if [ -n "${INIT_FROM:-}" ]; then
    if [ ! -f "$INIT_FROM/config.json" ]; then
        echo "INIT_FROM=$INIT_FROM has no config.json — is the first stage finished?"
        exit 1
    fi
    INIT=(--init_from "$INIT_FROM")
fi

echo "Job $SLURM_JOB_ID on $(hostname): model_size=$MODEL_SIZE run_dir=$RUN_DIR"
echo "tokenizer=$TOKENIZER dataset=$DATASET seed=$SEED init_from=${INIT_FROM:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv

python -u train.py \
    --tokenizer "$TOKENIZER" \
    --dataset "$DATASET" \
    --model_size "$MODEL_SIZE" \
    --seed "$SEED" \
    --save_babylm_checkpoints \
    --output_path "$RUN_DIR" \
    --cpus "${SLURM_CPUS_PER_TASK:-16}" \
    ${INIT[@]+"${INIT[@]}"} \
    ${RESUME[@]+"${RESUME[@]}"} \
    ${EXTRA_ARGS:-}
