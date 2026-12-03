#!/bin/bash
# Queue N back-to-back training jobs, each waiting for the previous one to end.
# Needed because LRZ jobs are capped at 2 days. Each job resumes from the last
# checkpoint, and any job that starts after training has finished exits at once.
#
# Usage (from the repo root):
#   bash lrz/submit_chain.sh 3                 # 3 jobs, small model
#   MODEL_SIZE=base bash lrz/submit_chain.sh 4  # 4 jobs, base model
#
# Uses `afterany`, not `afterok`: a job stopped by the 2-day limit ends as
# TIMEOUT, which `afterok` treats as a failure, so the chain would stop there.
set -euo pipefail

#
# Other settings (RUN_NAME, TOKENIZER, DATASET, SEED, INIT_FROM) are passed on to
# lrz/train.sbatch; see its header. RUN_NAME also names the jobs and log files.
# AFTER=<jobid> makes the first job wait for another job (e.g. the English stage).
#
#   RUN_NAME=deu-only-s0 TOKENIZER=tokenizers/eng_deu DATASET=data/deu_100M bash lrz/submit_chain.sh 1

N="${1:-3}"
export MODEL_SIZE="${MODEL_SIZE:-small}"
JOB_NAME="${RUN_NAME:-babylm-train}"

prev="${AFTER:-}"
for i in $(seq 1 "$N"); do
    if [ -z "$prev" ]; then
        jid=$(sbatch --parsable --export=ALL --job-name "$JOB_NAME" lrz/train.sbatch)
    else
        jid=$(sbatch --parsable --export=ALL --job-name "$JOB_NAME" --dependency "afterany:$prev" lrz/train.sbatch)
    fi
    echo "Job $i/$N: $jid${prev:+ (after $prev)}"
    prev="$jid"
done
echo "Check progress with:  squeue -u \$USER   and   tail -f lrz/logs/$JOB_NAME-<jobid>.out"
