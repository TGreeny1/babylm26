#!/bin/bash
# Build the corpora and shared tokenizer for the German interference experiments.
# Run once from the repo root, after `hf auth login` with an account that has
# accepted the terms of BabyLM-community/babylm-deu and openlanguagedata/flores_plus:
#   bash lrz/prepare_german.sh
#
# Settings (environment variables):
#   BUDGET_M    million English-equivalent words per language (default 100)
#   DEU_SOURCE  German corpus (default BabyLM-community/babylm-deu;
#               alternative bbunzeck/babylm-german, 16.5M words, not gated)
#   ENG_SOURCE  English corpus (default BabyLM-community/BabyLM-2026-Strict)
#   VOCAB_SIZE  tokenizer vocabulary; 0 = the minimum sentencepiece accepts, as in the
#               original recipe (leukas/Qwenfant-0.1B has 3,191 tokens) (default 0)
#
# Output: data/eng_<B>M, data/deu_<B>M, tokenizers/eng_deu (+ .model/.vocab).
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate babylm26

BUDGET_M="${BUDGET_M:-100}"
DEU_SOURCE="${DEU_SOURCE:-BabyLM-community/babylm-deu}"
ENG_SOURCE="${ENG_SOURCE:-BabyLM-community/BabyLM-2026-Strict}"
VOCAB_SIZE="${VOCAB_SIZE:-0}"
CPUS="${CPUS:-8}"

ENG_DIR="data/eng_${BUDGET_M}M"
DEU_DIR="data/deu_${BUDGET_M}M"

# Corpora that are already built are skipped, so a rerun picks up where a failed one stopped
# (delete the folder to rebuild it).
for LANG_SRC in "eng:$ENG_SOURCE:$ENG_DIR" "deu:$DEU_SOURCE:$DEU_DIR"; do
    IFS=: read -r LANG SRC DIR <<< "$LANG_SRC"
    if [ -f "$DIR/dataset_dict.json" ]; then
        echo ">> $DIR exists, skipping"
    else
        python data.py --dataset mono --lang "$LANG" --source "$SRC" --budget_m "$BUDGET_M" --out_dir "$DIR" --cpus "$CPUS"
    fi
done

# One tokenizer for every model in the comparison, trained on equal samples of both languages.
python train_tokenizer.py \
    --dataset "$ENG_DIR" "$DEU_DIR" \
    --model_prefix tokenizers/eng_deu_spm \
    --vocab_size "$VOCAB_SIZE" \
    --max_texts 100000 \
    --hf_dir tokenizers/eng_deu

echo ">> Done: $ENG_DIR, $DEU_DIR and tokenizers/eng_deu. See lrz/README.md for the training commands."
