# CLAUDE.md

Context for Claude Code sessions in this repo.

## What this repo is

This is the training code for Lukas Edman's BabyLM 2026 multilingual-track submission ("Qwenfant", Qwen3 architecture, eng/nld/zho). The upstream repo is `origin` = `Leukas/babylm26`. My fork is `fork` = `TGreeny1/babylm26`, and I work on branch `local-run`. Push to `fork`, never to `origin`.

The project (TUM NLP Praktikum, supervisor Lukas) reuses this recipe for my own research question. Group members cover Bulgarian and Kazakh separately; **my part is German only**. The work is combined later.

## Research question

Which German grammar does an English-first BabyLM find hard? Compare two models trained with the same recipe:

- **German-only**: trained only on German.
- **English→German**: trained on English first, then continued on the same German data.

The **interference** for a test is the gap between their learning curves on that test, measured at matched German exposure (x-axis = German words seen). Each curve gives three numbers: take-off checkpoint, slope, and final accuracy. Positive = English hurt.

The full plan is the doc "BabyLM L2 German: Plan & Eval Matrix" (https://claude.ai/artifact/TavbLarFBiKWVUykL2CY5K). Read it with the Claude Docs connector before planning work; it holds the current checklist and the open questions for Lukas.

## Evaluation suite (German)

Lukas pointed to Bunzeck, Duran & Zarrieß, CoNLL 2025 (https://aclanthology.org/2025.conll-1.12/). The evaluation follows it:

- **Word level**: lexical decision, surprisal and anti-surprisal on real vs made-up words. Data: `bbunzeck/lexical-decision-german` (2,776 rows; fields `lexeme`, `wug`, `*_ctx`, `*_random_ctx`).
- **Syntax**: CLAMS German, 7 subject–verb agreement files in `aaronmueller/clams/de_evalset`, plus MultiBLiMP `deu` (2,298 pairs, number and person only).
- **Semantics**: XCOMPS German. Small models score at chance here.
- **Functional**: HellaSwag/WinoGrande/XStoryCloze MuBench German versions.
- **Optional**: a small handmade verb-final/V2 minimal-pair set, pending Lukas's OK. No existing German benchmark tests word order, case, adjective endings or gender.

Score with minicons (sum log-prob; the correct sentence should score higher) at every checkpoint, and report every section separately (each CLAMS file, each MultiBLiMP phenomenon), never one average.

The official pipeline is `babylm-org/babylm-eval` (separate repo, not part of this one). It only wires eng/nld/zho, but `multilingual/scripts/zeroshot_model.sh` just runs the task group `zeroshot_<lang>`, so adding `tasks/zeroshot_babybabellm/zeroshot_deu.yaml` (multiblimp_deu, hellaswag_de_mubench, winogrande_de_mubench, xstorycloze_de_mubench, xcomps_de) is enough. The lexical-decision and CLAMS tests need our own script.

## Code map

- `train.py`: training loop (Qwen3ForCausalLM, Muon + AdamW via `optimizer.py`, sequence packing, BabyLM checkpoint schedule). Tokenizer loads as `DebertaV2Tokenizer` from a sentencepiece model.
- `data.py`: builds datasets with byte budgets per language and FLORES test splits. Only eng/nld/zho builders exist.
- `common.py`: byte premiums (eng/nld/zho only), byte budgets, text packing.
- `train_tokenizer.py`: sentencepiece BPE tokenizer.
- `summarize_translate.py`: LLM preprocessing used in the original paper. Not needed for my project.
- `lrz/`: LRZ AI Systems scripts (setup, smoke test, chained 2-day jobs). See `lrz/README.md`.

## Gotchas

- `--resume` restores the optimizer, scheduler, step count and RNG state. It **cannot** start the German stage of English→German. That needs a weights-only `--init_from <checkpoint>` flag (not written yet).
- `--save_babylm_checkpoints` names checkpoints `chck_1M` … `chck_1000M` by fractions of total steps. The names assume 100M words × 10 epochs, so for other data sizes they are not word counts.
- Both compared models must share one tokenizer, trained on English + German together.
- Subword models score lower than character models on the word-level tests. That is tokenization, not interference.
- `BabyLM-community/babylm-*` datasets are gated: accept the terms on Hugging Face before LRZ jobs can download them.
- Locally on the Mac, run with `--attn_impl sdpa` (flash-attention 3 is for H100s) and `--max_examples` for quick tests. On LRZ the default `flash_attention_3` loads through the `kernels` package.
- LRZ home quota is 100 GB, and each small run's checkpoints take 20–25 GB.

## Working conventions

- Don't commit or push unless I ask. When asked, push to `fork`.
- Explain research and design choices in plain terms. I'm learning the methodology as I go.
