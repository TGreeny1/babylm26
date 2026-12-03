# Running on the LRZ AI Systems

These steps train Qwenfant on LRZ H100s with the paper's settings. Run all commands from the repo root.

| File | What it does |
|---|---|
| `setup_env.sh` | One-time setup: Miniconda, the `babylm26` env, pre-downloads data, tokenizer and the flash-attention 3 kernel |
| `smoke.sbatch` | ~45 min test on one H100: 5000 examples, then a resume test |
| `train.sbatch` | The full run (README command). Resumes automatically; exits once finished |
| `submit_chain.sh` | Queues several `train.sbatch` jobs back to back, to get past the 2-day job limit |
| `logs/` | Slurm writes each job's output here (`<job-name>-<jobid>.out`); ignored by git |

## 1. Connect

Connect to eduVPN (unless you're on campus), then log in with your TUM ID:

```bash
ssh <tum-id>@login.ai.lrz.de -o ServerAliveInterval=30
```

## 2. Get the code onto LRZ

`origin` is Lukas's repo, so push the `local-run` branch to your own fork:

1. On GitHub, fork `Leukas/babylm26`.
2. On your Mac:
   ```bash
   git remote add fork https://github.com/<your-github-user>/babylm26.git
   git push -u fork local-run
   ```
3. On LRZ:
   ```bash
   git clone -b local-run https://github.com/<your-github-user>/babylm26.git ~/babylm26
   cd ~/babylm26
   ```

After later edits on the Mac, run `git push`, then `git pull` on LRZ.

## 3. Set up the environment (once, on the login node)

```bash
bash lrz/setup_env.sh
```

Flash-attention 3 is **not** compiled. The `kernels` package lets Transformers download a prebuilt FA3 for the H100 (`kernels-community/vllm-flash-attn3`) whenever `flash_attention_3` is requested but the `flash-attn` package isn't installed. No code change is needed; `--attn_impl` keeps its default.

## 4. Smoke test

```bash
sbatch lrz/smoke.sbatch
squeue -u $USER
tail -f lrz/logs/babylm-smoke-<jobid>.out
```

It's working if:
- The GPU line says `H100` and `bf16 True`.
- There is **no** warning about falling back from flash attention, and no out-of-memory error at `--bs 16 --max_seq_len 2048`.
- The loss falls, `eval/loss` lines appear, and Part 2 prints `Resuming from checkpoint`.
- The final `ls` shows `chck_...M` folders.

**Estimate the full run's length from this log.** The tqdm bar shows seconds per step (`s/step`). The full run's total step count appears in the first `Step x/<total>` line, or on its progress bar. Total time ≈ s/step × total steps. Each job gets up to 2 days, so the number of jobs to queue is total time ÷ ~45 h, rounded up.

## 5. Full run

```bash
bash lrz/submit_chain.sh 3          # e.g. 3 × 2-day jobs for the small model
```

Or submit a single job with `sbatch lrz/train.sbatch`. For other sizes, use `MODEL_SIZE=base bash lrz/submit_chain.sh 4`. Extra `train.py` flags go through `EXTRA_ARGS`, e.g. `EXTRA_ARGS="--wandb"`.

Checkpoints go to `~/babylm26-runs/qwenfant-<size>/chck_1M … chck_1000M`.

## German interference experiments

Two models with the same recipe and tokenizer: **German-only**, and **English→German** (an English model, continued on the same German data). See `CLAUDE.md` for the research question.

**1. Hugging Face access (once).** On huggingface.co, accept the terms of `BabyLM-community/babylm-deu` and `openlanguagedata/flores_plus`. Then on the login node:

```bash
hf auth login
```

**2. Data and tokenizer (once, login node, roughly 30–60 min).**

```bash
bash lrz/prepare_german.sh
```

This builds `data/eng_100M`, `data/deu_100M` (packed into 512-word chunks) and `tokenizers/eng_deu`, a BPE tokenizer trained on both languages at the minimum vocabulary size, like the original recipe (`VOCAB_SIZE=40000` for a larger one). Folders that already exist are skipped, so after a failure just run it again. If the login node kills it, run the script in an interactive CPU job instead. For Bunzeck et al.'s 16.5M-word corpus, use `DEU_SOURCE=bbunzeck/babylm-german BUDGET_M=16.5`.

The budget is 100M English-equivalent words (539M bytes of English; German gets 1.188730× as many bytes, its FLORES+ byte premium, now in `common.byte_premiums`). `babylm-deu` is smaller than that (569M bytes, 108M whitespace words, about 89M English-equivalent words), so the German set is the whole corpus, and the script warns that it is below the budget. The comparison isn't affected: both German runs see exactly this data.

**3. Training.** Each run takes about 15 h at 100M words × 10 epochs, so one 2-day job is enough; a second job in the chain is a spare.

German-only:

```bash
RUN_NAME=deu-only-s0 SEED=0 TOKENIZER=tokenizers/eng_deu DATASET=data/deu_100M bash lrz/submit_chain.sh 2
```

English stage (note the last job id it prints):

```bash
RUN_NAME=eng-s0 SEED=0 TOKENIZER=tokenizers/eng_deu DATASET=data/eng_100M bash lrz/submit_chain.sh 2
```

German stage, starting once the English stage's last job has ended (`AFTER`), from its final weights with a fresh optimizer and schedule:

```bash
AFTER=<last English job id> RUN_NAME=eng-deu-s0 SEED=0 TOKENIZER=tokenizers/eng_deu DATASET=data/deu_100M INIT_FROM=$HOME/babylm26-runs/eng-s0/chck_1000M bash lrz/submit_chain.sh 2
```

Repeat with `SEED=1`, `SEED=2` (and new `RUN_NAME`s) for more seeds. The German-only run and the German stage see the same data for the same number of steps, so their checkpoints `chck_1M` … `chck_1000M` line up at equal German exposure.

## Things to know

- **Losing progress on resume:** a job stopped by the time limit continues from the newest `chck_*` folder. Late in training these are 10% of the run apart, so up to ~10% of a job's work can be redone. Queue one spare job in the chain.
- **Storage:** your home folder holds 100 GB. Each BabyLM checkpoint stores the model plus optimizer state, and there are 28 of them: roughly 20–25 GB for `small`, several times that for `base`. Check with `du -sh ~/babylm26-runs/*`. Hugging Face caches go to `~/.cache/huggingface`.
- **Don't use the P100/V100 debug nodes** for this code. They don't support bf16 or flash-attention 3.
- **Evaluation is separate.** The paper's scores come from the BabyLM evaluation pipeline run on the `chck_*` checkpoints. That isn't part of this repo.
