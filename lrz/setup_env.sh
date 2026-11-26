#!/bin/bash
# One-time environment setup on LRZ. Run on the LOGIN node from the repo root:
#   bash lrz/setup_env.sh
# Installs Miniconda in $HOME (if missing), creates the `babylm26` env with the
# README's pinned versions, and pre-downloads the dataset, tokenizer and the
# flash-attention 3 kernel into the Hugging Face cache so jobs don't have to.
set -euo pipefail

ENV_NAME=babylm26
CONDA_DIR="$HOME/miniconda3"

# 1. Miniconda (skip if already installed)
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    echo ">> Installing Miniconda into $CONDA_DIR"
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
    rm /tmp/miniconda.sh
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

# 2. The env (conda-forge avoids the Anaconda default-channel terms prompt)
if ! conda env list | grep -q "^$ENV_NAME "; then
    echo ">> Creating conda env $ENV_NAME"
    conda create -y -n "$ENV_NAME" --override-channels -c conda-forge python=3.12
fi
conda activate "$ENV_NAME"

# 3. Packages: same pins as on the Mac. On Linux, pip's torch wheel ships with CUDA.
#    `kernels` lets transformers fetch a prebuilt flash-attention 3 for the H100
#    (kernels-community/vllm-flash-attn3) instead of compiling flash-attn from source.
#    kernels is pinned to the range transformers 5.5.4 supports: from 0.13 on,
#    get_kernel() demands a version/revision that transformers doesn't pass.
python -m pip install --upgrade pip -q
python -m pip install "torch==2.10.*" "transformers==5.5.4" "trl==1.2.0" \
    datasets sentencepiece protobuf accelerate tqdm numpy "kernels>=0.12,<0.13" wandb

# 4. Pre-download into ~/.cache/huggingface (shared with the compute nodes via $HOME)
echo ">> Pre-downloading dataset, tokenizer and FA3 kernel"
python - <<'EOF'
from datasets import load_dataset
from transformers.models.deberta_v2.tokenization_deberta_v2 import DebertaV2Tokenizer
load_dataset("leukas/Qwenfood")
DebertaV2Tokenizer.from_pretrained("leukas/Qwenfant-0.1B")
try:
    from kernels import get_kernel
    get_kernel("kernels-community/vllm-flash-attn3")
    print("FA3 kernel cached")
except Exception as e:  # may need a GPU to pick the right build; the job will fetch it then
    print(f"FA3 kernel not pre-fetched ({e}); it will download on first use in a job")
EOF

python -c "import torch, transformers, trl; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| trl', trl.__version__)"
echo ">> Done. Next: sbatch lrz/smoke.sbatch"
