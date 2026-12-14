#!/usr/bin/env bash
set -euo pipefail

root=${SPARSESPEC_REPRO_ROOT:-$HOME/.cache/adaptive-sparsespec}
checkout="$root/SparseSpec"
commit=5c9616c9af109ecec0fdf193221d3f5be6f05922
mkdir -p "$root"
export HF_HOME="$root/hf" TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=6
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 ENABLE_INTRA_NODE_COMM=1 CUDA_VISIBLE_DEVICES=0

if [[ ! -e $checkout ]]; then
    git clone https://github.com/sspec-project/SparseSpec.git "$checkout"
fi
cd "$checkout"
git checkout --detach "$commit"
git submodule update --init --recursive --jobs 6 3rdparty/flashinfer 3rdparty/raft

python3.12 -m venv --system-site-packages "$root/venv"
source "$root/venv/bin/activate"
python -m pip install --upgrade 'cmake>=3.30.4' ninja setuptools wheel
python -m pip install 'vllm==0.11.0' 'transformers<5' 'huggingface_hub<1' accelerate
python -m pip install -e eval/benchmarks/latex2sympy
python -m pip install -e . antlr4-python3-runtime==4.11.1 Pebble timeout-decorator
python -m pip install --no-build-isolation --editable 3rdparty/flashinfer
(cd 3rdparty/raft && ./build.sh libraft)
export INSTALL_PREFIX="$checkout/3rdparty/raft/cpp/build/install"
export LD_LIBRARY_PATH="$INSTALL_PREFIX/lib:${LD_LIBRARY_PATH:-}"

git diff --exit-code
git diff --cached --exit-code
git submodule foreach --recursive 'git diff --exit-code && git diff --cached --exit-code'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version
python -c 'import torch, vllm; from serve.run import run_inference; print(torch.__version__, torch.version.cuda, vllm.__version__)'
python -m pip freeze > "$root/environment.txt"
git rev-parse HEAD > "$root/upstream-commit.txt"
