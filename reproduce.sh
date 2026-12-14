#!/usr/bin/env bash
# Offline by default. GPU modes build SparseSpec on the host.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-replay}
case "$mode" in
  replay|gsm8k|throughput|all) ;;
  *) echo "Usage: bash reproduce.sh [replay|gsm8k|throughput|all]" >&2; exit 2 ;;
esac
mkdir -p runs
out=$(mktemp -d "$PWD/runs/$mode.XXXXXXXX")
echo "Writing to $out"
unset PYTHONOPTIMIZE
if [[ $mode == replay ]]; then
    exec python3 sxm/report.py replay "$out"
fi

nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=/usr/local/cuda/bin:$PATH LIBRARY_PATH=/usr/local/cuda/lib64/stubs
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
export SPARSESPEC_REPRO_ROOT=${SPARSESPEC_REPRO_ROOT:-$HOME/.cache/adaptive-sparsespec}
export HF_HUB_ENABLE_HF_TRANSFER=0 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
root=$SPARSESPEC_REPRO_ROOT
upstream=$root/SparseSpec
if [[ ! -f "$root/upstream-commit.txt" ]]; then
    bash sxm/upstream_sxm.sh 2>&1 | tee "$out/setup.log"
fi
[[ $(git -C "$upstream" rev-parse HEAD) == 5c9616c9af109ecec0fdf193221d3f5be6f05922 ]] || {
    echo "Wrong upstream revision. Set SPARSESPEC_REPRO_ROOT to a fresh directory." >&2
    exit 1
}
source "$root/venv/bin/activate"
export HF_HOME="$root/hf" HF_HUB_CACHE="$root/hf/hub" INSTALL_PREFIX="$upstream/3rdparty/raft/cpp/build/install"
export LD_LIBRARY_PATH="$INSTALL_PREFIX/lib:/usr/local/cuda/lib64"
python -m pip install transformers==4.57.6 tokenizers==0.22.2 huggingface_hub==0.36.2
python -m pip freeze > "$out/environment.txt"
# SparseSpec parses model size from the final path component.
# Keep the pinned snapshot and give it a run-local model name.
model="$out/Qwen3-1.7B"
python - "$model" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
snapshot = snapshot_download("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
Path(sys.argv[1]).symlink_to(Path(snapshot).resolve(), target_is_directory=True)
PY
if [[ $mode == gsm8k || $mode == all ]]; then
    python sxm/paired_ablations.py math --model "$model" --upstream "$upstream" --output "$out/baselines"
    python sxm/gsm8k.py "$upstream" "$out/adaptive" "$out/baselines/measurements.jsonl" "$model"
    python sxm/report.py gsm8k "$out"
fi
if [[ $mode == throughput || $mode == all ]]; then
    common=(--model "$model" --upstream "$upstream" --fit data/request_fit.json)
    python sxm/request_benchmark.py "${common[@]}" --output "$out/shared" --round --router data/figure5_fit.json
    python sxm/request_benchmark.py "${common[@]}" --output "$out/requests" --spread --arms request request-on
    python sxm/report.py throughput "$out"
fi
