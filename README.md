# Adaptive SparseSpec

How far ahead should a language model draft? We added a [controller](sxm/controller.py) to [SparseSpec](https://github.com/sspec-project/SparseSpec) that uses GPU timings and estimated token acceptance to choose 4, 8 or 12 draft tokens, or turn drafting off. We tested choosing once per batch, once per round for all active requests, and separately for each request.

MIT 6.5940 · Fall 2026 · Yuqing Liu, Lauren Shen, Neha Muramalla, Mihika Dusad

## Main results

### Throughput on ten workloads (Figure 5)

**Per-round control was 4.0% faster than native SparseSpec at k = 8 and 20.7% faster than dense decoding.** We ran Qwen3-1.7B on one H100 SXM with greedy BF16 decoding. Throughput pools output tokens over total generation time across 20 chat and math batches, including controller decisions.

| Policy | Output tokens/s | Relative to dense |
|---|---:|---:|
| Dense | 5,156 | 1.00× |
| Upstream SparseSpec, fixed 8 | 5,986 | 1.16× |
| Per batch, 0 or 8 (estimated) | 6,091 | 1.18× |
| Per batch, all four choices (estimated) | 6,124 | 1.19× |
| **Per round** | **6,226** | **1.21×** |
| Per request | 5,824 | 1.13× |
| Per request, drafting always on | 5,859 | 1.14× |

**How we reconstructed the two per-batch estimates.** The original router fit included test rows. For Figure 5, we used a [fit from development and validation only](data/figure5_fit.json). For each batch, replay selects k, averages the [recorded](data/throughput.jsonl) output counts and times for that batch and k on the adaptive engine, then divides total tokens by total time. The original live router rows (6,135 and 6,104 tokens/s) remain in the archive. Fresh GPU runs time the calibration-only routers directly.

Use `native-8` for the upstream baseline. The extra `fixed-8` row in the CSV holds the adaptive engine at k = 8.

### Correctness on 80 GSM8K questions

| Policy | Correct | Exact vs. dense | Lost | Gained |
|---|---:|---:|---:|---:|
| Dense | 67 | 80 | 0 | 0 |
| Fixed 8 | 66 | 32 | 2 | 1 |
| Per batch, 0 or 8 | 65 | 41 | 2 | 0 |
| **Per round** | **67** | **53** | **1** | **1** |
| Per request | 67 | 47 | 1 | 1 |
| Per batch, all four choices | 66 | 49 | 2 | 1 |
| Per request, drafting always on | 66 | 32 | 2 | 1 |
| Fixed 4 | 67 | 38 | 2 | 2 |
| Fixed 12 | 67 | 41 | 1 | 1 |

Exact counts identical output token sequences. Lost and gained count answers that changed from correct to incorrect or vice versa relative to dense. Per-round and dense decoding both solved 67 problems but missed different questions.

## With a GPU · run fresh experiments

Use Linux with one H100 SXM (80 GB), Python 3.12 with venv, PyTorch 2.8, CUDA 12.8 with nvcc, Git, a C++ compiler and internet access. We used Ubuntu 24.04.

```bash
git clone https://github.com/nehamur/adaptive-sparsespec.git
cd adaptive-sparsespec
bash reproduce.sh throughput
```

| Command | What it runs |
|---|---|
| `bash reproduce.sh throughput` | Figure 5 benchmark on ten workloads. Writes `throughput.csv` with pooled tokens/s and speedups. |
| `bash reproduce.sh gsm8k` | Nine policies on the same 80 questions with a 512-token limit. Writes `correctness.csv`, `choices.csv` and `near.csv` for grading, draft lengths and the first point where outputs differ. |
| `bash reproduce.sh all` | Runs GSM8K followed by throughput and produces all four tables. |

The [launcher](reproduce.sh) builds pinned SparseSpec, downloads the pinned model and tokenizer, and loads the saved [throughput router](data/figure5_fit.json), [GSM8K router](data/cost_model.json) and [online](data/request_fit.json) settings. Each run writes to a new folder under `runs/`. Stop rented GPUs when finished.

The [workload builder](sxm/workload.py) reconstructs the same batch layouts from fixed templates. The report checks that the two throughput passes used identical inputs. The original timings lack prompt hashes, so historical token identity cannot be verified. Fresh timings and BF16 outputs can vary. The script generates tables, not the figure image.

## Without a GPU · recalculate saved results

From the cloned repository, use Bash and Python 3.9+ with no extra packages.

```bash
bash reproduce.sh replay
```

This regenerates all four CSVs from saved data without running inference, timing the GPU or recomputing logits. Running `bash reproduce.sh` does the same thing.

- [Throughput](data/throughput.jsonl) records output counts and elapsed seconds for 160 timed batches. Historical throughput text is unavailable. Fresh runs save token IDs in `outputs.jsonl.gz`.
- [GSM8K responses](data/responses.jsonl) cover 720 policy–question pairs with identical outputs stored once. [Measurements](data/gsm8k.json) include labels, hashes, timings and per-round diagnostics. [Replay](sxm/report.py) regrades the saved text and checks the labels.
- For a short demo of recorded batches, run `python3 sxm/demo.py --replay data/demo-all.json --duration 3`.
