# Adaptive SparseSpec

**How many tokens should a language model draft at a time?** We added a lightweight controller to [SparseSpec](https://github.com/sspec-project/SparseSpec) that can draft 4, 8 or 12 tokens, or turn drafting off. It uses measured GPU costs and estimated draft acceptance to choose the lowest predicted time per output token.

On one H100 SXM, changing the shared draft length each round was **4.0% faster than fixed k = 8** and **20.7% faster than dense decoding** across ten workloads. On a separate GSM8K sample, per-round and dense decoding both solved 67 of 80 questions. They made different mistakes.

MIT 6.5940 · Fall 2026 · Yuqing Liu, Lauren Shen, Neha Muramalla, Mihika Dusad

## 1. Run fresh experiments on an H100

Use a Linux machine with one H100 SXM 80 GB, Python 3.12 with venv, PyTorch 2.8, CUDA 12.8 development tools including nvcc, Git, a C++ compiler and internet access. We used Ubuntu 24.04.

```bash
git clone https://github.com/nehamur/adaptive-sparsespec.git
cd adaptive-sparsespec
bash reproduce.sh all
```

The [launcher](reproduce.sh) runs both studies on GPU 0. It writes measurements, model outputs and four CSV tables to a new directory under `runs/`. If renting a GPU, stop the instance when finished.

1. Download and build the pinned upstream SparseSpec implementation.
2. Download the pinned Qwen3-1.7B model and tokenizer.
3. Load the same fitted controller settings used in the evaluation.
4. Reconstruct the fixed benchmark prompts in their original batch order.
5. Run the decoding policies on the GPU using greedy BF16 decoding.
6. Grade GSM8K answers, analyze first divergences and measure throughput.
7. Generate the four tables from the new measurements.

To run one study, use `bash reproduce.sh gsm8k` or `bash reproduce.sh throughput`.

### How we keep the inputs consistent

- **GSM8K.** The driver checks all 80 ordered problem IDs and gold answers. It also checks a SHA-256 digest of each batch's input token IDs and generation limits against the saved adaptive evaluation. The older native baseline archive records problem IDs and mean input lengths, but lacks the original prompt token lists.
- **Throughput.** The [workload builder](sxm/workload.py) uses fixed templates, batch IDs and request positions. The driver checks all 20 batch layouts against the timing journal. Each fresh run saves input hashes in `shared/inputs.json` and `requests/inputs.json`. The report checks that both passes used identical prompts and limits. The historical journal lacks input hashes, so we cannot verify token-for-token identity to that older run.
- **Repeatability.** The prompt set is fixed. GPU scheduling affects elapsed time, and small BF16 differences can change a greedy token when scores are close. Use the offline command below to recover the original numbers exactly.

- **Setup.** The first build uses `$HOME/.cache/adaptive-sparsespec`. Set `SPARSESPEC_REPRO_ROOT` to an empty absolute directory to start over. Inspect `setup.log` in the printed run directory for build failures and `worker-*.log` in its subdirectories for engine failures.
- **Versions.** We pin [SparseSpec](https://github.com/sspec-project/SparseSpec/tree/5c9616c9af109ecec0fdf193221d3f5be6f05922), [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e), Transformers 4.57.6 and tokenizers 0.22.2. Fresh runs use the extension's checkpoint for all policies. The older dense archive did not record a weight revision. BF16 outputs and timings can vary.
- **Calibration.** The launcher uses the archived [batch cost model](data/cost_model.json) and [online controller fit](data/request_fit.json) without refitting. Historical calibration run names in those files identify the source measurements. This release covers evaluation with the supplied fits.

## 2. Without a GPU, recalculate saved results only

After cloning the repository, run the following from its root with Bash and Python 3.9 or newer. No third-party packages are required.

```bash
bash reproduce.sh replay
```

Running `bash reproduce.sh` without arguments does the same thing. **This only recalculates results from saved data.** It does not load the model, generate text, time the GPU or recompute logits. The command prints the four tables and saves CSVs under `runs/`.

### Audit the measurements

- [Throughput journal](data/throughput.jsonl) contains all 160 timed batches across eight policies, including the fixed-8 adaptive-engine control. Each row records the original elapsed seconds and output-token count. For example, per-round control generated 2,113,836 tokens in 339.5270562968217 seconds across 20 batches, or 6,225.82 tokens/s. Historical throughput responses are unavailable in this release. Fresh GPU runs save output token IDs in each pass's `outputs.jsonl.gz`.
- [GSM8K responses](data/responses.jsonl) contains the model's full decoded text for all 720 policy–question pairs. Identical token sequences are stored once, giving 244 records. Each record lists the question ID, batch, policies and output hash. A response that reaches the cap may end mid-sentence.
- [GSM8K measurements](data/gsm8k.json) contains all 36 batch durations, token counts, answer labels, output hashes, choice counts and the per-round logit diagnostic. These timings come from the correctness study and do not enter the throughput benchmark.
- [Offline scoring](sxm/report.py) re-extracts the numeric answers from the text with the [same grader](sxm/grading.py) and checks them against the archived predictions. Token agreement uses the saved token-ID hashes. For per-round control, expect 67 correct answers and 53 exact matches to dense.

| Output | What it measures |
|---|---|
| `throughput.csv` | Total output tokens divided by total generation time, including policy decisions |
| `correctness.csv` | Correct answers, token agreement, losses and gains relative to dense, cap hits and parse failures |
| `choices.csv` | Draft lengths selected by each policy |
| `near.csv` | First-divergence and earlier agreement statistics for per-round control |

**Watch a short terminal demo** with `python3 sxm/demo.py --replay data/demo-all.json --duration 3`. It replays the first measured batch of each workload. The full throughput table uses two batches per workload.

## Throughput on ten workloads

The [benchmark](sxm/request_benchmark.py) uses controlled chat and math prompts, including batches with mixed output limits. The [batch router](sxm/cost_model.py) chooses once per batch. The [online controller](sxm/controller.py) can share one decision across active requests each round, or adapt separately for each request. The [worker](sxm/worker.py) applies decisions while preserving the KV cache.

| Policy | Output tokens/s | Relative to dense |
|---|---:|---:|
| Dense | 5,156 | 1.00× |
| Upstream SparseSpec, fixed 8 | 5,986 | 1.16× |
| Per batch, 0 or 8 | 6,135 | 1.19× |
| Per batch, all four choices | 6,104 | 1.18× |
| **Per round** | **6,226** | **1.21×** |
| Per request | 5,824 | 1.13× |
| Per request, drafting always on | 5,859 | 1.14× |

Use `native-8` for the upstream throughput baseline. The extra `fixed-8` row measures the adaptive engine with a constant policy. The two router rows above come directly from the archived timing logs. Separately reported estimates of 6,091 and 6,124 tokens/s cannot be derived directly from these logs.

## Correctness on 80 GSM8K questions

The [baseline driver](sxm/paired_ablations.py) shuffles the test set with seed 74112 and creates batches of 8, 32, 8 and 32. The larger batches include worked examples. All policies use the same Qwen chat template with thinking disabled, greedy BF16 decoding and a 512-token limit. The grader extracts a boxed number, then tries a marked answer or a bare number. Parse failures count as errors.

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

Here `fixed-0`, `fixed-8` and `two` use native engines. The [six additional policies](sxm/gsm8k.py) use the adaptive engine. Exact agreement compares hashes of generated token IDs. We verified all 80 archived dense hashes before reusing those outputs. The GPU command regenerates all nine policies. Choice counts use batches for fixed and routed policies, and request-level calls for dynamic policies, including repeated shared decisions.

At the first differing token, FP32 replay on the identical prefix ranked the two selected tokens first and second in 26 of 27 per-round divergences. The median top-two logit gap was 0.115 there and 10.844 at 2,257 earlier agreeing positions in the same sequences. This supports near ties as a possible explanation. The small sample and different errors leave accuracy equivalence unresolved.
