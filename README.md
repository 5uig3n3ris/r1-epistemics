# r1epi: Does a reasoning LLM know when it's about to hallucinate?

![tests](https://github.com/5uig3n3ris/r1-epistemics/actions/workflows/ci.yml/badge.svg) [![GitHub issues](https://img.shields.io/github/issues/5uig3n3ris/r1-epistemics)](https://github.com/5uig3n3ris/r1-epistemics/issues) [![GitHub stars](https://img.shields.io/github/stars/5uig3n3ris/r1-epistemics?style=social)](https://github.com/5uig3n3ris/r1-epistemics/stargazers) [![GitHub forks](https://img.shields.io/github/forks/5uig3n3ris/r1-epistemics?style=social)](https://github.com/5uig3n3ris/r1-epistemics/network/members)

**Models:** DeepSeek-R1-Distill-Qwen 1.5B and 7B (plus Qwen2.5-0.5B for debugging), run across sizes to study scaling.

| Alias | Model | Where to run |
|---|---|---|
| `tiny` | Qwen2.5-0.5B-Instruct | laptop CPU (debugging, ~2 GB) |
| `small` | DeepSeek-R1-Distill-Qwen-1.5B | laptop CPU (slow) or any GPU |
| `base` | DeepSeek-R1-Distill-Qwen-7B | Kaggle 2xT4 (fp16, split automatically) |

## Research question

Does the model's internal state encode whether its answer is correct, *before* it answers?
When a `<think>` trace self-corrects ("wait, let me recheck"), does the internal
correctness signal change **before** the visible correction, or does the self-correction
merely look like it?

## Hypotheses (written before running experiments)

- **H1.** A linear probe on mid-layer hidden states predicts answer correctness better than
  token entropy, and is competitive with semantic entropy at a fraction of the cost.
- **H2.** Probe signal is strongest at intermediate layers and degrades in the final layers.
- **H3.** (scaling) The probe-vs-baseline gap grows with model size.
- **H4.** In traces with a self-correction, the probe signal drops before the correction
  tokens, i.e. the model "knows" before it says so. (Causal check: steer along the probe direction.)

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Generate, label, cache hidden states | `scripts/01_generate.py` | `results/<ds>/generations.jsonl`, `hidden_*.npy` |
| 2. Black-box baselines | `scripts/02_baselines.py` | token entropy, semantic entropy, verbalized confidence: AUROC + ECE, with bootstrap CIs |
| 3. Layer-wise probes | `scripts/03_probe.py` | layer chosen on a dev split, scored once on held-out test; paired CIs vs. baselines (plot) |
| 4. Scaling comparison | `scripts/04_scaling.py` | held-out probe vs. baselines across model sizes, with 95% CIs |

*Next steps*

| 5. Causal tests | | activation patching and steering |
| 6. Self-correction traces | | per-token probe trajectory across `<think>` |

## Quickstart

```bash
pip install -r requirements.txt && pip install -e .
pytest -q                                   # CPU-only sanity tests

# Local debugging (CPU, no GPU needed)
###This is a smoke test; metrics are not meaningful.

python scripts/01_generate.py --model tiny --dataset triviaqa --n 200
python scripts/03_probe.py    --model tiny --dataset triviaqa

# Real runs: open notebooks/kaggle_run.ipynb on Kaggle (GPU T4 x2, Internet on)
# Or on any GPU box:
python scripts/01_generate.py --model base --n 1000
python scripts/02_baselines.py --model base
python scripts/03_probe.py --model base
python scripts/04_scaling.py          # compare all models that have results

# Reasoning traces (slower, longer generations), R1 models only
python scripts/01_generate.py --model base --n 1000 --think --max-new-tokens 1024
```

All scripts share `--model {tiny,small,base,<HF id>}`, `--dtype`, `--device` and `--8bit`.
Results go to `results/<model-name>/<dataset>/`, so runs never overwrite each other.
If GPU memory is tight in step 2, use `--nli-device cpu`.

## Design notes

- **Probe input:** hidden state of the last prompt token at every layer, so the probe only sees what the
  model knows *before* generating. Labels come from the generated answer.
- **Correctness:** normalized alias match (`grading.py`). Noisy for free-form answers; a later step should
  add an LLM judge and report agreement.
- **Semantic entropy:** discrete version, greedy bidirectional-entailment clustering with DeBERTa-MNLI.
- **Probe eval (held-out layer selection):** split by question id, stratified by label. The layer is chosen by
  5-fold CV on the dev split only, then one probe is fit on all dev data and scored once on the untouched test
  split (25% by default). Reporting the max over layers of a CV curve is optimistically biased -- on 28 layers of
  pure noise it reads ~0.58 AUROC instead of 0.50 -- so the headline number is always the held-out one. The
  per-layer dev curve in the plot is descriptive only. Still to do: evaluate across datasets before claiming
  generalization.
- **Uncertainty:** every AUROC/ECE has a 95% percentile-bootstrap CI. Baselines are scored on the *same* test
  examples as the probe, and the probe-minus-baseline gap gets a *paired* bootstrap CI (if it contains 0, the gap
  is not distinguishable from sampling noise). With ~1000 questions the test split has ~250 examples, so expect
  wide intervals; use more questions before claiming a scaling trend (H3).
- **Think mode:** a trace that hits `--max-new-tokens` before `</think>` has no answer. Such rows are flagged
  `truncated`, dropped from all analyses (so "ran out of tokens" is not counted as "wrong"), and their count is
  printed. Semantic-entropy sampling uses a 1024-token budget with `--think` and drops truncated samples.
- **Verbalized confidence:** unparseable replies are `null`, not silently set to 0.5. The reported AUROC uses
  parsed rows only; `verbalized_imputed_0.5` is a sensitivity check and `verbalized_parse_fail_rate` is reported.

## Results

_In progress..._

| Method (held-out test, 95% CI) | TriviaQA AUROC | PopQA AUROC |
|---|---|---|
| Token entropy |0.423 [0.347, 0.500] |pending|
| Verbalized confidence |N/A (0 usable test examples)|pending |
| Semantic entropy |0.411 [0.323, 0.498] |pending |
| Linear probe (best layer) |0.746 [0.634,0.833](layer 14) |pending |

## Related work

- Kadavath et al., *Language Models (Mostly) Know What They Know*
- Farquhar et al., *Detecting hallucinations in LLMs using semantic entropy* (Nature, 2024)
- Kuhn et al., *Semantic Uncertainty* (2023) and Kossen et al. (2024), *Semantic Entropy Probes* 
- Azaria & Mitchell, *The Internal State of an LLM Knows When It's Lying*
- Marks & Tegmark, *The Geometry of Truth*

## License

MIT
