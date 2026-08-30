# Zero-Shot Affordance Grounding with LTPA

This project studies how to localize action-relevant object regions without
task-specific training. It combines Qwen3-VL output-to-vision attention with a
CLIPSeg object prior, then introduces **Local Token-Pair Aggregation (LTPA)** to
reduce errors caused by selecting a single output token.

The full pipeline is training-free: the vision-language model generates an
action-conditioned part description, attention maps are aggregated across all
language layers and heads, and the selected spatial response is refined inside the
object region to produce an affordance heatmap.

## Method

Given an image, action and object category, the pipeline:

1. asks Qwen3-VL-2B for the object part used by the action;
2. extracts each generated token's attention to the visual token grid;
3. aggregates attention over all transformer layers and heads;
4. computes a spatial score inside the CLIPSeg object mask;
5. selects either one token or a local two-token span;
6. fuses the attention response with the continuous object probability map;
7. evaluates the heatmap with KLD, SIM and NSS.

LTPA scores adjacent token pairs with the mean of their spatial scores and fuses
the two attention maps with equal weights. The local span often keeps a useful
neighbor when tokenization splits a part phrase or when a function word receives
the highest single-token score.

## Results

All methods below share the same generated text, attention cache, object mask,
post-processing and metrics. Only token selection changes.

| Dataset | Method | KLD ↓ | SIM ↑ | NSS ↑ |
|---|---|---:|---:|---:|
| AGD20K Unseen (540) | Spatial Top-1 | 1.0713 | 0.4527 | 1.4993 |
| AGD20K Unseen (540) | **LTPA** | **1.0489** | **0.4565** | **1.5294** |
| HICO-IIF (316) | Spatial Top-1 | 1.0778 | 0.4436 | 1.5563 |
| HICO-IIF (316) | **LTPA** | **1.0497** | **0.4467** | **1.5925** |

![Spatial Top-1 and LTPA comparison](results/figures/ltpa_comparison.png)

For the 20% of samples with the largest single-token selection error, NSS improves
by **16.0% on AGD20K** and **22.5% on HICO-IIF**. On the complete benchmarks,
50,000-sample paired bootstrap intervals point in the improving direction for all
three metrics. The HICO-IIF package overlaps substantially with AGD20K, so its
result is treated as a second benchmark evaluation rather than fully independent
generalization evidence.

Detailed statistics and limitations are documented in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). Machine-readable summaries are kept
under [`results/`](results/).

## Setup

The validated environment uses Python 3.9, PyTorch 2.5.1 and CUDA 12.1.

```bash
conda env create -f environment.yml
conda activate affordance-grounding
```

Download Qwen3-VL-2B, CLIPSeg and the benchmark datasets from their official
sources. Dataset files and model weights are intentionally excluded from Git.

## Run

AGD20K Unseen:

```bash
export TOKAG_AGD20K_PATH=/absolute/path/to/AGD20K
bash scripts/smoke_test.sh
bash scripts/run_full.sh
```

HICO-IIF:

```bash
export TOKAG_HICO_PATH=/absolute/path/to/HICO-IIF
bash scripts/run_hico_iif.sh
```

Direct Python entry point:

```bash
python main.py \
  --config configs/tokag_qwen3vl2b_unseen.json \
  --dataset-root /absolute/path/to/AGD20K \
  --output-dir results/main \
  --resume
```

Run the CPU/synthetic test suite with:

```bash
pytest
```

## Repository layout

```text
tokag/       attention extraction, token selection, heatmaps and evaluation
scripts/     experiment, statistical analysis and audit entry points
configs/     frozen AGD20K and HICO-IIF protocols
tests/       unit and integration tests for the research pipeline
results/     curated summaries, confidence intervals and audit metadata
```

## Research basis

The baseline attention-grounding protocol follows Lee et al., *Token-Based
Affordance Grounding with Large Vision-Language Models* (ECCV 2026). This
repository focuses on the LTPA token-selection extension, experiment engineering
and evidence analysis. See [`NOTICE.md`](NOTICE.md) and [`CITATION.cff`](CITATION.cff)
for attribution.

## License

Project code is released under the MIT License. Datasets, model weights and other
third-party assets retain their original licenses and are not included here.
