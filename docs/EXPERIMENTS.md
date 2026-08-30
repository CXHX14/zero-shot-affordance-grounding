# Experiments

## Protocol

- Qwen/Qwen3-VL-2B-Instruct, bfloat16, eager attention, batch size 1
- 1000 × 1000 input resolution
- all language transformer layers and attention heads aggregated
- CLIPSeg `CIDAS/clipseg-rd64-refined`, binary threshold 0.15
- identical generation, cache, probability refinement and post-processing for all selectors
- KLD, SIM and NSS computed per image and then averaged

LTPA uses a fixed adjacent span of two output tokens. Pair spatial scores and
attention maps are averaged with weights 0.5/0.5. No benchmark-specific pair
length, prompt, mask threshold or post-processing setting is used.

## Full-benchmark results

### AGD20K Unseen

The evaluation contains 540 valid samples and no runtime failures.

| Metric | Spatial Top-1 | LTPA | Difference | 50k paired bootstrap 95% CI |
|---|---:|---:|---:|---:|
| KLD ↓ | 1.071271 | 1.048896 | −0.022375 | [−0.029891, −0.015033] |
| SIM ↑ | 0.452702 | 0.456502 | +0.003800 | [+0.002181, +0.005431] |
| NSS ↑ | 1.499304 | 1.529366 | +0.030062 | [+0.019046, +0.041317] |

### HICO-IIF

The official package contains 318 test images and 316 matching ground-truth maps.
The evaluation keeps all 316 valid pairs, including one all-zero ground truth, and
reports no runtime failures.

| Metric | Spatial Top-1 | LTPA | Difference | 50k paired bootstrap 95% CI |
|---|---:|---:|---:|---:|
| KLD ↓ | 1.077824 | 1.049653 | −0.028172 | [−0.044694, −0.011641] |
| SIM ↑ | 0.443566 | 0.446674 | +0.003107 | [+0.000286, +0.005963] |
| NSS ↑ | 1.556269 | 1.592483 | +0.036214 | [+0.015619, +0.057413] |

## Selection-error subset

Selection error is measured with an NSS oracle over the generated tokens and is
used only for diagnosis. Ranking by oracle-minus-Top-1 NSS regret gives the
following top-20% subsets:

| Dataset | Samples | Top-1 NSS | LTPA NSS | Relative improvement |
|---|---:|---:|---:|---:|
| AGD20K Unseen | 108 | 0.888982 | 1.031141 | 16.0% |
| HICO-IIF | 64 | 0.993762 | 1.217685 | 22.5% |

Because the subset is defined using ground truth, this is a descriptive failure
analysis rather than an independent hypothesis test.

## Interpretation limits

- LTPA was selected after comparing token-selection variants on AGD20K; the
  paired intervals describe stability on the evaluated samples but do not remove
  method-selection bias.
- File-hash auditing found that 207 of 316 HICO-IIF rows reuse images present in
  AGD20K Unseen. The full HICO result is therefore not fully independent evidence.
- Adjacent-pair oracle performance is lower than single-token oracle performance;
  the gain comes from more robust selection in some cases, not from a higher
  representation ceiling.
- The oracle is diagnostic and is never used during inference.

## Artifacts

- `results/token_selection_summary.csv`: AGD20K selector comparison
- `results/statistics/agd20k_unseen_bootstrap.json`: AGD20K paired intervals
- `results/hico_iif/summary.json`: HICO-IIF means and protocol metadata
- `results/hico_iif/bootstrap.json`: HICO-IIF paired intervals
- `results/evidence_audit/audit.json`: cache and row-level consistency checks
- `results/evidence_audit/dataset_overlap.json`: cross-dataset image/GT hash audit
