# Decoder Margins Predict MBRS Failures and Guide Audits Under Repeated JPEG Recompression

We study whether decoder scores observed immediately before the final JPEG recompression improve **whole-message failure prediction** and help prioritize a limited number of verifications. A request fails if at least one of its 256 decoded bits differs from the reference payload. We use a fixed MBRS checkpoint and evaluate 160,000 requests from 4,000 source-image groups in COCO and Open Images.

**[Download MBRS_reproduction.zip](https://github.com/Michael-John-73/DMMFPA/releases/download/v1.0.0/MBRS_reproduction.zip)** · [Release v1.0.0](https://github.com/Michael-John-73/DMMFPA/releases/tag/v1.0.0) · 116,281,680 bytes

The archive contains Python code, frozen recurrent weights, recorded inputs and outcomes, reference results, and detailed execution instructions. The figures below come directly from the paper PDF with their original captions.

## 1. Prediction and audit protocol

![Figure 1 from the paper showing the pre-final prediction and fixed-quota verification protocol](figures/figure-1-protocol.png)

For each request, we fix its planned JPEG path and predict failure **before the final step**. For path **BAC**, the image after **BA** is the last permitted observation. When the planned path is **BA**, that same image is the final output and the last permitted observation is the image after **B**.

| Policy | Inputs and role |
|---|---|
| **S — start-only** | 19 path features, 29 starting-image features, and the prediction from a frozen GRU |
| **U — pre-final update** | The same starting inputs as S, plus seven quantiles of the pre-final absolute decoder margins. We fit and calibrate U separately. |
| **Refitted GRU** | Start-only comparator selected for Brier loss on the COCO selection split |
| **Five-GRU ensemble** | Start-only comparator selected for audit yield on the COCO selection split |
| **Path-and-margin model** | Lightweight comparator using path features and the same seven pre-final margins |
| **D — bit-change rule** | Lightweight comparator using the fraction of bit decisions that changed between the starting and pre-final images |

We compute the seven margin quantiles at levels 0, 0.1, 0.25, 0.5, 0.75, 0.9, and 1. The absolute margin is the distance between a decoder score and the bit decision threshold of 0.5. We freeze scores, ranks, and the top ten selections in each 100-request path queue before opening final outcomes. A common hash-based tie rule resolves equal scores. We evaluate Brier loss on all requests and count audit yield only among the selected requests.

## 2. JPEG paths, data splits, and setup

| Operator | JPEG quality | Chroma subsampling |
|---|---:|---|
| A | 95 | 4:4:4 |
| B | 70 | 4:2:0 |
| C | 50 | 4:2:0 |

| Panel | Paths | Requests per source |
|---|---|---:|
| Established short **O** | BA, CB, AC, ACB, BAC, CBA | 24,000 |
| Established long **L** | ABCA, BCAB, ABCAB, BCABC | 16,000 |
| Held-out short **O′** | AAB, BAA, BBC, CBB, CCA, ACC | 24,000 |
| Held-out long **L′** | ACBA, BACB, BACAB, ACBBC | 16,000 |

We excluded held-out paths and their extensions from development. Established and held-out paths use the same three JPEG operators. A held-out path may share part of its prefix with an established path.

| Component | Configuration |
|---|---|
| Embedding | MBRS `EC_42`, strength 1.0, 256 × 256 RGB, two 256-bit payloads per source-image group |
| Codec | Pillow 12.0.0 and libjpeg-turbo 3.1.2. The initial watermarked image was saved and reopened as PNG. |
| COCO development | 6,000 fitting, 1,000 calibration, 1,000 comparator-selection, and 2,000 design-pilot groups |
| Sealed evaluation | 2,000 additional COCO groups and 2,000 Open Images groups. Each source has 40 blocks of 50 groups and 80,000 requests. |
| Runtime environment | NVIDIA RTX 5080, Python 3.12, PyTorch 2.7.1, and CUDA 12.8 |

We screened source images for duplicates and recorded prior exposures before assigning groups. We fit, calibrated, and selected policies on COCO development groups and evaluated the frozen policies on both test sources.

## 3. Confirmatory results

We measure Brier loss reduction and additional detected failures per 1,000 **evaluated requests**. We form paired contrasts on the same requests, aggregate over 40 blocks per source, and compare each one-sided 97.5% lower bound with its prespecified minimum. Each hypothesis requires all its component contrasts to pass before the next hypothesis is tested.

| Article hypothesis | Test | Result |
|---|---|---:|
| **H_P** (`H9` in the files) | Brier loss reduction greater than 0.005 on established COCO panels | **4/4** |
| **H_Q** (`H10`) | More than five additional failures per 1,000 on established COCO panels | **4/4** |
| **H_D** (`H11a`) | Both endpoints on established Open Images panels | **8/8** |
| **H_R** (`H11b`) | More than five additional failures per 1,000 on held-out panels in both sources | **8/8** |

The update reduced mean Brier loss by **0.0324–0.0617** against the two start-only probability comparators on established panels. It detected **13.17–20.75** additional failures per 1,000 against the two start-only audit comparators across established and held-out panels. We report the eight held-out probability contrasts (`H11c`) separately as descriptive estimates.

![Figure 2 from the paper showing paired Brier loss reductions and additional failures detected](figures/figure-2-confirmatory-gains.png)

### Fixed-quota yield and failure types

| Test source | Total failures | Checks per policy | Detected by S | Detected by U | Detected by D |
|---|---:|---:|---:|---:|---:|
| COCO | 30,015 | 8,000 | 4,649 | 5,994 | 5,995 |
| Open Images | 32,284 | 8,000 | 5,017 | 6,289 | 6,181 |

A **persistent failure** occurs at both the pre-final and final steps. A **new failure** follows pre-final success. Relative to S, U detected more persistent failures and fewer new ones. Relative to D, U detected more new failures and fewer persistent ones. We assigned these categories after selection using the reference payloads.

![Figure 3 from the paper showing differences in persistent and new failures detected](figures/figure-3-failure-types.png)

### Calibration on held-out paths

A ranking gain can coexist with poor probability calibration. With the frozen COCO calibration map, U overestimated mean failure risk on the short held-out panel by 9.35 percentage points in COCO and 8.51 in Open Images. On the long held-out panel it underestimated mean risk by 17.07 and 17.74 points, respectively. These discrepancies are panel means.

![Figure 4 from the paper showing observed failure rates against calibrated risk by panel](figures/figure-4-calibration.png)

### Time-budget comparison

We also measured four timing scenarios per source on the RTX 5080: cached pre-final scores, fresh pre-final decoding, prefix replay, and a post hoc comparison that included a final-margin policy. The fixed deadline was **1.879–1.881 s per 100 requests**. We credited detections only for batches that completed verification in time. The table below gives results for the cached-score scenario.

| Policy | COCO failures per 1,000 | Open Images failures per 1,000 |
|---|---:|---:|
| U | 63.63 | 42.78 |
| Path-and-margin model | 73.45 | 77.21 |
| D | 74.94 | 77.26 |
| Exhaustive verification | 375.19 | 403.55 |

Both lightweight policies detected more failures than U in all eight source–scenario combinations at the fixed deadline. Exhaustive verification used final images and unrestricted reference access and detected every failure in this comparison. The cached-score measurements account for cache preparation separately. Figure 5 varies the deadline for the same recorded measurements.

![Figure 5 from the paper showing the sensitivity of detections to the time budget](figures/figure-5-time-budget.png)

## 4. Reproduce the analysis

Extract the release ZIP and run the commands from the extracted directory. Use a fresh output directory for each run. The portable run was verified with Python 3.12 and NumPy 2.3.5.

```powershell
python -m pip install -r requirements.txt
python -I -B -X utf8 reproduce.py --engine portable --out ../results-portable
```

The portable run writes `report.json` and produces `MATCH`, 18 matching rank digests, and decisions for 32 contrasts. Its primary computation uses recorded recurrent outputs to preserve the original numerical precision, and it separately recomputes the downstream pipeline from the frozen weights using NumPy. In the verified fresh NumPy run, 78 ranks changed, two selected requests changed positions within the selected set, and no top-ten membership changed. All 32 contrast classifications agreed.

The strict CUDA run recomputes recurrent outputs from the weights and checks them against the archived values. It uses a compatible PyTorch 2.7.1 and CUDA 12.8 environment. GPU or software changes can affect exact numerical agreement.

```powershell
python -I -B -X utf8 reproduce.py --engine cuda --out ../results-cuda
```

To reconstruct the main results without reading the archived recurrent predictions or result tables, use the independent calculation. The prediction-only option skips the outcome file.

```powershell
python -I -B -X utf8 core.py --engine numpy --out ../results-independent
python -I -B -X utf8 core.py --engine numpy --predict-only --out ../predictions-only
```

We also provide separate checks for path-restricted scoring, boundary ties, a worked audit queue, and aggregate evidence.

```powershell
python -I -B -X utf8 check_path_inputs.py ../results-portable --engine numpy
python -I -B -X utf8 audit_boundaries.py ../results-portable
python -I -B -X utf8 check_queue.py ../results-portable
Push-Location evidence
python -I -B -X utf8 recompute.py
Pop-Location
```

## 5. Files and paper results

The paths below are relative to the extracted archive unless marked as regenerated output.

| File or directory | What it contains |
|---|---|
| `data/design.json`, `DATA.md` | Paths, data layout, role boundaries, and assumptions |
| `data/models.npz`, `data/development.npz` | Frozen weights, fitting states and events, and calibration inputs |
| `data/test_inputs.npz`, `data/order.npz`, `data/outcomes.npz` | Prediction inputs, tie priorities, and post-selection evaluation outcomes |
| `data/selection.npz`, `data/pilot.npz`, `data/timings.npz` | Comparator selection, design simulations, and recorded timing data |
| `reproduce.py`, `core.py`, `gru.py`, `predict.py`, `refit.py` | Recurrent evaluation, fitting, calibration, rankings, and analysis |
| `evidence/` | Reference CSV files, aggregate verification, calculation descriptions, and feature schema |
| `SHA256SUMS` | Integrity manifest for the extracted package |

| Paper result | Evidence or regenerated output |
|---|---|
| Figure 2 and Table 1, confirmatory comparisons | `contrasts.csv` and `block_effects.csv` |
| Figure 3 and Tables 2–3, quota and transitions | `quota.csv`, `transitions.csv`, `overlap.csv`, and `bit_errors.csv` |
| Figure 4 and Table 4, probability calibration | `panel_scores.csv`, `path_scores.csv`, and `reliability.csv` |
| Table 5, earlier state-replacement experiment | `state_replacement.csv` and the distinct exploratory results in `exploration.csv` |
| Table 6, held-out probability and sample-size planning | `contrasts.csv`, `power.csv`, and `selection.csv` |
| Figure 5 and Table 7, time budget and operating cost | `cost_table.csv`, `timing_attempts.csv`, `timing_completion.csv`, and `stress_budgets.csv` |
| Tables 8–9, ablation and quota sensitivity | `ablation.csv`, `policy_sensitivity.csv`, and `stress_queue_summary.csv` |
| Table 10, worked queue | `worked_queue.csv`, `worked_outcomes.csv`, and `parameters.json` |

In the earlier experiment, replacing the simulated penultimate state with an observation reduced raw Brier loss within a frozen transition model by 0.007327 on short paths and 0.010023 on long paths. That experiment involved a separate roster of 4,640 source groups. We use it to motivate the later direct prediction experiment.

## 6. Scope and limitations

- The experiment covers one MBRS checkpoint, one resolution, one payload length, and one codec implementation. The held-out sequences use the same JPEG operators as the established sequences.
- We reconstruct estimates from measured states, unsigned margins, bit-change counts, and outcomes. The package excludes photographs, watermarked images, reference payloads, private access logs, source identifiers, and the MBRS network weights. Reproduction does not generate new images, retrain the watermarking network, collect new timings, or constitute a new independent trial.
- Shared path prefixes can reveal some shorter-path outcomes retrospectively. The checks reconstruct S and U separately for each path without cross-path observations, bit-change counts, or final outcomes.
- The time-budget analysis reaggregates recorded measurements under the tested conditions. It does not measure throughput on another machine.

Archive SHA-256:

```text
d7d022c2ea3806b96c6096e27d0d843203c43ae911be248e6c1eb896ab2cd66f
```
