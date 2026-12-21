# Decoder Margins Predict MBRS Failures and Guide Audits Under Repeated JPEG Recompression

Before the last JPEG recompression, which ten of every 100 watermarked images should a service select for subsequent verification? We study this decision with a fixed MBRS watermarking system. A request fails if any of the 256 decoded bits differs from the reference message.

In the **160,000-request primary test**, decoder margins observed just before the last step improved audit yield over start-only models. In an **independent test of 400,000 requests**, using those margins to break ties in the number of changed bits raised precision among checks by **4.47 percentage points on COCO** and **4.75 on Open Images** relative to the bit-change rule. The follow-up timing study remains incomplete.

**[Download MBRS_reproduction.zip](https://github.com/Michael-John-73/DMMFPA/releases/download/v1.0.0/MBRS_reproduction.zip)** · [Release v1.0.0](https://github.com/Michael-John-73/DMMFPA/releases/tag/v1.0.0) · 121,683,437 bytes

SHA-256 `c4539ccbcea5aa185619aba520b651244c6b27ef7b5fcc3ef841736eb9edac55`

The archive includes Python code, frozen recurrent weights, de-identified measurements and reference results. [Reproduction commands](#5-reproduce-the-analysis) and the [guide to figures and tables](#6-files-and-paper-results) appear below. All six figures come from the paper PDF.

## 1. Prediction and audit protocol

![Figure 1 from the paper showing the pre-final prediction and fixed-quota verification protocol](figures/figure-1-protocol.png)

For each request, we fix its planned JPEG path and predict failure **before the final step**. For path **BAC**, the image after **BA** is the last permitted observation. When the planned path is **BA**, that same image is the final output and the last permitted observation is the image after **B**.

| Policy | Inputs and role |
|---|---|
| **S — start-only** | 19 path features, 29 starting-image features, and the prediction from a frozen GRU |
| **U — pre-final update** | The same starting inputs as S, plus seven quantiles of the pre-final absolute decoder margins. We fit and calibrate U separately. |
| **Refitted GRU** | Start-only comparator selected for Brier loss on the COCO selection split |
| **Five-GRU ensemble** | Start-only comparator selected for audit yield on the COCO selection split |
| **P — path-and-margin model** | Lightweight comparator using path features and the same seven pre-final margins |
| **D — bit-change rule** | Number of bit decisions that changed between the starting and pre-final images, equivalent in rank to the fraction of 256 bits that changed |
| **D → U and D → P** | Follow-up policies that rank by D first and use U or P to break ties at the verification cutoff |

We compute the absolute distance of each decoder score from the decision threshold of 0.5. U and P summarize these distances at quantile levels 0, 0.1, 0.25, 0.5, 0.75, 0.9 and 1. We fix the scores, ranks and ten selections in each 100-request path queue before opening final outcomes. A common deterministic priority resolves any remaining ties. We measure Brier loss across all requests and count detected failures among the selected requests.

## 2. JPEG paths, data splits, and setup

| Operator | JPEG quality | Chroma subsampling |
|---|---:|---|
| A | 95 | 4:4:4 |
| B | 70 | 4:2:0 |
| C | 50 | 4:2:0 |

| Panel | Paths | Primary requests per source |
|---|---|---:|
| Established short **O** | BA, CB, AC, ACB, BAC, CBA | 24,000 |
| Established long **L** | ABCA, BCAB, ABCAB, BCABC | 16,000 |
| Held-out short **O′** | AAB, BAA, BBC, CBB, CCA, ACC | 24,000 |
| Held-out long **L′** | ACBA, BACB, BACAB, ACBBC | 16,000 |

We excluded the held-out paths and their extensions from primary model development. These paths use the same JPEG operators as the established paths and can share prefixes with them. The follow-up reused all 20 paths on new image groups.

| Component | Configuration |
|---|---|
| Embedding | MBRS `EC_42`, strength 1.0, 256 × 256 RGB, two 256-bit payloads per source-image group |
| Codec | Pillow 12.0.0 and libjpeg-turbo 3.1.2. The initial watermarked image was saved and reopened as PNG. |
| COCO development | 6,000 fitting, 1,000 calibration, 1,000 comparator-selection, and 2,000 design-pilot groups |
| Primary test | 2,000 additional COCO groups and 2,000 Open Images groups. Each source has 40 blocks of 50 groups and 80,000 requests. |
| Follow-up pilot | 2,000 separate groups per source for sample-size planning |
| Independent test | 8,000 COCO groups and 2,000 Open Images groups, in 160 and 40 blocks of 50 groups, respectively |
| Runtime environment | NVIDIA RTX 5080, Python 3.12, PyTorch 2.7.1, and CUDA 12.8 |

We screened images for prior exposure and near duplicates. We fitted, calibrated and selected the models on COCO development groups and kept them fixed for the independent test.

## 3. Primary test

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

In a separate development analysis, increasing the calibration sample from 250 to 1,000 group draws reduced the standard deviation of U’s fitted slope from 0.04224 to 0.02022. No selected set changed across the 5,000 repeated fits of S and U. Table 14 reports the fitting cost and sensitivity to sample size.

### Time-budget comparison

On the RTX 5080 we evaluated cached pre-final scores, fresh pre-final decoding, prefix replay and a post hoc comparison including a final-margin policy. We counted detections only for batches verified within **1.879–1.881 seconds per 100 requests**. The table summarizes the cached-score condition.

| Policy | COCO failures per 1,000 | Open Images failures per 1,000 |
|---|---:|---:|
| U | 63.63 | 42.78 |
| P | 73.45 | 77.21 |
| D | 74.94 | 77.26 |
| Exhaustive verification | 375.19 | 403.55 |

D and P each detected more failures than U in all eight source–scenario combinations at the primary deadline. Exhaustive verification had unrestricted access to the reference messages and detected every failure. We accounted for cache preparation separately. Figure 5 shows a post hoc comparison of the same recorded measurements at two deadlines. The extended deadline favored U on the established short paths in both sources.

![Figure 5. Differences in failures detected by U versus D and P at 1.88 and 2.82 seconds, by path panel and source](figures/figure-5-time-budget.png)

## 4. Independent test of tie-breaking

We kept the quota at ten checks per 100 requests. D → U first selects requests with the most changed bits. If a tie spans the cutoff, the policy fills the remaining places with the highest U scores in that tie. D → P uses the lightweight path-and-margin score instead. All five policies ranked the same requests without access to reference bits.

| Source | Requests | Checks per policy | D | U | P | D → U | D → P |
|---|---:|---:|---:|---:|---:|---:|---:|
| COCO | 320,000 | 32,000 | 24,033 | 23,702 | 23,421 | **25,462** | 25,072 |
| Open Images | 80,000 | 8,000 | 6,182 | 6,319 | 6,241 | **6,562** | 6,437 |

The five policy columns count detected failures. Figure 6 expresses the paired differences per 1,000 requests. Each interval applies to one comparison.

![Figure 6. Fixed-quota gains of D → U over D, U and D → P, including new and persistent failures relative to D](figures/figure-6-followup.png)

- **H12 met all four criteria.** D → U detected 1,429 more failures than D on COCO and 380 more on Open Images. The gains over U were 1,760 and 243. H12 required positive gains. The gains over D were 4.466 and 4.750 per 1,000 requests, below the separate five-per-1,000 margin used for start-only comparisons.
- **H13 met all four criteria.** Relative to D, D → U detected 1,427 and 382 more new failures. Persistent detections changed by +2 and −2. The lower bounds of −0.085 and −0.178 per 1,000 exceeded the noninferiority margin of −0.5. U alone found the most new failures.
- **H14 remains undecided.** D → U found 390 and 125 more failures than D → P at the fixed quota. Timing covered only 1,692 of 4,000 queues (40,608 of 96,000 planned measurements). These partial measurements cannot establish a deadline advantage.

A tie at zero changed bits occurred at the cutoff in 30% of queues in each source. All additional new failures relative to D came from these queues on six short paths. This breakdown describes where the observed gains arose.

## 5. Reproduce the analysis

Extract the ZIP and run the commands from its root with Python 3.12. Each command that writes results needs a new or empty output directory. The portable primary analysis needs only NumPy 2.3.5.

```powershell
python -m pip install -r requirements.txt
python -I -B -X utf8 reproduce.py --engine portable --out ../results-portable
```

The portable run writes `report.json` and produces `MATCH`, 18 matching rank digests, and decisions for 32 contrasts. Its primary computation uses recorded recurrent outputs to preserve the original numerical precision, and it separately recomputes the downstream pipeline from the frozen weights using NumPy. In the verified fresh NumPy run, 78 ranks changed, two selected requests changed positions within the selected set, and no top-ten membership changed. All 32 contrast classifications agreed.

### Independent test, sample-size planning and calibration

The following commands reconstruct the pilot power calculation, all two million follow-up ranks, the fixed-quota comparisons, the available timing summaries and the calibration sensitivity analysis. The `--plot` option generates Figure 6.

```powershell
python -m pip install -r requirements-followup.txt
python -I -B -X utf8 reproduce_followup_power.py --out ../results-followup-power
python -I -B -X utf8 reproduce_followup.py --out ../results-followup --plot
python -I -B -X utf8 reproduce_calibration_size.py --out ../results-calibration-size
```

The planning script evaluates 25 sample-size pairs under two scenarios. Its simulated power estimates apply to the planned complete study. The calibration script summarizes 600 recorded CPU timings. Its optional `--benchmark` flag measures solver time locally.

### Primary figures and deadline comparisons

Use `audit_time_budget.pdf` in `../primary-conditional` for Figure 5. It shows both deadlines by panel. The file with the same name in `../plots` summarizes the original timing analysis.

```powershell
python -I -B -X utf8 plot_results.py --evidence ../results-portable --output ../plots
python -I -B -X utf8 conditional_results.py --package . --predictions ../results-portable/predictions.npz --output ../primary-conditional
```

### Additional checks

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

## 6. Files and paper results

The paths below are relative to the extracted archive unless marked as regenerated output.

| File or directory | What it contains |
|---|---|
| `data/design.json`, `DATA.md` | Paths, data layout, role boundaries, and assumptions |
| `data/models.npz`, `data/development.npz` | Frozen weights, fitting states and events, and calibration inputs |
| `data/test_inputs.npz`, `data/order.npz`, `data/outcomes.npz` | Prediction inputs, tie priorities, and post-selection evaluation outcomes |
| `data/selection.npz`, `data/pilot.npz`, `data/timings.npz` | Comparator selection, design simulations, and recorded timing data |
| `reproduce.py`, `core.py`, `gru.py`, `predict.py`, `refit.py` | Recurrent evaluation, fitting, calibration, rankings, and analysis |
| `evidence/` | Reference CSV files, aggregate verification, calculation descriptions, and feature schema |
| `followup/`, `followup_power/`, `calibration_size/` | Independent test, pilot planning and development-only calibration measurements |
| `SHA256SUMS` | Integrity manifest for the extracted package |

| Paper result | Evidence or regenerated output |
|---|---|
| Figure 1 and Table 1 | Study protocol and comparison of related tasks in the paper |
| Figure 2 and Table 2 | `contrasts.csv` and `block_effects.csv` from the primary run |
| Figure 3 and Tables 3–4 | `quota.csv`, `transitions.csv`, `overlap.csv` and `bit_errors.csv` |
| Figure 4 and Table 5 | `panel_scores.csv`, `path_scores.csv` and `reliability.csv` |
| Figure 5 and Table 10 | `cached_contrasts.csv`, `cost_table.csv`, `timing_attempts.csv`, `timing_completion.csv` and `stress_budgets.csv` |
| Figure 6 and Tables 6–7 | `audit_followup.pdf`, `followup_tables.tex`, `contrasts.csv` and `timing.csv` from the independent test |
| Table 8 | `state_replacement.csv` and the separate exploratory results in `exploration.csv` |
| Table 9 and primary sample-size planning | `contrasts.csv`, `power.csv` and `selection.csv` |
| Tables 11–12 | `ablation.csv`, `policy_sensitivity.csv` and `stress_queue_summary.csv` |
| Table 13 | `worked_queue.csv`, `worked_outcomes.csv` and `parameters.json` |
| Table 14 | `fits.csv`, `summary.csv` and `timing_summary.csv` from the calibration analysis |
| Follow-up sample-size planning | `planning_inputs.npz`, `power_grid.csv` and `decision.json` |

In the earlier experiment, replacing the simulated penultimate state with an observation reduced raw Brier loss within a frozen transition model by 0.007327 on short paths and 0.010023 on long paths. That experiment involved a separate roster of 4,640 source groups. We use it to motivate the later direct prediction experiment.

## 7. Scope and limitations

- The experiment covers one MBRS checkpoint, one resolution, one payload length, and one codec implementation. The held-out sequences use the same JPEG operators as the established sequences.
- We reconstruct estimates from measured states, unsigned margins, bit-change counts, and outcomes. The package excludes photographs, watermarked images, reference payloads, private access logs, source identifiers, and the MBRS network weights. Reproduction starts from recorded measurements. It does not regenerate images or retrain MBRS or the recurrent models.
- Shared path prefixes can reveal some shorter-path outcomes retrospectively. The checks reconstruct S and U separately for each path without cross-path observations, bit-change counts, or final outcomes.
- The time-budget analysis reaggregates recorded measurements under the tested conditions. It does not measure throughput on another machine.
