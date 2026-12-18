# Evidence and timing definitions

| Manuscript evidence | Reproduction source |
| --- | --- |
| Native traversal/sampling controls | Extracted `output/ehss_native_ablation_20260913/`, including cap bridge; `analyze_ehss_native_ablation.py` |
| Two-structure accuracy and timing | Extracted `output/imos113_stage_c_20260913/`; `analyze_imos113_stage_c.py` |
| Frozen 18-structure accuracy and timing | Extracted `output/imos113_stage_g_20260914/`; `analyze_imos113_stage_g.py` |
| Calibration and stricter-target history | Retained D/E/F, own holdout, and reference records; respective offline analyses |
| Convergence and MSE decomposition | `analyze_ehss_sampling_convergence.py`; original observations and finite-grid definitions |
| Fixed-budget structural variation | Extension `ehss_previous_panel_heterogeneity_v1`; `analyze_extensions.py` |
| Large-assembly accuracy, references, and timing | Extension cap-256 and cap-4,096 screens, `references_hi32`, and `timing_cap4096`; `analyze_extensions.py` |

`data/benchmark/final_accuracy.csv`, `process_summary.csv`, and `timing_blocks.csv`
provide convenient numerical views. The archives retain the raw numerical
evidence rather than only these summaries. Submitted figure images, captions,
manuscripts, and document-generation scripts are not part of this repository.

## Additional evidence in the [revised data archive](https://github.com/SCIMMS/EHSS/releases/tag/r1-data-20261218-v7)

The [result index](../data/revision/result_index.csv) uses paths relative to
the extracted archive. Its benchmark index pins the original inputs and code
to [version 0.2.0](https://github.com/SCIMMS/EHSS/tree/f007126b7468cdf4632222193e0bc61368143f10).

| SI | Physical or numerical question | Files inside the archive |
| --- | --- | --- |
| S4 | What changes when IMoS removes interior atoms? | `S5/results/` and `S5/README.md` |
| S5 | How much time is spent starting each process? | `additional/Analysis_records/S05_batch/` |
| S7 | How much do long paths contribute? | `additional/Analysis_records/S07_reflections/` |
| S7, Figure S4 | How does the size of the opening affect long paths? | `cavity/Figure_S4.csv`, `cavity/figure.py` and `cavity/trace_cavity.py` |
| S7, 1RYP | Which long paths crossed the central void? | `cavity/1RYP_paths.csv` and `cavity/1RYP_replay.csv` |
| S8–S9 | How accurate and fast are the large-assembly calculations? | `additional/Analysis_records/S09_IMoS/`, `records/imos/` and Tables S10–S14 |
| S9 | What changes when the two implementations use the same incident rays? | `additional/Analysis_records/S09_5TGM/` and Table S15 |
| S10 | How does smoothing affect repeat contacts at matched projected area? | `figures/Figure_3/`, `S22_surface/` and `additional/Analysis_records/S10_surface/` |
| S11 | How do hydrogen, DNA shape and contact distances change momentum transfer? | Tables S21–S23, Figure S5 and the associated inputs and replicates |

[Section S7](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261218-v7/SI_R1.pdf#page=17) describes two geometric bounds.
[Figure S4](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261218-v7/SI_R1.pdf#page=18) follows 622,592 trajectories across six openings.
The [separate ZIP](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261218-v7/EHSS_Cavity_Data.zip) contains the same files as `cavity/`
in the complete archive. The 1RYP calculation uses the central sphere as a
marker of visits to the interior. It does not estimate a molecular aperture.

In the IMoS records, select `equal12` for Table 5 or `prior24_12` for Table S14.
In both comparisons the accuracy interval uses 20 runs per program and 32
reference estimates. The ten-run screens in Table S12 hold the reference mean
fixed. The separate five-run timings in Table S13 are the source of Figure 7.

## Timing scopes

* **Tracing** is the recorded trace-call interval, including call-level checks,
  collision searches, reflections, and escape handling.
* **Internal calculation** includes fresh geometry preparation, source generation,
  tracing, and readout for the complete estimate.
* **Complete process** is measured from process launch to natural exit, including
  imports, initialization/warmup, input handling, computation, and output.

All reported external IMoS ratios compare complete-process times on the same
computer. Vendor internal timers have different endpoints and are not divided
by our internal times to claim a speedup. The additional-panel internal timing
summary uses accuracy runs, whereas its process summary uses separate paired
timing trials.

The large-assembly breakdown instead uses the same 25 timing trials for both
internal and complete-process measurements. `raw_timing_breakdown.csv` contains
the individual observations, and `timing_breakdown_summary.csv` contains medians.
Median component times are computed independently and need not add to a median
total. The input/validation and startup/output groups are residual differences
between timers, not separately instrumented operation costs. Warmup includes
initialization and first-call work; it is not a dedicated recompilation timer.

## Accuracy interpretation

The external comparisons jointly bootstrap run and reference replicates. The
extension screens use 10,000 bootstrap draws of complete job estimates,
conditional on a fixed reference mean. Their reference sampling uncertainty is
reported separately. A screen meets the criteria when the RMSE interval upper
endpoint is at most 2% and the maximum job-level pooled sampled-tail bound is at
most 0.2%. These are pointwise finite-workload decisions, not guarantees for new
structures or experimental gas-phase CCS.

The 1CLL/1W0O outcomes at the lowest panel budget concern the RMSE criterion;
1RYP concerns the residual collision-cap contribution. These mechanisms should
not be conflated. Structural predictors beyond atom count remain possible;
this dataset does not isolate a universal predictive relation.
