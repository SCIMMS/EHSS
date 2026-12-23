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

## Additional evidence in the [revised data archive](https://github.com/SCIMMS/EHSS/releases/tag/r1-data-20261223-v11)

The revised manuscript separates the surface and opening bounds (Section 4.5)
from the checks on a finite sample (Section 4.6). Section 4.7 applies
the accuracy checks to five large assemblies. In Figure 2b, “Flattening”
refers to the change in the cross section of the six-helix DNA bundle as
its end view changes from nearly circular to flattened.

The [result index](../data/revision/result_index.csv) uses paths relative to
the extracted archive. Its benchmark index pins the original inputs and code
to [version 0.2.0](https://github.com/SCIMMS/EHSS/tree/f007126b7468cdf4632222193e0bc61368143f10).

| SI | Physical or numerical question | Files inside the archive |
| --- | --- | --- |
| S4, Table 3 | Which incident-ray counts did calibration select? | `benchmark/stage_c_summary.json` under `accuracy[].selected.rays` |
| S4 | What changes when IMoS removes interior atoms? | `S5/results/` and `S5/README.md` |
| S5 | How much time is spent starting each process? | `additional/Analysis_records/S05_batch/` |
| S6, Table S7 | How close was the CCS to the independent reference at stopping? | `tables/Table_S7.csv` and the two Table S7 entries in `result_index.csv` |
| S7 | How much do long paths contribute? | `additional/Analysis_records/S07_reflections/` |
| S7, Figure S4 | How does the size of the opening affect long paths? | `cavity/Figure_S4.csv`, `cavity/figure.py` and `cavity/trace_cavity.py` |
| S7, 1RYP | Which long paths crossed the central void? | `cavity/1RYP_paths.csv` and `cavity/1RYP_replay.csv` |
| S8–S9 | How accurate and fast are the large-assembly calculations? | `additional/Analysis_records/S09_IMoS/`, `records/imos/` and Tables S10–S14 |
| S9 | What changes when the two implementations use the same incident rays? | `additional/Analysis_records/S09_5TGM/` and Table S15 |
| S10 | How does smoothing affect repeat contacts at nearly constant mean projected area? | `figures/Figure_3/`, `S22_surface/` and `additional/Analysis_records/S10_surface/` |
| S11 | How do hydrogen, DNA shape and contact distances change momentum transfer? | Tables S21–S23, Figure S5 and the associated inputs and replicates |

[Section S4](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=9) gives the selected counts in Table 3.
At the two relative RMSE targets, IMoS used 16–32 times as many rays as our
code. The time ratios in Table 3 include the cost of starting each program.

[Section S10](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=29) describes the nearest-face search in
`S22_surface/source/run_surface_comparison.py`. In Table S19, Δf describes
the change in the fraction of hits reaching a second contact and Δb describes
the change in mean additional transfer on those paths. Their contributions
to the change in L/PA are recorded as `frequency_term_pp` and `angle_term_pp`
in `S22_surface/subsequent_decomposition.csv`.

[Table S7](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=15) separates accuracy at stopping
from the fraction of intervals containing a reference value. All 56 molecular
estimates were within 0.5% of their independent reference means. The intervals
contained the corresponding means in 55 trials. The isolated sphere is a
separate control.

[Section S7](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=18) distinguishes mean projected area from
the sum of individual surface projections averaged over directions. Projected
patches can overlap on a nonconvex surface. The latter sum counts each patch,
which gives the surface term in the bound on long paths. Equation 8 uses
the first three contacts as an example. Each set of contacts carries the
same weight, and a point and incoming direction identify a unique contact
order. Equation 5 uses the area weights of unresolved rays to check a
particular sample.
[Figure S4](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=19) follows 622,592 trajectories across six openings.
The [separate ZIP](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/EHSS_Cavity_Data.zip) contains the same files as `cavity/`
in the complete archive.

For the 360 runs in [Section S7](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=17), the largest
actual omission under the adaptive limit was 0.03873% of the completed CCS.
Use rows where `cap` equals `actual_stop` in `production_fixed_caps.csv`.
In the separate 1RYP test, tracing the eight Table S16 samples with a limit
of 65,536 reflections resolved all 22 paths still pending at 4,096.

For 1RYP, the 273 paths with more than 1,024 reflections account for 17.22%
of all contacts. Contacts beyond the first 1,024 on each of these paths
account for 9.08% of all contacts. The paths contribute 0.01862% of the CCS.
The central sphere identifies visits to the interior without assigning an
opening area to the molecule.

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

For Table 3, each of 20,000 resamples draws ten timing blocks with
replacement and keeps both programs together in each block (SI S5).
The 2.5th and 97.5th percentiles of the ratios of median total times
give the reported interval.

The separate comparison of 1RYP and 1BMF uses IMoS internal times only.
In the extracted data release, run the following command with a local copy
of the [original benchmark archive](https://github.com/SCIMMS/EHSS/blob/f007126b7468cdf4632222193e0bc61368143f10/data/evidence/benchmark_records.zip).

```sh
python -B verify_release.py verification.json --benchmark /path/to/benchmark_records.zip
```

| Calibration round | Incident rays | 1BMF (s) | 1RYP (s) | 1RYP / 1BMF |
| --- | ---: | ---: | ---: | ---: |
| D | 24,576 | 22.63 | 46.66 | 2.06 |
| E | 98,304 | 90.41 | 188.27 | 2.08 |
| F | 393,216 | 356.26 | 731.19 | 2.05 |

Each cell reports the median of eight runs with `Simplify = 0`. Ratios
use unrounded medians. The atom-count ratio was 2.19. Both size and shape
varied between structures. In the independent test, the 95% interval for
the relative RMSE of IMoS on 1BMF spanned 2% (Table S4), so Figure 6
excludes 1BMF.

The speed comparisons between programs use complete-process times on the same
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

At 3,072 incident rays and a limit of 256 reflections, the relative RMSE
intervals crossed 2% for 1CLL and 1W0O. Both outcomes were uncertain.
For 1RYP the bound on the missing CCS exceeded 0.2%. These results refer to
the fixed-count test in Table S6.
