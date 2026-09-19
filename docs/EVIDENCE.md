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
