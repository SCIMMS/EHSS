# Reproduce the EHSS experiments

## Recorded statistics versus new calculations

Offline reproduction recomputes statistics from the original numerical results.
It does not require IMoS or repeat the experimental campaigns. New numerical
runs use the standalone EHSS package and may have different timing and
floating-point behavior across dependency versions. Historical environments are
recorded in each campaign; dependency compatibility ranges are not an exact
environment lock.

The external timing campaigns used a laboratory Intel Core i5-12400F, Windows,
one requested thread, and existing code caches. The extension used Python
3.12.14, NumPy 2.3.5, SciPy 1.18.1, Numba 0.67.0, and llvmlite 0.49.0, distinct
from the earlier recorded campaign environment. Do not divide timings from
different computers or differently scoped timers to claim acceleration.

## Verify and extract

From the repository root:

```sh
python -m pip install -e ".[test]"
python tools/verify_repository.py
python tools/prepare_evidence.py --output work/evidence
python tools/reproduce.py --workspace work/evidence
```

The extractor requires a new output directory, rejects unsafe member paths,
and checks every member against `data/provenance/record_manifest.json`.
Archives contain only data records. Each archive is below GitHub's individual
100 MiB file limit and uses ordinary Git, not an external LFS service.
The extracted evidence uses about 1.5 GiB; allow additional room for Git and
the numerical environment. No vendor binary is included.

`tools/reproduce.py` runs the following analyses sequentially and records their
exit status. Individual commands can also be run from `work/evidence`:

```sh
python scripts/analyze_imos113_stage_c.py
python scripts/analyze_ehss_native_ablation.py
python scripts/analyze_ehss_panel_own_holdout.py
python scripts/audit_ehss_panel_references.py
python scripts/analyze_imos113_stage_d.py
python scripts/analyze_imos113_stage_e.py
python scripts/audit_imos113_stage_f_completion.py
python scripts/analyze_imos113_stage_g.py
python scripts/analyze_ehss_sampling_convergence.py
python scripts/analyze_extensions.py
```

These routines may overwrite derived summaries in the extracted working copy.
The archives remain unchanged. For a pristine replay, extract to another new
directory. Numerical input integrity and design/seed assertions remain active.
Statistical helper functions preserve the original bootstrap procedures.

The source/deployment archives that previously accompanied the records are
not included. `historical_hashes.json` retains only hash labels consulted by the
offline analyses. These labels are compared for historical consistency, not
presented as fresh verification of absent code. Current distributed code and
retained data have separate integrity checks. Historical source identifiers in
raw designs and timing records refer to the software actually measured.

## Recompute an external-comparison estimate

The Stage C/G numerical protocol pools three Sobol blocks with seed stride
10,007. It starts at cap 512 and retraces the same rays at caps 1,024, 2,048,
and 4,096 when the sampled omitted contribution exceeds 0.05% of the computed
CCS. A final accuracy decision also applies the stated RMSE-dependent tail
guard. Input XYZ coordinates are used as archived, without a second translation.

Example, from the repository root after extraction:

```sh
python tools/replay_job.py --spec work/evidence/output/imos113_stage_g_20260914/returned/g_final_own_00.spec.json --limit 1 --output results/one_archived_job.json
```

Omit `--limit` to execute every job in that specification. Other archived specs
can be selected in the same way. This runs new trajectories and never changes
the original results. The output explicitly labels its new distribution scope;
new timings are not substituted into historical time ratios.

The native search/sampler controls use `ehss.ablation.NativeAblation` and
`incident_source`. Their archived designs list the exact geometries, seeds,
budgets, and collision caps. `tools/run_control.py` exposes those controls for
an explicit NPZ input, mode, sampler, ray count, and seed. The larger-structure
cap-4,096 results replace their earlier cap-64 rows; they are not extra independent
replicates. The vector-arithmetic and optional C++ kernels are controls, not
additional external comparators.

## Recompute extension estimates

The public CLI uses three independently evaluated blocks with stride 104,729
and a fixed collision cap. This is different from the pooled external-comparison
protocol. Each archived `runner_job.json` records the original command, seed,
ray count, and input hash; resolve its archived paths within the extracted data.

The locked protocols are in `data/protocols/` and copied to the extracted
extension directory. The 18-input screen fixes cap 256 and uses n = 1,024,
2,048, 4,096, and 8,192. Both large-assembly screens use n = 2,048, 4,096,
and 8,192; their caps are 256 and 4,096 respectively. All cells contain ten jobs
of three blocks. Large-assembly references use 32 estimates of 131,072 rays at
cap 4,096. The process timing cohort has five distinct seeds per input at
n = 4,096, three blocks, cap 4,096.

Converted XYZ files, input hashes, radius conventions, raw estimates, process
manifests, and protocol locks are retained. Raw mmCIF files are not in this
distribution; retrieval URLs and hashes are preserved. Reproducing the recorded
calculation uses the retained converted XYZ files. Conversion and gas-phase
model validation are different tasks.

## IMoS and limitations

Vendor `.cla` configurations, `.mfj` coordinates, `.txt` numerical outputs,
frozen selections, process records, and seed specifications are in the extracted
benchmark records. To rerun IMoS, obtain IMoS 1.13 and its compatible MATLAB
Runtime separately, then execute the archived configurations in that environment.
No automatic vendor installation or remote launcher is shipped here.

The original reports include failed attempts, recovered records, calibration,
and uncertainty, because those affect interpretation. Only the frozen final
cohorts define final RMSE results. Timing single/batch replays use paired seeds
and must not be counted as additional independent accuracy samples. Numerical
drag tensors were unavailable from the tested vendor output. No direct ranking
against another rotation-optimized EHSS program is supplied.

The archived 72-test receipt describes the original implementation. The current
distribution's tests and numerical migration checks have their own receipts in
`validation/`; they are not relabeled as the historical suite.
