# EHSS experimental reproducibility package

Numerical code, input geometries, recorded experimental data, and offline analysis
for *Efficient CPU Evaluation of Molecular Exact Hard-Sphere Scattering*.
The calculation combines analytical atom–sphere intersections, a BVH nearest-hit
search, scrambled Sobol incidence, and a sampled unresolved-contribution bound.
Molecular coordinates remain fixed during each estimate; incident directions are
sampled over the sphere. All calculations use the specified elastic/specular
helium model.

Authors: Minsu Kim, Minwook Hwang, and Jongcheol Seo, POSTECH.
Corresponding author: jongcheol.seo@postech.ac.kr.

## Calculate EHSS from XYZ

Python 3.11–3.13 is supported. From a checkout:

```sh
python -m pip install -e ".[test]"
python ccs.py examples/ccs/water.xyz --rays 4096 --repeats 3 --max-collisions 4096 --output results/water
python ccs.py --help
python -m pytest
```

The output directory must be new. `results.json` records seeds, radii, numerical
results, collision histograms, sampled residual bounds, and internal timers;
`summary.csv` gives one row per input frame. An installed `ccs-xyz` command is
also available. The default ray count is a starting configuration, **not an
accuracy guarantee**. See [the CLI and protocol guide](docs/CALCULATION.md).

## Reproduce the recorded analyses

```sh
python tools/verify_repository.py
python tools/prepare_evidence.py --output work/evidence
python tools/reproduce.py --workspace work/evidence
```

These commands verify and extract the data-only archives, then recompute the
main numerical analyses without launching IMoS or a new scattering campaign.
See [reproduction instructions](docs/REPRODUCIBILITY.md) for individual analyses,
new numerical runs, input selection, and exact sampling/collision-cap protocols.

## Evidence retained

| Experiment | Recorded scope |
| --- | --- |
| Native controls | Six development structures; exhaustive/BVH search crossed with IID/Sobol sampling |
| Primary external comparison | 1CRN and 1LYZ; frozen 1% and 0.5% targets; 20 new estimates per condition |
| Additional external comparison | 18 structures; 20 new estimates per method/structure at 2%; five paired timing blocks |
| Fixed-budget screen | All 18 inputs, four ray budgets, ten three-block estimates per cell |
| Large assemblies | Five inputs with 111,630–402,545 atoms; cap-256 diagnostic and cap-4,096 follow-up; independent reference seeds and 25 process timing trials |

IMoS 1.13 is the only external implementation directly benchmarked. Among the
15 additional structures for which both methods met the 2% RMSE criterion,
IMoS/our median complete-process time ratios ranged from 2.58 to 14.55, with a
median of 2.90. Uncertain outcomes remain in the records and are excluded from
that qualified comparison.

At 12,288 trajectories per estimate, the five larger assemblies had median
internal calculation times of 0.192–0.745 s and complete-process times of
4.44–6.29 s. Internal calculation includes fresh geometry preparation; process
latency additionally includes startup, warmup, input handling, and output.
These assemblies were not benchmarked against IMoS. See
[timing definitions and evidence mapping](docs/EVIDENCE.md).

## Repository contents

| Location | Purpose |
| --- | --- |
| `src/ehss/`, `ccs.py`, `tests/` | Standalone EHSS calculation, numerical controls, and software checks |
| `data/inputs/` | Standardized XYZ inputs for the 18-structure panel |
| `data/benchmark/` | Numerical summaries and run-level comparison data |
| `data/evidence/` | Data-only archives; no nested source/deployment packages |
| `data/protocols/`, `data/provenance/` | Locked extension protocols, record hashes, historical provenance |
| `analysis/`, `tools/` | Offline statistics, integrity verification, and numerical replay |
| `validation/` | Actual verification receipts for this distribution |

The submitted manuscript and figure assets are distributed separately. This
repository contains only the EHSS experiment reproduction package.

## Distribution and timing provenance

Version 0.2.0 separates the EHSS dependency set into the `ehss` namespace.
Selected numerical primitives were extracted from the historical implementation
and checked with matched-ray migration tests. This is **not a byte-identical
copy of the historical software environment**. In particular, imports and
initialization have changed. Recorded timings remain measurements of their
original runs and must not be relabeled as timings of this reorganized package.

Raw numerical records retain their original bytes, including legacy diagnostic
fields and historical source-hash labels needed to interpret the experiments.
Historical hash-label consistency is distinguished from verification of source
bytes that are not redistributed. New archive manifests verify every retained
record. No manuscript claim is inferred from an untested software comparison or
from atom count alone.

See [RIGHTS.md](RIGHTS.md). IMoS and MATLAB Runtime are not included. A vendor
rerun requires a separately obtained compatible installation. This update does
not change the repository's visibility or grant a new software license.
