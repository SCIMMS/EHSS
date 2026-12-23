# EHSS experimental reproducibility package

*Accelerating Exact Hard-Sphere Scattering Calculations for Collision Cross Sections*

A helium atom can strike a molecular surface more than once. In the fixed-ion
model, its incident direction and impact position determine the entire path.
The code follows successive reflections to measure how much forward momentum
the helium atom loses. The calculations compare surfaces with nearly equal
projected area and test the numerical cost of evaluating the cross section.

**[Download the revised data and Supporting Information](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/EHSS_R1_Data_20261223_v11.zip)**
([release notes](https://github.com/SCIMMS/EHSS/releases/tag/r1-data-20261223-v11), [checksum](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/EHSS_R1_Data_20261223_v11.zip.sha256)).
[Supporting Information (PDF)](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf) · [Cavity data and scripts (ZIP)](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/EHSS_Cavity_Data.zip) · [Checksums for all downloads](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SHA256SUMS.txt)

Data release 11 includes the revised SI (v33), the cavity data and the verification script.
With the original benchmark archive, the script also checks the IMoS internal
times for 1RYP and 1BMF at three common ray counts ([timing definitions](docs/EVIDENCE.md#timing-scopes)).
[SI S7](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=18) explains the physical bounds in Section 4.5.
[SI S6](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=14) gives the stopping criteria used in Section 4.6.
[SI S8–S9](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=21) support the comparisons in Section 4.7.

[Section S4](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=9) lists the incident-ray counts for the two
programs in Table 3. [Section S7](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=17) compares fixed
and adaptive reflection limits and follows the unresolved 1RYP paths to escape.
[Section S10](https://github.com/SCIMMS/EHSS/releases/download/r1-data-20261223-v11/SI_R1.pdf#page=29) describes how a bounding volume hierarchy
finds the nearest triangular face on each surface before and after smoothing.
See the [guide to the evidence](docs/EVIDENCE.md) for the underlying records.

The [result index](data/revision/result_index.csv) uses the twelve sections of
the revised SI. File paths in the index are relative to the extracted data
folder. The original benchmark remains available at
[commit f007126b](https://github.com/SCIMMS/EHSS/tree/f007126b7468cdf4632222193e0bc61368143f10).

Authors: Minsu Kim, Minwook Hwang, and Jongcheol Seo, POSTECH.
Corresponding author: jongcheol.seo@postech.ac.kr.

## Calculate EHSS from XYZ

Python 3.11–3.13 is supported. From a checkout, run the following commands.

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

## Original benchmark

| Experiment | Recorded scope |
| --- | --- |
| Native controls | Six test structures, two search methods and two ways of sampling incident rays |
| Primary external comparison | 1CRN and 1LYZ; frozen 1% and 0.5% targets; 20 new estimates per condition |
| Additional external comparison | 18 structures; 20 new estimates per method/structure at 2%; five paired timing blocks |
| Fixed-budget screen | All 18 inputs, four ray budgets, ten three-block estimates per cell |
| Large assemblies | Five inputs with 111,630–402,545 atoms; cap-256 diagnostic and cap-4,096 follow-up; independent reference seeds and 25 process timing trials |

For the original time comparison with IMoS 1.13, we used the
15 additional structures for which both methods met the 2% relative root-mean-square error criterion.
IMoS/our median complete-process time ratios ranged from 2.58 to 14.55, with a
median of 2.90. Uncertain outcomes remain in the records and are excluded from
that qualified comparison.

At 12,288 trajectories per estimate, the five larger assemblies had median
internal calculation times of 0.192–0.745 s and complete-process times of
4.44–6.29 s. Internal calculation includes fresh geometry preparation; process
latency additionally includes startup, warmup, input handling, and output.
These five-run timing tests concern our implementation alone.

## Revised comparisons

The [additional records](data/revision/result_index.csv) include two independent
comparisons with IMoS for 9OAD, 5GM6 and 7QO5. Each comparison used 20 runs
per program and assembly. Times cover the entire process from launch to exit.

| Incident rays per calculation, IMoS / this code | Ratio of median total times, IMoS / this code | Both met the 2% criterion |
| --- | --- | --- |
| 12,288 / 12,288 | 14.40–15.52 | 9OAD |
| 24,576 / 12,288 | 26.00–28.62 | All three |

At equal counts the two programs sampled different incident conditions.
For 5GM6 and 7QO5 the IMoS error intervals crossed 2%. IMoS reached its
array limit for 4V6X and 5TGM. The checks with EHSSrot on these two assemblies
measure numerical accuracy only. See the [evidence guide](docs/EVIDENCE.md)
for the corresponding records.

After extracting the archive, run `python -B verify_release.py verification.json`
from the extracted folder with Python 3.11–3.13, NumPy and SciPy. This checks
the file inventory and recomputes the reported comparisons from the recorded
runs. Additional instructions for numerical replays are in
`additional/README.md` inside the archive.

## Repository contents

| Location | Purpose |
| --- | --- |
| `src/ehss/`, `ccs.py`, `tests/` | Standalone EHSS calculation, numerical controls, and software checks |
| `data/inputs/` | Standardized XYZ inputs for the 18 additional structures |
| `data/revision/` | Revised data index, release address and file digests |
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
