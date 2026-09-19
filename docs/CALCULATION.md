# EHSS calculation and sampling protocols

The CLI reads standard, nonperiodic XYZ files with element symbols and coordinates.
The first frame is selected unless `--frame` or `--all-frames` is supplied.
Multiple files and quoted wildcard patterns are accepted. Every selected frame
is prepared independently, and supplied atoms are retained unless hydrogen
exclusion is explicitly requested.

```sh
python ccs.py "data/inputs/evaluation18/*.xyz" --rays 4096 --repeats 3 --max-collisions 4096 --threads 1 --output results/panel
```

Distances are in angstrom by default; `--units nm` converts coordinates.
Collision radii are atomic radii plus the probe radius, default 1.4 Å. C/N/O/S
bare radii are 1.70/1.55/1.52/1.80 Å. The extension phosphorus radius is 1.80 Å.
`--radii-json` overrides bare atomic radii. Results are in Å². Charged-particle
potentials and thermal accommodation are outside this hard-sphere model.

`--rays` is a power-of-two number **per block**. With three repeats, total
trajectories are three times that value. Increasing rays reduces sampling
variability; increasing `--max-collisions` addresses paths that remain unresolved.
The sampled tail bound controls omitted contributions within the traced sample,
not the incident-sampling error or physical-model error. Replicate SD/SEM is not
an RMSE certificate. Atom count alone does not determine the budget needed for
a new geometry; use repeated pilots and an adequate higher-budget reference.

The public CLI uses a fixed cap and seed stride 104,729. The external-comparison
protocol in `ehss.protocol` instead uses three pooled blocks, stride 10,007, and
the documented cap-extension rule. Merely matching `--rays` does not reproduce
the external benchmark settings. See [reproduction instructions](REPRODUCIBILITY.md).

The CLI's internal calculation timer includes a new BVH, ray generation,
tracing, and readout. It excludes imports, separate warmup, input parsing, and
output serialization. Complete-process time must be measured externally from
launch to natural exit. Existing code caches do not imply a cold-start benchmark.

The engine keeps molecular coordinates fixed during each estimate and samples
incident directions over all orientations. Here, “fixed geometry” does not mean
a single incident direction or a requirement for static compilation.
