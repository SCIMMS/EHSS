from pathlib import Path
import argparse, csv, hashlib, json, math, statistics
import numpy as np

def error_metrics(values, reference, reference_replicates, seed=9813):
    values = np.asarray(values, dtype=float)
    assert len(values) >= 2 and np.isfinite(values).all()
    e = (values - reference) / reference
    rmse = float(np.sqrt(np.mean(e * e)))
    bias = float(np.mean(e))
    pop_sd = float(np.std(e))
    assert math.isclose(rmse * rmse, bias * bias + pop_sd * pop_sd, rel_tol=1e-10, abs_tol=1e-20)
    rng = np.random.default_rng(seed)
    B = 20000
    v = values[rng.integers(len(values), size=(B, len(values)))]
    rr = np.asarray(reference_replicates, dtype=float)
    refs = rr[rng.integers(len(rr), size=(B, len(rr)))].mean(axis=1)
    br = np.sqrt(np.mean(((v - refs[:, None]) / refs[:, None]) ** 2, axis=1)) * 100
    return dict(rmse_pct=100 * rmse, bias_pct=100 * bias, sd_pct=100 * float(np.std(e, ddof=1)), rmse_95_bootstrap_pct=np.quantile(br, [0.025, 0.975]).tolist(), mean=float(values.mean()), sd=float(values.std(ddof=1)), repeats=len(values))
