"""Distinguish retained-byte integrity from historical source-hash metadata."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
LEDGER=ROOT/'provenance/historical_hashes.json'
MANIFEST=ROOT/'provenance/record_manifest.json'

def historical_digest(path):
    path=Path(path).resolve()
    if path.is_file():return hashlib.sha256(path.read_bytes()).hexdigest()
    # The omitted code is not being verified. This lookup only checks consistency
    # of historical hash labels recorded in designs and run manifests.
    key=path.relative_to(ROOT.resolve()).as_posix()
    ledger=json.loads(LEDGER.read_text(encoding='utf-8'))
    if key not in ledger and '/src/' in key:
        key=key[key.index('/src/')+1:]
    if key not in ledger:raise FileNotFoundError(f'Neither retained file nor recorded historical digest: {key}')
    log=ROOT/'historical_lookup_log.json'
    used=json.loads(log.read_text()) if log.exists() else []
    if key not in used:used.append(key);log.write_text(json.dumps(sorted(used),indent=2),encoding='utf-8')
    return ledger[key]

def verify_records(root=ROOT):
    root=Path(root)
    rows=json.loads(MANIFEST.read_text(encoding='utf-8'))['benchmark']
    generated={
        'output/imos113_stage_c_20260913/stage_c_summary.json',
        'output/ehss_native_ablation_20260913/summary.json',
        'output/ehss_publication_panel_20260913/own_holdout_v1/analysis.json',
        'output/ehss_publication_panel_20260913/references_v1/audit.json',
        'output/imos113_stage_d_20260913/stage_d_summary.json',
        'output/imos113_stage_e_20260913/stage_e_summary.json',
        'output/imos113_stage_f_recovery_20260913/completion_audit.json',
        'output/imos113_stage_g_20260914/stage_g_summary.json',
        'output/ehss_sampling_convergence_20260913/analysis.json',
        'output/ehss_sampling_convergence_20260913/provenance.json',
        'output/ehss_sampling_convergence_20260913/source_observations.json'}
    for name,expected in rows.items():
        if name in generated:continue
        p=root/name
        if not p.is_file():raise FileNotFoundError(name)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=expected['sha256']:raise ValueError(f'Retained record changed: {name}')
    return len(rows)
