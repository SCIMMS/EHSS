"""Recompute archived statistical results without new scattering or vendor runs."""
from pathlib import Path
import argparse,subprocess,sys,json,time
NAMES=['analyze_imos113_stage_c','analyze_ehss_native_ablation','analyze_ehss_panel_own_holdout',
 'audit_ehss_panel_references','analyze_imos113_stage_d','analyze_imos113_stage_e',
 'audit_imos113_stage_f_completion','analyze_imos113_stage_g','analyze_ehss_sampling_convergence','analyze_extensions']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=Path('work/evidence'));a=p.parse_args()
    root=a.workspace.resolve()
    if not (root/'scripts/analyze_extensions.py').is_file():p.error('Extract the evidence package first')
    logs=root/'reproduction_logs';logs.mkdir(exist_ok=True);results=[]
    for name in NAMES:
        start=time.perf_counter()
        with (logs/(name+'.txt')).open('w',encoding='utf-8') as f:
            proc=subprocess.run([sys.executable,'-X','utf8',str(root/'scripts'/(name+'.py'))],cwd=root,stdout=f,stderr=subprocess.STDOUT)
        results.append(dict(analysis=name,exitcode=proc.returncode,elapsed_s=time.perf_counter()-start))
        (logs/'status.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(name,'PASS' if proc.returncode==0 else 'FAIL',flush=True)
        if proc.returncode:raise SystemExit(f'See {logs/(name+".txt")}')
    print('All ten offline analyses passed. No new scattering or vendor execution.')

if __name__=='__main__':main()
