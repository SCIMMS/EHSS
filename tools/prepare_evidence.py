"""Extract data-only records and offline analyses into a fresh workspace."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,zipfile,shutil
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'work/evidence')
    args=p.parse_args();dest=args.output.resolve()
    if dest.exists():p.error('Choose a new output directory; existing results are preserved')
    manifest=json.loads((ROOT/'data/provenance/record_manifest.json').read_text())
    archives=[('benchmark_records.zip',manifest['benchmark'],dest)]+[(k+'.zip',v,dest/'extension') for k,v in manifest['extensions'].items()]
    for archive,entries,base in archives:
        with zipfile.ZipFile(ROOT/'data/evidence'/archive) as z:
            assert set(z.namelist())==set(entries) and len(z.namelist())==len(entries)
            for name in z.namelist():
                n=PurePosixPath(name);target=(base/name).resolve()
                if n.is_absolute() or '..' in n.parts or ':' in name or '\\' in name or not target.is_relative_to(dest):raise ValueError('Unsafe archive path')
                b=z.read(name)
                if len(b)!=entries[name]['bytes'] or hashlib.sha256(b).hexdigest()!=entries[name]['sha256']:raise ValueError(f'Integrity mismatch: {name}')
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
    shutil.copytree(ROOT/'analysis',dest/'scripts',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'data/provenance',dest/'provenance')
    for p in (ROOT/'data/protocols').iterdir():shutil.copy2(p,dest/'extension/ehss_pilot'/p.name)
    (dest/'docs').mkdir(exist_ok=True)
    print(f'Extracted and verified data records in {dest}. No simulation or vendor execution was started.')

if __name__=='__main__':main()
