"""Verify the EHSS distribution and every member of its data-only archives."""
from pathlib import Path,PurePosixPath
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    manifest=json.loads((ROOT/'REPOSITORY_MANIFEST.json').read_text(encoding='utf-8'))['files']
    for n,e in manifest.items():
        p=(ROOT/n).resolve()
        assert p.is_relative_to(ROOT.resolve()) and p.is_file(),n
        assert p.stat().st_size==e['bytes'] and digest(p)==e['sha256'],n
    rm=json.loads((ROOT/'data/provenance/record_manifest.json').read_text())
    archives={'benchmark_records.zip':rm['benchmark'],**{k+'.zip':v for k,v in rm['extensions'].items()}}
    count=0
    for name,records in archives.items():
        with zipfile.ZipFile(ROOT/'data/evidence'/name) as z:
            assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(records)
            for n in z.namelist():
                p=PurePosixPath(n)
                assert not p.is_absolute() and '..' not in p.parts and ':' not in n and '\\' not in n,n
                assert p.suffix.lower() in {'.json','.csv','.txt','.cla','.xyz','.npz','.pdb','.cif','.sha256','.xml','.mfj'},n
                b=z.read(n);expected=records[n]
                assert len(b)==expected['bytes'] and hashlib.sha256(b).hexdigest()==expected['sha256'],n
                count+=1
    print(f'Verified {len(manifest)} distributed files and {count} data-only archive members. No calculations executed.')

if __name__=='__main__':main()
