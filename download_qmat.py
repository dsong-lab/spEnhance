import argparse, hashlib, json, os, urllib.request
from pathlib import Path
COMMIT = '2fe49c2d2f90f19a02bda2856ff225ccd2b3c12a'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory', type=Path)
    a = ap.parse_args()
    records = json.loads((Path(__file__).parent / 'qmat_resources.json').read_text())
    a.directory.mkdir(parents=True, exist_ok=True)
    for r in records:
        target = a.directory / r['name']
        if target.exists():
            h = hashlib.sha256(target.read_bytes()).hexdigest()
            if h != r['sha256']:
                raise FileExistsError(f'Existing file differs: {target}')
            print('Verified existing', target)
            continue
        temp = target.with_suffix(target.suffix + '.part')
        if temp.exists():
            raise FileExistsError(temp)
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(r['url']) as response, temp.open('xb') as f:
                while (block := response.read(1024 * 1024)):
                    h.update(block)
                    f.write(block)
            if h.hexdigest() != r['sha256']:
                raise ValueError(f'SHA256 mismatch: {target}')
            os.link(temp, target)
            temp.unlink()
            print('Downloaded and verified', target)
        except BaseException:
            if temp.exists():
                temp.unlink()
            raise
    print('Use --qmat', a.directory / 'qmat.npz', '(split parts are loaded automatically)')
if __name__ == '__main__':
    main()
