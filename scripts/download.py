"""Download only pinned model data. Verify every file before using it."""
from pathlib import Path
import json,hashlib,subprocess,concurrent.futures,sys
ROOT=Path(__file__).resolve().parents[1]
def fetch(pair):
    folder, item = pair
    repo, name, sha, sz = (item[k] for k in ('repo','name','sha256','size'))
    target=ROOT/'models'/folder/name
    target.parent.mkdir(parents=True,exist_ok=True)
    def ok(p):
        if not p.is_file() or p.stat().st_size!=sz: return False
        with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()==sha
    if ok(target): return
    part=target.with_suffix(target.suffix+'.part')
    print('fetch', folder,name, sz,flush=True)
    for rev in (item['revision'],'master'):
        url=f'https://modelscope.cn/models/{repo}/resolve/{rev}/{name}'
        result=subprocess.run(['curl','--proto','=https','--proto-redir','=https','-fLsS','--connect-timeout','15','--max-time','900','--retry','2','-o',str(part),url])
        if result.returncode==0 and ok(part):
            part.replace(target)
            print('verified',folder,name,flush=True)
            return
    raise RuntimeError(f'Download failed or file changed: {folder}/{name}')
if __name__=='__main__':
    lock=json.loads((ROOT/'resources/models.json').read_text())
    jobs=[(d,x) for d,files in lock.items() for x in files if not sys.argv[1:] or d in sys.argv[1:]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool: list(pool.map(fetch,jobs))
