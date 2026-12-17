"""Create an immutable export of experiment files, never the process environment."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

root=Path(__file__).resolve().parent
name=sys.argv[1]
assert re.fullmatch(r'[a-z0-9-]+',name)
full=name.startswith('final')
patterns=['*.py','registrations/*','cohort.json','protocol.json','sources/*.py','judge/rubric.json',
          'project/**','lightmem/**','receipts/project/**','receipts/lightmem/**','errors/**',
          'logs/segment.*','logs/lightmem-*','logs/project-*']
if full:
    assert (root/'judge/graded.json').exists()
    assert not json.loads((root/'funds.json').read_bytes())['reserved']
    patterns.extend(['funds.json','receipts/amem/**','receipts/judge/**','amem/**','judge/**',
                     'logs/amem-*','logs/review-*','logs/judge-*','logs/manager2.log','control/*.dispatched'])
items=set()
for glob in patterns:
    if glob.endswith('/**'):
        seq=(root/glob[:-3]).rglob('*')
    else:
        seq=root.glob(glob)
    items.update(f for f in seq if f.is_file() and not f.is_symlink() and f.name!='.lock'
                 and f.suffix not in ('.pyc','.tmp','.pid'))

def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        while chunk:=stream.read(1<<20):
            h.update(chunk)
    return h.hexdigest()

manifest={}
for f in sorted(items):
    assert f.resolve().is_relative_to(root)
    if f.suffix in ('.log','.txt','.json','.py','.jsonl'):
        if re.search(rb'(?i)(?:sk-[0-9a-f]{30,}|Authorization:\s*Bearer\s+[a-z0-9_-]{18,})',f.read_bytes()):
            raise RuntimeError('Possible credential in export. File excluded: '+f.name)
    manifest[f.relative_to(root).as_posix()]=digest(f)
mf=root/(name+'-manifest.json')
with mf.open('x',encoding='utf8') as f:
    json.dump(manifest,f,indent=2)
archive=root/(name+'.tar.gz')
with tarfile.open(archive,'x:gz',compresslevel=3) as tar:
    for p in (*manifest,mf.name):
        tar.add(root/p,arcname=p,recursive=False)
print('Export',len(manifest),archive.stat().st_size,digest(archive),flush=True)
