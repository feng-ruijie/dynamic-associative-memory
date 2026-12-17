"""Dispatch independent author evaluator processes. No cross-dialogue state."""
import os
from pathlib import Path
import subprocess
import sys
from ds_core import RUN,assigned,now

if __name__=='__main__':
    key=sys.stdin.buffer.readline()
    tasks=[]
    for ns in assigned('review'):
        assert ns in ('conv-42','conv-49')
        if (RUN/'amem'/ns/'answers.json').exists():
            continue
        tag=ns.replace('conv-','')
        attempt=os.getpid()
        target=RUN/'logs'/f'amem-{tag}-{attempt}.log'
        with target.open('xb') as stream:
            proc=subprocess.Popen([sys.executable,'-uB','-c',
                'import ds_core,runpy,sys; ds_core.assigned=lambda _: [sys.argv[1]]; '
                'runpy.run_path(str(ds_core.RUN/"amem.py"),run_name="__main__")',ns],
                stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT)
            proc.stdin.write(key)
            proc.stdin.close()
            tasks.append((proc,target))
            print(now(),ns,proc.pid,target.name,flush=True)
    for p,f in tasks:
        f.with_suffix('.exit').write_text(str(p.wait()))
    sys.exit(int(any(p.returncode for p,f in tasks)))
