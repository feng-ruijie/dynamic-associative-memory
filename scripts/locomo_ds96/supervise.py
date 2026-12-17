"""Keep authorization in memory only. Dispatch registered jobs in this run directory."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import requests

root=Path(__file__).resolve().parent
control=root/'control'
logs=root/'logs'
tz=dt.timezone(dt.timedelta(hours=8))


def start():
    os.umask(0o077)
    token=sys.stdin.buffer.readline().strip()
    if not token:
        raise ValueError('Missing API credential')
    session=requests.Session()
    # SCNet routes outbound HTTPS through the platform's configured proxy.
    session.trust_env=True
    headers={'Authorization':'Bearer '+token.decode('ascii')}
    res=session.get('https://api.deepseek.com/user/balance',headers=headers,timeout=30,allow_redirects=False)
    if res.status_code!=200:
        print('Balance endpoint HTTP',res.status_code,flush=True)
        return 1
    v=res.json()
    print('Available:',v.get('is_available'), 'CNY budget >= 20:',
          any(t.get('currency')=='CNY' and float(t['total_balance'])>=20 for t in v['balance_infos']),flush=True)
    if not v.get('is_available'):
        return 1
    res=session.get('https://api.deepseek.com/models',headers=headers,timeout=30,allow_redirects=False)
    if res.status_code!=200 or 'deepseek-flash' not in {m['id'] for m in res.json()['data']}:
        print('Flash unavailable',res.status_code,flush=True)
        return 1
    print('READY deepseek-flash',dt.datetime.now(tz),flush=True)
    active={}
    idle=time.monotonic()
    allowed={'amem','project','lightmem','judge','prepare','review'}
    while True:
        for k,p in list(active.items()):
            if p.poll() is not None:
                (logs/(k+'.exit')).write_text(str(p.returncode))
                print(dt.datetime.now(tz),k,'exit',p.returncode,flush=True)
                del active[k]
        if active:
            idle=time.monotonic()
        elif (control/'finish').is_file() or time.monotonic()-idle>3600:
            return 0
        for path in sorted(control.glob('*.start')):
            k=path.stem
            part=k.split('-')[0]
            if part not in allowed or not k.replace('-','').isalnum():
                raise ValueError('Invalid job name')
            if any(n.split('-')[0]==part for n in active):
                continue
            script=root/(part+'.py')
            frozen=path.read_text().strip()
            if hashlib.sha256(script.read_bytes()).hexdigest()!=frozen:
                raise RuntimeError('Requested program changed')
            with (logs/(k+'.log')).open('xb') as log:
                path.rename(path.with_suffix('.dispatched'))
                p=subprocess.Popen([sys.executable,'-uB',str(script)],stdin=subprocess.PIPE,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                p.stdin.write(token+b'\n')
                p.stdin.close()
                active[k]=p
                (logs/(k+'.pid')).write_text(str(p.pid))
                print(dt.datetime.now(tz),k,'started',p.pid,flush=True)
        time.sleep(2)


if __name__=='__main__':
    sys.exit(start())
