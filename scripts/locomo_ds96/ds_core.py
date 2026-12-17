"""Single-pass, resumable DeepSeek API transport with a shared, fail-closed cost ledger."""
import contextlib
from datetime import datetime,timedelta,timezone
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
import time
import requests

ROOT=Path.cwd()
RUN=Path(__file__).resolve().parent
DATA=ROOT/'data/locomo/locomo10.json'
TZ=timezone(timedelta(hours=8))
BASE='https://api.deepseek.com'
MODEL='deepseek-flash'
UNIT=100000000
MAXIMUM=456000000
def now():
    return datetime.now(TZ).isoformat()
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def write(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.'+str(os.getpid())+'.'+str(threading.get_ident())+'.tmp')
    tmp.write_text(canonical(obj)+'\n',encoding='utf8')
    tmp.replace(p)


class Halt(BaseException):
    """Do not let an author fallback treat a transport problem as a model response."""


@contextlib.contextmanager
def ledger():
    path=RUN/'funds.json'
    with (RUN/'budget.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        value=read(path) if path.exists() else None
        yield value
        if value is not None:
            write(path,value)


def rates():
    t=datetime.now(TZ)
    # The registered run starts on a weekend. Reserve peak rate if approaching peak.
    return 2 if t.weekday()<5 and (8<=t.hour<12 or 13<=t.hour<18) else 1


def cost(usage,factor):
    p=usage['prompt_tokens']
    hit=usage.get('prompt_cache_hit_tokens',0)
    miss=usage.get('prompt_cache_miss_tokens',p-hit)
    if hit+miss!=p:
        raise Halt('Provider cache counters disagree')
    return factor*(2*hit+100*miss+400*usage['completion_tokens'])


class Client:
    def __init__(self):
        os.umask(0o077)
        self.headers={'Authorization':'Bearer '+sys.stdin.readline().strip()}
        self.tls=threading.local()
        self.plan=read(RUN/'protocol.json')
        assert digest(DATA)==self.plan['source_sha256']
        assert self.plan['model']==MODEL
        assert self.plan['endpoint']==BASE
        with ledger() as budget:
            if budget is None:
                res=requests.get(BASE+'/user/balance',headers=self.headers,timeout=30,allow_redirects=False)
                res.raise_for_status()
                available=next(Decimal(x['total_balance']) for x in res.json()['balance_infos'] if x['currency']=='CNY')
                cap=min(MAXIMUM,int(available*UNIT))
                write(RUN/'funds.json',dict(start=now(),cap=cap,unit=UNIT,spent=0,completed=0,
                      reserved={},phase_costs={},rates='CNY per 1e8 units. Keep full output reservation.'))

    def call(self,arm,ns,phase,tag,messages,temperature,limit,schema=None,top_p=None):
        # The provider supports JSON object mode; pass separately requested field constraints as text.
        payload=dict(model=MODEL,thinking=dict(type='disabled'),messages=messages,
                     temperature=temperature,max_tokens=limit,stream=False)
        if schema is not None:
            payload['response_format']={'type':'json_object'}
            if schema:
                system,*rest=messages
                if system['role']!='system':
                    raise Halt('JSON schema requires a system message')
                payload['messages']=[dict(role='system',content=system['content']+
                    '\nRespond only with a JSON object matching this JSON Schema:\n'+canonical(schema)),*rest]
        if top_p is not None:
            payload['top_p']=top_p
        key=sha256(canonical(payload).encode()).hexdigest()
        ref=f'{arm}/{ns}/{phase}/{tag}'
        path=RUN/'receipts'/(ref+'.json')
        if path.is_file():
            data=read(path)
            if data['request_sha256']!=key:
                raise Halt('Request mismatch on replay '+ref)
            return data
        factor=rates()
        reserve=(len(canonical(payload).encode())+256+4*limit)*100*factor
        for wait in range(1800):
            with ledger() as state:
                if ref in state['reserved']:
                    raise Halt('Unsettled request '+ref)
                room=state['cap']-state['spent']
                if room<reserve:
                    raise Halt(f'BUDGET {ref}, available={room/UNIT:.5f}, reserve={reserve/UNIT:.5f}')
                if room-sum(state['reserved'].values())>=reserve:
                    state['reserved'][ref]=reserve
                    break
            time.sleep(.25)
        else:
            raise Halt('Reservation timeout '+ref)
        if not hasattr(self.tls,'session'):
            self.tls.session=requests.Session()
        start=now()
        t=time.perf_counter()
        failures=[]
        for attempt in range(4):
            try:
                res=self.tls.session.post(BASE+'/chat/completions',json=payload,headers=self.headers,
                                          timeout=(18,420),allow_redirects=False)
            except requests.RequestException as e:
                write(RUN/'errors'/(ref+'.json'),dict(time=now(),request_sha256=key,transport=type(e).__name__))
                raise Halt('Transport failure, charge unknown: '+ref) from None
            if res.status_code==200:
                break
            failures.append(dict(time=now(),status=res.status_code))
            write(RUN/'errors'/(ref+'.json'),dict(request_sha256=key,failures=failures))
            if res.status_code not in (429,500,502,503,504,522,524) or attempt==3:
                with ledger() as state:
                    del state['reserved'][ref]
                raise Halt(f'HTTP {res.status_code}: {ref}')
            time.sleep(2**(attempt+1))
        try:
            body=res.json()
            usage=body['usage']
            choice=body['choices'][0]
            amount=cost(usage,factor)
        except (KeyError,IndexError,ValueError):
            write(RUN/'errors'/(ref+'.json'),dict(time=now(),request_sha256=key,reason='incomplete HTTP 200'))
            raise Halt('Incomplete HTTP 200 '+ref) from None
        data=dict(id=ref,request=payload,request_sha256=key,response=body,start=start,end=now(),
                  seconds=time.perf_counter()-t,cny_units=amount,rate_factor=factor,transport_errors=failures)
        write(path,data)
        with ledger() as state:
            del state['reserved'][ref]
            state['spent']+=amount
            state['completed']+=1
            group=arm+'/'+ns+'/'+phase
            values=state['phase_costs'].setdefault(group,dict(calls=0,units=0,prompt=0,completion=0,hits=0,length=0))
            for k,v in dict(calls=1,units=amount,prompt=usage['prompt_tokens'],
                            completion=usage['completion_tokens'],hits=usage.get('prompt_cache_hit_tokens',0),
                            length=int(choice['finish_reason']=='length')).items():
                values[k]+=v
        if choice['message'].get('reasoning_content') or not body['model'].startswith('deepseek'):
            raise Halt('Unexpected model or thinking output '+ref)
        return data


def output(row):
    return row['response']['choices'][0]['message'].get('content') or ''


def assigned(arm):
    return (RUN/'control'/(arm+'.scope')).read_text().strip().split()


def snapshot(arm,ns,**extra):
    write(RUN/arm/ns/'status.json',dict(time=now(),**extra))
    print(now(),arm,ns,extra,flush=True,file=sys.__stdout__)
