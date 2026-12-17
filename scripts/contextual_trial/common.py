"""Shared data handling for frozen policy development and benchmark replay."""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
import json, re


def now():
    return datetime.now().astimezone().isoformat()


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p,obj):
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        f.write('\n')


def question(prompt):
    return prompt.rsplit('[Question]',1)[1].split('[Answer]')[0].strip()


def parse(text):
    sections=re.split(r'(?m)^\[Date: (.*?), Session #(\d+)\][ \t]*\r?$',text)
    assert not sections[0].strip() and len(sections)%3==1
    turns={}
    skipped=[]
    for i in range(1,len(sections),3):
        date,s,body=sections[i:i+3]
        for j,row in enumerate(body.strip().split('\n'),1):
            key=f'D{s}:{j}'
            speaker,sep,line=row.partition(':')
            if not sep:
                skipped.append((key,row))
                continue
            assert key not in turns
            turns[key]=dict(date=date,session=int(s),turn=j,speaker=speaker.strip(),text=line.strip())
    return turns,skipped


def render(t):
    return (f"{t['date']}, Session #{t['session']} Turn {t['turn']}\n"
            f"Speaker {t['speaker']}says : {t['text']}")


def prompt(ctx,p):
    return [dict(role='user',content='Context:\n'+ctx+'\n\nUser: \n'+p+
                 "\n\nBased on the context provided, respond naturally and appropriately to the user's input above.")]
