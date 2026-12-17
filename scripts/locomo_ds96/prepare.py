"""Create a fresh, common 96-question registration without making any text requests."""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
import requests

out=Path(__file__).resolve().parent
key=sys.stdin.readline().strip()
resp=requests.get('https://api.deepseek.com/user/balance',headers={'Authorization':'Bearer '+key},
                  timeout=30,allow_redirects=False)
if resp.status_code!=200:
    raise RuntimeError('balance endpoint HTTP '+str(resp.status_code))
for item in resp.json()['balance_infos']:
    print('Available for API',item['currency'],round(float(item['total_balance']),2),flush=True)
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
co=read(out/'cohort.json')
for f,h in co['files'].items():
    assert sha(out/'sources'/f)==h
data=Path('data/locomo/locomo10.json')
assert sha(data)==co['source_sha256']
corpus=read(data)
selected={}
for ns,s in co['cohorts'].items():
    item=corpus[s['profile']]
    assert item['sample_id']==ns
    indices=[i for i in s['indices'] if int(item['qa'][i]['category']) in (1,2,3,4)]
    assert len(set(indices))==32 and Counter(item['qa'][i]['category'] for i in indices)==dict.fromkeys(range(1,5),8)
    selected[ns]=dict(profile=s['profile'],indices=indices,
        turns=sum(len(x) for x in item['conversation'].values() if isinstance(x,list)))
assert sum(s['turns'] for s in selected.values())==1557
plan=dict(registered=datetime.now(timezone(timedelta(hours=8))).isoformat(),cohort=selected,source_sha256=sha(data),
          original_cohort_sha256=sha(out/'cohort.json'),amem_commit=co['commit'],amem_files=co['files'],
          lightmem_commit='80211869f55e9c2276a7e7f564356d6cb03b7d8c',model='deepseek-flash',
          expected_version='DeepSeek-V4.1-Flash-1017',thinking='disabled',endpoint='https://api.deepseek.com',
          methods=['amem','lightmem','project'],primary='Blind semantic binary accuracy, same DeepSeek Flash judge',
          secondary='LoCoMo eval_question_answering F1 x100. Fixed 96 original question IDs, equal weight.',
          rules='Start fresh. First response per logical request, including empty, length and JSON errors. '
                'Preserve author parsing. Only transport errors without a completion may be resumed. '
                'Separate per-method embeddings, retrieval and QA prompts. No credit for retriever hits alone.',
          limits=dict(analysis=4096,evolution=4096,notes=4096,links=4096,lightmem_write=16000,
                      query=4096,answer=4096,judge=4096),
          pricing_per_million_cny=dict(off_peak=dict(miss=1,hit=.02,output=4),peak=dict(miss=2,hit=.04,output=8)),
          batch_scope='Current weekend Beijing time. Include model usage from each provider receipt, exclude DCU rental.',
          source_urls=['https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
                       'https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/'])
with (out/'protocol.json').open('x',encoding='utf8') as f:
    json.dump(plan,f,indent=2,ensure_ascii=False)
print('Cohort verified',[(k,len(v['indices']),v['turns']) for k,v in selected.items()])
