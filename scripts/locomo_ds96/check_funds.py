"""Only show available CNY and aggregate usage to the account owner; no credentials in storage."""
import sys
import requests
from ds_core import RUN,BASE,now,read

header={'Authorization':'Bearer '+sys.stdin.readline().strip()}
r=requests.get(BASE+'/user/balance',headers=header,timeout=30,allow_redirects=False)
if r.status_code!=200:
    raise RuntimeError('HTTP '+str(r.status_code))
v=read(RUN/'funds.json')
print(now(),'Model cost from receipts',v['spent']/v['unit'],'CNY in-flight',len(v['reserved']),
      'available',[(x['currency'],float(x['total_balance'])) for x in r.json()['balance_infos']])
