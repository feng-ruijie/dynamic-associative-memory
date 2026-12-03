"""Download the selected local model through the loopback Ollama server."""
import json
import urllib.request
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('--model', choices=('qwen3.5:4b','qwen3-embedding:0.6b'),default='qwen3.5:4b')
args=parser.parse_args()

request = urllib.request.Request(
    'http://127.0.0.1:11434/api/pull',
    data=json.dumps({'model': args.model, 'stream': True}).encode(),
    headers={'Content-Type': 'application/json'},
)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
last = {}
with opener.open(request, timeout=900) as response:
    for line in response:
        event = json.loads(line)
        if event.get('error'):
            raise RuntimeError(event['error'])
        status = event.get('status', '')
        total, complete = event.get('total', 0), event.get('completed', 0)
        if total:
            bucket = int(complete * 20 / total)
            if last.get(status) != bucket:
                print(f'{status}: {complete/1e9:.2f}/{total/1e9:.2f} GB ({bucket*5}%)', flush=True)
                last[status] = bucket
        elif status not in last:
            print(status, flush=True)
            last[status] = True
