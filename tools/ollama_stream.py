"""Measure an existing local Ollama model over NDJSON."""
import argparse
import json
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('model')
parser.add_argument('prompt')
parser.add_argument('--limit', type=int, default=64)
args = parser.parse_args()
data = dict(model=args.model, prompt=args.prompt, stream=True, think=False,
            options=dict(num_ctx=2048, temperature=0, num_predict=args.limit))
req = urllib.request.Request('http://127.0.0.1:11434/api/generate',
                             json.dumps(data).encode(), {'Content-Type': 'application/json'})
start = time.perf_counter()
first = None
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=180) as response:
    for line in response:
        obj = json.loads(line)
        if 'error' in obj:
            raise RuntimeError(obj['error'])
        if obj.get('response'):
            if first is None:
                first = time.perf_counter()
            print(obj['response'], flush=True, end='')
        if obj.get('done'):
            break
    else:
        raise RuntimeError('incomplete stream')
if first is None:
    raise RuntimeError('no visible output')
print('\nfirst_visible_ms=%.2f load_ms=%.2f decode_tokens=%d server_decode_tok_s=%.2f' % (
    (first-start)*1000, obj['load_duration']/1e6, obj['eval_count'],
    obj['eval_count']*1e9/obj['eval_duration']))
