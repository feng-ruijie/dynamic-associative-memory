"""Disk cache keyed by local model digest, exact request and prompt version."""
from hashlib import sha256
import json
from pathlib import Path
import time
import uuid
import numpy as np

from .local_model import LocalModel

ROOT = Path(__file__).resolve().parents[1]
EMBED_MODEL = 'qwen3-embedding:0.6b'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


class ModelCache:
    def __init__(self, root=None, max_calls=2000, context_length=4096):
        self.client=LocalModel(timeout=300,context_length=context_length)
        self.digests={m['name']:m['digest'] for m in self.client.models()['models']}
        for name in (self.client.model, EMBED_MODEL):
            if name not in self.digests:
                raise ValueError(f'Local model missing: {name}')
        self.root=Path(root) if root else ROOT/'.local/model_cache'
        self.root.mkdir(parents=True,exist_ok=True)
        self.max_calls=max_calls
        self.log=[]

    def request(self, kind, payload, call):
        key=sha256(canonical(payload).encode()).hexdigest()
        path=self.root/(key+'.json')
        cached=path.exists()
        start=time.perf_counter()
        if cached:
            result=json.loads(path.read_text(encoding='utf-8'))
        else:
            if sum(not row['cached'] for row in self.log)>=self.max_calls:
                raise RuntimeError('Local request cap reached')
            result=call()
            temporary=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
            temporary.write_text(canonical(result),encoding='utf-8')
            temporary.replace(path)
        self.log.append(dict(kind=kind,key=key,cached=cached,seconds=round(time.perf_counter()-start,3),
                             prompt_tokens=result.get('prompt_eval_count',0),output_tokens=result.get('eval_count',0)))
        return result

    def chat(self, messages, schema, phase, max_output=1024, *, temperature=0):
        from .budget import count_tokens, tokenizer_fingerprint
        if count_tokens(canonical(messages),tokenizer_fingerprint())+max_output+128>self.client.context_length:
            raise ValueError('Input plus output reserve exceeds the local context window; refusing silent truncation')
        payload=dict(model=self.client.model,digest=self.digests[self.client.model],messages=messages,
                     schema=schema,max_output=max_output,num_ctx=self.client.context_length,temperature=temperature,think=False)
        return self.request(phase,payload,lambda:self.client.chat(messages,schema,max_output,temperature=temperature))

    def embed(self, texts):
        vectors=[]
        # Individually cached text identity allows incremental corpora and
        # does not include gold labels or other methods' retrieval decisions.
        for text in texts:
            payload=dict(model=EMBED_MODEL,digest=self.digests[EMBED_MODEL],text=text,
                         num_ctx=4096,num_gpu=0,truncate=False)
            result=self.request('embedding',payload,lambda:self.client._request('/api/embed',{
                'model':EMBED_MODEL,'input':[text],'truncate':False,'keep_alive':'5m',
                'options':{'num_ctx':4096,'num_gpu':0}}))
            matrix=np.asarray(result.get('embeddings'),dtype=float)
            if result.get('model')!=EMBED_MODEL or matrix.ndim!=2 or matrix.shape[0]!=1 or not np.isfinite(matrix).all():
                raise ValueError('Invalid local embedding response')
            vector=matrix[0]; norm=np.linalg.norm(vector)
            if norm==0: raise ValueError('Zero embedding')
            vectors.append(vector/norm)
        return np.stack(vectors) if vectors else np.empty((0,1024))


class SemanticEncoder:
    model_id=EMBED_MODEL
    def __init__(self, cache):
        self.cache=cache
        self.memory={}

    def _encode(self,text):
        if text not in self.memory:
            self.memory[text]=self.cache.embed([text])[0]
        return self.memory[text]

    def encode(self,text):
        return self._encode('Instruct: Given a question, retrieve passages that contain evidence to answer it.\nQuery: '+text)

    def encode_many(self,texts):
        return np.stack([self._encode(text) for text in texts]) if texts else np.empty((0,1024))
