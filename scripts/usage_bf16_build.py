"""SCNet BF16 adapter for the original source-preserving formation and linking code."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from associative_memory.cli import read_json, write_json
from associative_memory.embedding import representation
from associative_memory.formation import form_retained_notes, link_memories
from associative_memory.model_cache import SemanticEncoder, canonical
from associative_memory.store import Store
from associative_memory.usage_data import CHRONOLOGY, digest


MODELS = Path('.local/scnet_models')
ENC = 'Qwen3-Embedding-0.6B'
LLM = 'Qwen3.5-4B'
WEIGHTS = ['0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd',
           '26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61',
           'cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188']
LIMITS = (4096, 8192, 8192)
WINDOW = 16000


def now():
    return datetime.now().astimezone().isoformat()


def load_facts(path):
    scenes = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        ns, *facts = line.split(' | ')
        if ns in scenes or len(set(facts)) != 10 or len(facts) != 10:
            raise ValueError(ns)
        scenes[ns] = [dict(namespace_id=ns, interaction_id=f'r{p:02}', source_order=i,
                          session_id=f's{i//2+1}', recorded_at=f'2026-01-{i//2+1:02}',
                          speaker_role='user', speaker_id='我', content=facts[p-1])
                      for i, p in enumerate(CHRONOLOGY)]
    return dict(namespaces=[dict(namespace_id=k, raw_interactions=v) for k, v in scenes.items()])


def load(name):
    import torch
    from transformers import AutoModel, AutoModelForImageTextToText, AutoTokenizer
    path = MODELS/name
    cls = AutoModel if name == ENC else AutoModelForImageTextToText
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = cls.from_pretrained(path, local_files_only=True, device_map={'': 0},
                                dtype=torch.bfloat16, attn_implementation='eager').eval()
    p = next(model.parameters())
    if p.device.type != 'cuda' or p.dtype != torch.bfloat16:
        raise ValueError('BF16 accelerator required')
    info = dict(model=name, device=str(p.device), dtype=str(p.dtype), attention='eager',
                parameters_by_dtype=dict(Counter(str(t.dtype) for t in model.parameters())),
                tokenizer=digest(path/'tokenizer.json'), config=digest(path/'config.json'))
    print(info, flush=True)
    return model, tok, info


def generate(model, tok, prompts, limit):
    import torch
    text = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False) for m in prompts]
    x = tok(text, add_special_tokens=False, return_tensors='pt', padding=True, truncation=False).to(model.device)
    width = x.input_ids.shape[1]
    if width + limit > WINDOW:
        raise ValueError(f'Input {width} + reserve {limit} exceeds {WINDOW}')
    stops = model.generation_config.eos_token_id
    stops = list(dict.fromkeys((stops if isinstance(stops, list) else [stops]) +
                               [tok.eos_token_id, tok.pad_token_id]))
    start = perf_counter()
    with torch.inference_mode():
        y = model.generate(**x, do_sample=False, max_new_tokens=limit,
                           pad_token_id=tok.pad_token_id, eos_token_id=stops)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    rows = []
    for seq, length in zip(y[:, width:].tolist(), x.attention_mask.sum(dim=1).tolist()):
        pos = next((i for i, t in enumerate(seq) if t in stops), None)
        ids = seq if pos is None else seq[:pos+1]
        rows.append(dict(text=tok.decode(ids, skip_special_tokens=True).strip(), input_tokens=length,
                         padded_input=width, output_tokens=len(ids), stop_id=None if pos is None else seq[pos],
                         finish='length' if pos is None else 'eos', limit=limit))
    return rows, elapsed


def validate(phase, user, text):
    if phase == 'answer':
        if not text:
            raise ValueError('Empty answer')
        return text
    obj = json.loads(text.removeprefix('```json').removeprefix('```').removesuffix('```').strip())
    raw = json.loads(user)
    if phase == 'retained_notes':
        if sorted(i['source_id'] for i in obj['notes']) != sorted(i['interaction_id'] for i in raw):
            raise ValueError('Missing, duplicate or extra note')
        for n in obj['notes']:
            if not isinstance(n['context'], str) or not n['context'].strip():
                raise ValueError('Missing context')
            for k in ('keywords', 'entity_keys'):
                if not isinstance(n[k], list) or not all(isinstance(x, str) for x in n[k]):
                    raise ValueError(k)
    else:
        allowed = {i['memory_id'] for i in raw['candidates']}
        if not isinstance(obj['links'], list):
            raise ValueError('Invalid links')
        for link in obj['links']:
            if link['target_id'] not in allowed or link['relation_type'] not in ('same_entity', 'same_event'):
                raise ValueError('Invalid relation')
    return json.dumps(obj, ensure_ascii=False)


def respond(model, tok, phase, prompts, out, batch=9):
    """Log all attempts, including rejected replies. Reuse only verified receipts."""
    path = out/(phase+'.jsonl')
    done = {}
    if path.exists():
        for row in map(json.loads, path.read_text(encoding='utf-8').splitlines()):
            for item in row['responses']:
                if not item['error']:
                    done[item['key']] = validate(phase, item['messages'][1]['content'], item['text'])
    keys = [sha256(canonical(m).encode()).hexdigest() for m in prompts]
    pending = {k: m for k, m in zip(keys, prompts) if k not in done}
    for attempt, limit in enumerate(LIMITS):
        retry = {}
        items = list(pending.items())
        for i in range(0, len(items), batch):
            block = items[i:i+batch]
            messages = [m for _, m in block]
            if attempt and phase != 'answer':
                messages = [[dict(m[0], content=m[0]['content']+
                             ('\n请严格逐项核对编号、字段和类型，直接输出完整JSON对象。' * attempt)), m[1]]
                            for m in messages]
            rows, elapsed = generate(model, tok, messages, limit)
            for (key, original), msg, r in zip(block, messages, rows, strict=True):
                r.update(key=key, messages=msg, error=None)
                try:
                    if r['finish'] != 'eos':
                        raise ValueError('No terminal token')
                    done[key] = validate(phase, msg[1]['content'], r['text'])
                except (KeyError, TypeError, ValueError) as exc:
                    r['error'] = str(exc)
                    retry[key] = original
            with path.open('a', encoding='utf-8') as f:
                f.write(canonical(dict(time=now(), attempt=attempt, seconds=elapsed, responses=rows))+'\n')
            print(phase, len(done), '/', len(set(keys)), 'retry', len(retry), 'seconds', round(elapsed, 1),
                  'max output', max(r['output_tokens'] for r in rows), flush=True)
        pending = retry
        if not pending:
            break
    if pending:
        raise RuntimeError(f'{phase}: {len(pending)} unresolved requests')
    return [done[k] for k in keys]


class ChatBatch:
    """Collect non-adaptive calls on a disposable store, then check order during real formation."""
    def __init__(self):
        self.requests = []
        self.results = None

    def chat(self, messages, schema, phase, max_output):
        req = [dict(messages[0], content=messages[0]['content']+
                    '\n只输出一个符合以下 JSON Schema 的 JSON 对象，不要说明或代码块。'+canonical(schema)),
               messages[1]]
        if self.results is None:
            self.requests.append(req)
            return {'message': {'content': '{"notes":[],"links":[]}'}}
        expected, value = next(self.results)
        if expected != req:
            raise RuntimeError('Batch collection changed the request')
        return {'message': {'content': value}}

    def resolve(self, llm, tok, phase, out):
        replies = respond(llm, tok, phase, self.requests, out)
        self.results = iter(zip(self.requests, replies, strict=True))


def embed(model, tok, texts, out, phase):
    import torch
    mapping = {}
    texts = list(dict.fromkeys(texts))
    for i in range(0, len(texts), 32):
        group = texts[i:i+32]
        x = tok(group, padding=True, truncation=False, return_tensors='pt').to(model.device)
        if x.input_ids.shape[1] > 4096 or not x.attention_mask[:, -1].all():
            raise ValueError('Embedding overflow or unexpected padding')
        start = perf_counter()
        with torch.inference_mode():
            raw = model(**x, use_cache=False).last_hidden_state[:, -1].float().cpu().numpy()
        if not np.isfinite(raw).all() or not (np.linalg.norm(raw, axis=1) > 0).all():
            raise ValueError('Invalid embedding')
        with (out/(phase+'.jsonl')).open('a', encoding='utf-8') as f:
            f.write(canonical(dict(time=now(), seconds=perf_counter()-start,
                                   input_tokens=x.attention_mask.sum(dim=1).tolist(), texts=group))+'\n')
        for text, v in zip(group, raw.astype(float)):
            mapping[text] = v / np.linalg.norm(v)
    np.savez_compressed(out/(phase+'.npz'), texts=texts, vectors=np.stack(list(mapping.values())))
    return mapping


def build(out):
    start = perf_counter()
    if [r.split()[0] for r in (out/'weights.sha256').read_text().splitlines()] != WEIGHTS:
        raise ValueError('Unexpected weights')
    facts = load_facts(out/'facts.txt')
    path = out/'automatic.sqlite'
    if path.exists():
        raise FileExistsError(path)
    llm, tok, model_info = load(LLM)
    notes = ChatBatch()
    with Store(':memory:') as scratch:
        form_retained_notes(scratch, notes, facts)
    notes.resolve(llm, tok, 'retained_notes', out)
    enc, tokenizer, embed_info = load(ENC)
    with Store(':memory:') as store:
        counts = form_retained_notes(store, notes, facts)
        names = [s['namespace_id'] for s in facts['namespaces']]
        texts = [t for ns in names for n in store.list_nodes(ns) for t in (representation(n), n['content'])]
        encoder = SemanticEncoder(None)
        encoder.memory = embed(enc, tokenizer, texts, out, 'documents')
        links = ChatBatch()
        with Store(':memory:') as scratch:
            store.conn.backup(scratch.conn)
            link_memories(scratch, links, encoder, names)
        links.resolve(llm, tok, 'linking', out)
        edges = link_memories(store, links, encoder, names)
        if next(links.results, None) or next(notes.results, None):
            raise RuntimeError('Unconsumed batch outputs')
        with Store(path) as dest:
            store.conn.backup(dest.conn)
    write_json(out/'build.json', dict(finished=now(), seconds=perf_counter()-start, model=model_info,
               encoder=embed_info, weights=WEIGHTS, counts=counts, links=edges, snapshot=digest(path),
               facts=digest(out/'facts.txt'), script=digest(Path(__file__)), limits=LIMITS, window=WINDOW))


if __name__ == '__main__':
    build(Path(sys.argv[1]))
