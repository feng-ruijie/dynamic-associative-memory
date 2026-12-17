"""Text views for immutable observations. Encoders are local or supplied by the caller."""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timezone
from math import sqrt
import re
from typing import Protocol
import numpy as np
from .intent import normalized


class Similarity(Protocol):
    name: str
    def scores(self, query: str, documents: list[str]) -> list[float]: ...


def terms(text):
    tokens=re.findall(r'[\u3400-\u9fff]|[^\W_]+',normalized(text).replace('_',' '))
    # Split Chinese code points within mixed segments and keep alphanumeric IDs as one token.
    parts=[]
    for token in tokens:
        parts.extend(re.findall(r'[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+',token))
    return parts+[a+' '+b for a,b in zip(parts,parts[1:])]


class Lexical:
    """Offline term-overlap fallback. It does not pretend to be a dense embedding."""
    name='lexical'

    def scores(self,query,documents):
        q=set(terms(query))
        values=[]
        for text in documents:
            d=set(terms(text))
            values.append(len(q&d)/sqrt(max(1,len(q)*len(d))))
        return values


class Dense:
    """Cosine over caller-supplied embeddings. No string is sent to an API by this package."""
    def __init__(self,encode_many,*,name='dense'):
        self.encode=encode_many
        self.name=name

    def scores(self,query,documents):
        if not documents:
            return []
        vectors=np.asarray(self.encode([query,*documents]),dtype=float)
        if vectors.ndim!=2 or len(vectors)!=len(documents)+1 or not np.isfinite(vectors).all():
            raise ValueError('Invalid embeddings')
        scale=np.linalg.norm(vectors,axis=1)
        if not np.all(scale>0):
            raise ValueError('Zero embedding')
        unit=vectors/scale[:,None]
        return np.clip((unit[1:]*unit[0]).sum(axis=1),-1.,1.).tolist()


def query_text(query):
    return ' '.join(str(v) for v in (query.view,query.context,query.task,query.text) if v)


def document(event):
    kind=event['kind']
    if kind=='register':
        return ' '.join([event['task'],event.get('title',''),*event.get('aliases',[])])
    if kind=='fact':
        return event['text']
    if kind=='scope':
        return ' '.join(str(x) for x in (event.get('view'),event.get('task'),event.get('text')) if x)
    if kind=='resource':
        return ' '.join(str(x) for x in (event['role'],event.get('title'),event['ref']) if x)
    if kind=='link':
        return f"{event['source']} → {event['destination']}"
    return ' '.join(str(x) for x in (event.get('view'),event.get('context'),event.get('channel'),
                          event.get('task'),event.get('note')) if x)


def score_events(query,events,similarity):
    unique=list(dict.fromkeys(document(e) for e in events))
    if not unique:
        return {}
    scores=similarity.scores(query_text(query),unique)
    if len(scores)!=len(unique) or not np.isfinite(scores).all():
        raise ValueError('Missing or non-finite similarities')
    lookup=dict(zip(unique,scores,strict=True))
    return {e['id']:float(lookup[document(e)]) for e in events}


def named_task(query,tasks):
    """Recognize a unique literal name or client alias. Never guess from a substring of an ID."""
    text=normalized(query.text)
    hits=set()
    for task in tasks.values():
        for name in (task.key,task.title,*task.aliases):
            value=normalized(name)
            if len(value)<2:
                continue
            if re.search(r'[\u3400-\u9fff]',value):
                match=value in text
            else:
                match=re.search(r'(?<![a-z0-9_-])'+re.escape(value)+r'(?![a-z0-9_-])',text)
            if match:
                hits.add(task.key)
    return sorted(hits)
