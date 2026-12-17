"""Recover independent memory references from confirmed multi-item activity."""
from dataclasses import dataclass
import json
from pathlib import Path
from hashlib import sha256
from . import local_binding as lb


@dataclass(frozen=True)
class Activation:
    tick: int
    receipt: str
    view: str
    context: str
    used: dict


@dataclass(frozen=True)
class Recall:
    selected: dict
    proposed: dict
    missing: tuple
    trace: dict


def settings():
    path = Path(__file__).resolve().parents[1]/'configs/local-binding.json'
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!='b2eb4ae9c3ca72be085aa7f8d5b32ef52d860a7019754f3f03b43acb674a7f12':
        raise ValueError('Unrecognized bundle policy')
    return json.loads(raw)


def recall(catalog, accepted, *, before, view, context, options=None):
    """Catalog maps each required role to currently valid memory IDs.

    Return a full ranking's leading items for analysis. Only proposed items
    pass the confidence threshold. Missing roles need clarification.
    """
    if not catalog or not isinstance(before,int):
        raise ValueError('Missing roles or cutoff')
    votes = {k:[] for k in catalog}
    history = set()
    for item in accepted:
        if item.tick>=before:
            continue
        if not item.receipt or item.receipt in history:
            raise ValueError('Missing or repeated receipt')
        history.add(item.receipt)
        for role, key in item.used.items():
            if role in votes and key in catalog[role]:
                votes[role].append(dict(time=item.tick,id=item.receipt,task=key,
                                        view=item.view,context=item.context))
    choice, trusted, trace = {},{},{}
    parameters = options if options is not None else settings()
    for role,ids in catalog.items():
        ids = sorted(set(ids))
        if not ids:
            continue
        if len(ids)==1:
            choice[role] = trusted[role] = ids[0]
            continue
        result = lb.bind(ids, votes[role], view, context, **parameters)
        trace[role] = result
        if result.masses:
            choice[role] = max(result.masses,key=result.masses.get)
        if result.task is not None:
            trusted[role] = result.task
    return Recall(choice,trusted,tuple(k for k in catalog if k not in trusted),trace)
