"""Separate tool recall from execution. No action is invoked by this module."""
from dataclasses import dataclass
from .workflow_rank import WorkflowMemory,rank


@dataclass(frozen=True)
class Proposal:
    action: str
    candidates: tuple[str,...]
    decision: str
    evidence: tuple[tuple[int,int],...]


def consensus(content,dynamic,tools,history):
    """Treat disagreement as unresolved intent, leaving user choice explicit."""
    options=tuple(dict.fromkeys((content,dynamic)))
    if not set(options)<=set(tools):
        raise ValueError('Unknown tool')
    trace=[]
    for i,group in enumerate(history):
        for j,turn in enumerate(group):
            if any(a['name'] in options for a in turn['actions']):
                trace.append((i,j))
    if not trace:
        raise ValueError('An action needs visible history')
    if len(options)>1:
        return Proposal('clarify',options,'conflicting rankings',tuple(trace))
    return Proposal('suggest',options,'matching rankings',tuple(trace))


def suggest(history,tools,query,similarity,params):
    """Return both alternatives when the associative and static routes differ.

    An embedding vector must follow the same layout as workflow_trial.encode.
    This function is for the closed candidate set only. Agreement is neither
    authorization nor a proof that a tool is relevant.
    """
    memory=WorkflowMemory(history,tools)
    view=memory.evidence(query,similarity)
    best=[rank(view,params[k]['weights'])[0][0] for k in ('content','dynamic')]
    return consensus(*best,tools,history)
