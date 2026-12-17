"""Response memories with observed support links. No benchmark labels enter this module."""
from dataclasses import dataclass
import re

if __package__:
    from .contextual_usage import Selection
    from .feedback_attribution import ABSTAIN
else:
    from contextual_usage import Selection
    from attribution import ABSTAIN


@dataclass(frozen=True)
class Recollection:
    note_id: str
    text: str
    sources: tuple[str, ...]
    feedback: float

    @property
    def accepted(self):
        text=self.text.replace('’',"'")
        return (self.feedback>0 and bool(text.strip()) and not ABSTAIN.search(text)
                and not re.search(r"\b(no record|not (?:clear|sure)|insufficient|cannot determine|"
                                  r"doesn't (?:say|mention|provide)|no evidence)\b",text,re.I))


def linked_selection(event_id, query, anchors, recollections):
    """One event per request. Responses vote only through concurrently displayed evidence."""
    ids=dict.fromkeys(anchors,0.)
    for note in recollections:
        if not note.accepted:
            continue
        if note.note_id in ids:
            raise ValueError('Memory ID reused')
        for mid in note.sources:
            ids.setdefault(mid,0.)
        ids[note.note_id]=note.feedback
    return Selection(event_id,query,tuple(ids),tuple(ids.values()))
