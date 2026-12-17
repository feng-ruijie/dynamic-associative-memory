"""Project optional positive user feedback onto records that support a past response.

This is a write-time attribution heuristic. It consumes only earlier responses
and text actually displayed with them, never an evaluation answer key.
"""
from collections import Counter
from math import log1p, sqrt
import re

if __package__:
    from .contextual_usage import Selection, features
else:
    from contextual_usage import Selection, features

# Function words and markers from the response wrapper, never names or answer classes.
COMMON = frozenset("""
a an the of his she he her is it their they its and or as this that those who what where how
when why which you i my your me us we are am were was had has have about can could do did would
must should not will him so be been to on in into for at by from out then up down but with
than answer asked dialog dialogue conversation records context given provided information question
mentioned based history remember during said according there specifically yes no
""".split())
ABSTAIN = re.compile(
    r"\b(?:do not|don't|cannot|can't|couldn't|unable to) (?:know|tell|answer|say|find|recall|remember|confirm)"
    r"|\b(?:not enough|insufficient|no (?:specific )?(?:information|record|mention|evidence))\b"
    r"|\b(?:not|never) (?:specified|provided|mentioned|discussed)\b", re.I)


def keywords(text):
    words=features(text)
    return frozenset(w for w in words if not all(t in COMMON for t in w.split()))


class Attribution:
    def __init__(self, documents):
        self.terms={m:keywords(text) for m,text in documents.items()}
        freq=Counter(t for keys in self.terms.values() for t in keys)
        self.idf={k:log1p((len(documents)+1)/(v+1)) for k,v in freq.items()}

    def project(self, identity, question, shown, reply, *, positive):
        """Remove boilerplate, question echoes and unsupported answer terms."""
        shown=tuple(shown)
        if not positive or not reply.strip() or ABSTAIN.search(reply.replace('’',"'")):
            return Selection(identity,question,shown,(0.,)*len(shown))
        query=keywords(question)
        novel=keywords(reply)-query
        novel={k for k in novel if k in self.idf and any(t not in COMMON and t not in query
                                                       for t in k.split())}
        raw=[]
        for mid in shown:
            words=self.terms[mid]
            shared=words & novel
            if not shared:
                raw.append(0.)
                continue
            gain=sum(self.idf[t] for t in sorted(shared))
            related=sum(self.idf[t] for t in sorted(words & query))
            raw.append(gain*(1+min(related/12,1.5))/sqrt(10+len(words)))
        peak=max(raw,default=0.)
        credits=tuple(v/peak if v and v>=.20*peak else 0. for v in raw)
        return Selection(identity, question, shown, credits)
