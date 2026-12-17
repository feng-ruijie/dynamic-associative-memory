"""Attribute repeated uses to a current trial or an independently revealed habit."""
from dataclasses import dataclass
from collections import Counter


@dataclass(frozen=True)
class Trial:
    key: str
    page: str | None
    target: str
    first: int
    stop: int | None

    def applies(self,day,page):
        return (self.page is None or self.page==page) and self.first<=day and (self.stop is None or day<self.stop)


@dataclass(frozen=True)
class Recommendation:
    item: str | None
    reason: str
    weights: dict
    ordinary: int
    excluded: int
    released: int


class ConditionalUsage:
    """Per-owner/project store. Predictions do not supply observations.

    A single session-wide trial may apply across several views. Reinstatement
    requires a first independent choice from the same view. Never infer it
    just because a trial was run many times.
    """
    def __init__(self,mode='confirm',*,retention=.8,threshold=.6):
        if mode not in ('all','quarantine','confirm','raw','last','freeze','ask_once','ask_quarantine'):
            raise ValueError('Unknown evidence policy')
        if not (0<retention<=1 and .5<=threshold<=1):
            raise ValueError('Invalid retention or threshold')
        self.mode=mode
        self.retention=retention
        self.threshold=threshold
        self.trials=[]
        self.visits=[]
        self.ids={}
        self.tick=-1

    def _add(self,key,day,signature):
        if not key or type(day) is not int or day<0:
            raise ValueError('Need an immutable event ID and calendar day')
        if key in self.ids:
            if self.ids[key]!=(day,signature):
                raise ValueError('Conflicting event')
            return False
        if day<self.tick:
            raise ValueError('New events must be chronological')
        self.tick=day
        self.ids[key]=(day,signature)
        return True

    def apply(self,trial):
        if not isinstance(trial,Trial) or not trial.target or trial.page=='' or (
                trial.stop is not None and (type(trial.stop) is not int or trial.stop<=trial.first)):
            raise ValueError('Invalid interval')
        if not self._add(trial.key,trial.first,('directive',trial)):
            return False
        self.trials.append(trial)
        return True

    def _active(self,day,page):
        visible = [t for t in self.trials if t.applies(day,page)]
        local = [t for t in visible if t.page==page]
        return (local or visible or [None])[-1]

    def observe(self,*,key,day,page,item):
        if not page or not item:
            raise ValueError('Need an observed page and item')
        if not self._add(key,day,('visit',page,item)):
            return False
        instruction = self._active(day,page)
        self.visits.append((day,page,item,instruction))
        return True

    def suggest(self,*,day,page,available):
        if type(day) is not int or day<0 or not page:
            raise ValueError('Invalid query')
        roster=set(available)
        instruction=self._active(day,page)
        if instruction:
            target=instruction.target
            if target not in roster:
                return Recommendation(None,'unavailable',{},0,0,0)
            return Recommendation(target,'active',{},0,0,0)
        # Rebuild decisions only from strictly earlier days. A later
        # voluntary choice cannot affect a historical suggestion.
        prior=[(d,t,c) for d,v,t,c in self.visits if v==page and d<day and t in roster]
        released=set()
        pending={}
        for d,t,c in prior:
            if c:
                if c.stop is not None and t==c.target:
                    pending[c.key]=c
                continue
            for k,source in list(pending.items()):
                if d>=source.stop:
                    if t==source.target:
                        released.add(k)
                    del pending[k]
        if self.mode in ('ask_once','ask_quarantine') and pending:
            return Recommendation(None,'awaiting_confirmation',{},0,len(prior),0)
        eligible=[]
        count=0
        for d,t,c in prior:
            if self.mode=='freeze' and any(x.first<=d and (x.page is None or x.page==page) for x in self.trials):
                continue
            if c and self.mode in ('quarantine','confirm','ask_once','ask_quarantine'):
                if not (self.mode in ('confirm','ask_once') and c.key in released and c.target==t):
                    continue
                count+=1
            eligible.append((d,t))
        excluded=len(prior)-len(eligible)
        if self.mode!='raw':
            eligible=list(dict.fromkeys(eligible))
        if self.mode=='last':
            choice=eligible[-1][1] if eligible else None
            return Recommendation(choice,'last',{},len(eligible),excluded,0)
        weights=Counter()
        distinct=sorted({d for d,t in eligible},reverse=True)
        age={day:i for i,day in enumerate(distinct)}
        for d,t in eligible:
            weights[t]+=self.retention**age[d]
        mass={k:v/sum(weights.values()) for k,v in weights.items()}
        order=sorted(mass,key=mass.get,reverse=True)
        selected=None
        if (len(distinct)>=2 and order and mass[order[0]]>=self.threshold and
            (len(order)<2 or mass[order[0]]-mass[order[1]]>1e-10)):
            selected=order[0]
        return Recommendation(selected,'habit' if selected else 'uncertain',mass,len(eligible),excluded,count)
