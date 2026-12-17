"""Uncertainty about the preferred task after a temporary intervention."""
from math import isfinite


class TransitionFilter:
    """Track task and choice reliability jointly, using only independent confirmations.

    One instance per project, cue context and intervention. Class probabilities
    describe the next observed action. They are not authorization to act.
    """
    def __init__(self, choices, before, trial, *, adopt=.5, drift=.02, reliability=(.60,.75,.90,.98)):
        self.keys=tuple(sorted(set(choices)))
        n=len(self.keys)
        if n<2 or trial not in self.keys or not (0<=adopt<=1 and 0<=drift<=1):
            raise ValueError('Invalid regime assumptions')
        if not reliability or not all(1./n<r<1. for r in reliability):
            raise ValueError('Invalid response reliability')
        self.levels=tuple(reliability)
        self.drift=drift
        self.last=0
        # Prior history supplies task preference and a reliability estimate.
        # Repeated clicks on one day count once.
        events=list(dict.fromkeys(before))
        if any(t not in self.keys for d,t in events):
            raise ValueError('Unknown history task')
        old=[(.5+sum(key==t for _,t in events))/(.5*n+len(events)) for key in self.keys]
        self.obs=[[r if i==j else (1.-r)/(n-1) for j in range(n)]
                  for r in self.levels for i in range(n)]
        pre=[1./len(self.obs)]*len(self.obs)
        for _,value in events:
            j=self.keys.index(value)
            post=[v*lik[j] for v,lik in zip(pre,self.obs)]
            total=sum(post)
            pre=[p/total for p in post]
        self.posterior=[]
        for level in range(len(self.levels)):
            prior=sum(pre[level*n:(level+1)*n])
            for i,key in enumerate(self.keys):
                self.posterior.append(prior*((1.-adopt)*old[i]+adopt*int(key==trial)))

    def _at(self,day):
        if type(day) is not int or day<=self.last:
            raise ValueError('Forecast before observing this day')
        n=len(self.keys)
        decay=(1.-self.drift)**(day-self.last)
        for i in range(0,len(self.posterior),n):
            block=self.posterior[i:i+n]
            base=(1.-decay)*sum(block)/n
            for w in block:
                yield w*decay+base

    def forecast(self,day):
        mass=list(self._at(day))
        return {key:sum(v*lik[j] for v,lik in zip(mass,self.obs)) for j,key in enumerate(self.keys)}

    def pick(self,day,*,wrong_cost=5.,ask_cost=1.):
        if not (isfinite(wrong_cost) and wrong_cost>0 and isfinite(ask_cost) and ask_cost>=0):
            raise ValueError('Invalid costs')
        p=self.forecast(day)
        keys=sorted(p,key=p.get,reverse=True)
        if (1.-p[keys[0]])*wrong_cost>=ask_cost or p[keys[0]]-p[keys[1]]<1.e-10:
            return None
        return keys[0]

    def confirm(self,day,*,observed):
        j=self.keys.index(observed)
        raw=[v*lik[j] for v,lik in zip(self._at(day),self.obs)]
        z=sum(raw)
        self.posterior=[v/z for v in raw]
        self.last=day
