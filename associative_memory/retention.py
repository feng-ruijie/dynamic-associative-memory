"""A trial can cause use without demonstrating a permanent preference."""
from dataclasses import dataclass
from .transition_filter import TransitionFilter


@dataclass(frozen=True)
class AfterTrial:
    task: str | None
    probabilities: dict
    reason: str


class Retention:
    """One confirmed intervention and context. No learning from the assistant's guesses.

    day=1 is the first day after the override expires. Use the first voluntary
    confirmation of each day. This object does not write back persistent defaults.
    """
    def __init__(self,tasks,ordinary_uses,temporary_choice):
        self.filter=TransitionFilter(tasks,ordinary_uses,temporary_choice)
        self.observations=0

    def suggest(self,day,*,minimum=.80):
        if not 0<=minimum<=1:
            raise ValueError('Minimum confidence out of bounds')
        return self.decide(self.filter.forecast(day),self.observations,minimum=minimum)

    @staticmethod
    def decide(masses,observations,*,minimum=.80):
        if observations<1:
            return AfterTrial(None,dict(masses),'confirm_after_expiry')
        leader,runner=sorted(masses,key=masses.get,reverse=True)[:2]
        if masses[leader]<=minimum or masses[leader]-masses[runner]<=1.e-10:
            return AfterTrial(None,dict(masses),'insufficient_support')
        return AfterTrial(leader,dict(masses),'confirmed_history')

    def confirm(self,day,*,chosen):
        self.filter.confirm(day,observed=chosen)
        self.observations+=1
