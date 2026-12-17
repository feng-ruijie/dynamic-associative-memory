"""Adaptive trust between a completion-aware and an arrival-only predictor."""
from dataclasses import dataclass
from math import log
import numpy as np
from . import return_policy as rp, return_receipts as rr

PRESENT = ('roster','age','availability','last_ack','has_receipts','pending_count',
           'latest_pending','ack_gap','top_changed','l1','arrival_peak','receipt_peak',
           'latest_gain','known_delta','fresh_vs_old','mean_duration','duration_spread',
           'top_duration','top_pending','batch_tie')
PAST = ('evidence','score','change_net','disputes','stream_evidence','stream_net',
        'stream_wins','stream_losses','did_help_recently','did_hurt_recently')


@dataclass(frozen=True)
class Decision:
    order: tuple
    arrival: tuple
    receipt: tuple
    channel: str

    def outcome(self, task):
        if task not in self.order:
            return None
        index = self.order.index(task)
        hit_a = int(np.argmax(self.arrival)==index)
        hit_b = int(np.argmax(self.receipt)==index)
        advantage = log(max(1e-8,self.receipt[index])/max(1e-8,self.arrival[index]))
        return self.channel,float(np.clip(advantage,-2.,2.)),hit_b-hit_a


class TrustHistory:
    """One instance per workspace. Update after observing the actual choice."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.evidence = self.score = self.net = self.disputes = 0.
        self.good = self.bad = 0.
        self.per_stream = {}

    def signals(self, channel):
        score,net,wins,losses = self.per_stream.get(channel,(0.,)*4)
        return (self.evidence,self.score,self.net,self.disputes,score,net,wins,losses,
                self.good,self.bad)

    def update(self, outcome):
        if outcome is None:
            return
        stream,gain,change = outcome
        self.evidence = 1.+.92*self.evidence
        self.score = gain+.92*self.score
        self.net = change+.92*self.net
        self.disputes = abs(change)+.92*self.disputes
        self.good = max(change,.65*self.good)
        self.bad = max(-change,.65*self.bad)
        v = self.per_stream.get(stream,(0.,)*4)
        self.per_stream[stream] = (gain+.9*v[0],change+.9*v[1],max(change,0)+.9*v[2],max(-change,0)+.9*v[3])


def present(x, clock, sizes, arrival, receipt, known_a, known_b):
    starts = np.cumsum(sizes)-sizes
    col = {k:clock[:,i] for i,k in enumerate(rr.STATUS)}
    top_a,peak_a = rp.choose(arrival,sizes)
    top_b,peak_b = rp.choose(receipt,sizes)
    winner = starts+top_b
    counts = np.expm1(col['ack'])
    complete = np.add.reduceat(counts,starts)
    pending = np.expm1(col['global_pending'][starts])
    lag = col['global_last_age'][starts]
    return np.column_stack([
        np.log(sizes),-x[starts,2],complete/(pending+complete),lag,complete>0,np.log1p(pending),
        col['latest_pending'][starts],col['last_ack_age'][starts],top_a!=top_b,
        np.add.reduceat(abs(arrival-receipt),starts),peak_a,peak_b,
        receipt[starts]-arrival[starts],known_b-known_a,lag+x[starts,2],
        np.add.reduceat(counts*col['mean_duration'],starts)/np.maximum(complete,1.),
        col['sd_duration'][winner],col['last_duration'][winner],col['latest_pending'][winner],
        np.add.reduceat(col['latest_ack'],starts)>1]).astype(float)


def weight(signals, policy):
    keep = policy['columns']
    if signals.shape[1]!=len(PRESENT)+len(PAST) or not np.isfinite(signals).all():
        raise ValueError('Invalid trust signals')
    x = np.clip((signals[:,keep]-policy['mean'])/policy['scale'],-4.,4.)
    return rp.sigmoid(x@np.asarray(policy['coef'])+policy['bias'])


def combine(sizes, p, q, a, b, w):
    mass = p+np.repeat(w,sizes)*(q-p)
    known = a+w*(b-a)
    return mass,known
