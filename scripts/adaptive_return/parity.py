"""Rebuild all reserve histories for the production single-query implementation."""
from itertools import groupby
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from associative_memory import adaptive_session as live, session_recall as sr
from .paths import STAGE, RUN, now, read, save, sha


def verify():
    start = perf_counter()
    receipt = read(RUN/'reserve.receipt.json')
    assert sha(RUN/'reserve.npy') == receipt['predictions']
    assert sha(RUN/'reserve.weights.npy') == receipt['weights']
    assert sha(RUN/'reserve.votes.npy') == receipt['votes']
    assert sha(STAGE/'hold.history.jsonl') == read(STAGE/'split.json')['groups']['hold']['sha256']
    expected = np.load(RUN/'reserve.npy')[:, receipt['methods'].index('adaptive')]
    weights = np.load(RUN/'reserve.weights.npy')
    votes = np.load(RUN/'reserve.votes.npy')
    router = live.AdaptiveSessionRouter()
    n = total = 0
    latencies = []
    with (STAGE/'hold.history.jsonl').open(encoding='utf8') as source:
        for line in source:
            model = sr.SessionRecall()
            stream = sorted(json.loads(line)['history'], key=lambda e: e[0])
            for tick, records in groupby(stream, key=lambda e: e[0]):
                batch = list(records)
                roster, _ = model.visible(tick)
                for _, offset, target, channel, tokens in batch:
                    if not offset or len(roster) < 2 or target not in roster:
                        continue
                    before = perf_counter()
                    trace = router.explain(model.features(tick, channel, tokens))
                    latencies.append(1000*(perf_counter()-before))
                    assert trace.ranking[0][0] == roster[expected[n]], n
                    assert np.array_equal(weights[n], np.asarray([v for _, v in trace.weights], 'f4')), n
                    block = votes[total:total+len(roster)]
                    assert np.array_equal(block, np.asarray([v for _, v in trace.votes], 'f4')), n
                    total += len(roster)
                    n += 1
                for _, _, task, channel, tokens in batch:
                    model.observe(sr.Visit(tick, task, channel, tuple(tokens)))
    assert n == len(expected) and total == len(votes)
    path = RUN/'parity.json'
    result = dict(requests=n, candidate_rows=total, exact_choices_weights_votes=True,
                  config=live.DIGEST, script=sha(Path(__file__)), router=sha(Path(live.__file__)),
                  timing=dict(done=now(), seconds=perf_counter()-start,
                    feature_and_ranking_ms_p50_p95=np.percentile(latencies, [50,95]).tolist()))
    if path.exists():
        result['timing'] = read(path)['timing']
    save(path, result)
    print(result)


if __name__ == '__main__':
    assert __debug__
    verify()
