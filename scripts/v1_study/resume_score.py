"""Compatibility wrapper for the archived comparison's missing timing dependency."""
import numpy as np
from pathlib import Path
from scripts.scope_study import workspace_score
from .continuation import compare,OUT
from .common import sha,now,receipt


def run():
    # The archived file is immutable. The missing import is used solely by
    # np.percentile(latencies, ...), after all decisions have been recorded.
    saved=getattr(workspace_score,'np',None)
    workspace_score.np=np
    try:
        compare()
    finally:
        if saved is None:
            del workspace_score.np
        else:
            workspace_score.np=saved
    receipt(OUT/'timing-fix.json',dict(done=now(),code=sha(Path(__file__)),
        prior_scorer=sha(Path(workspace_score.__file__)),note='First complete scoring pass failed at the '
        'final latency calculation with a missing NumPy import. Restored the dependency at runtime. '
        'All serialized decisions and parsed records from the first pass were checked for exact identity.'))


if __name__=='__main__':
    assert __debug__
    run()
