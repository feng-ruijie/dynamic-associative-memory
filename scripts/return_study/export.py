"""Package the guard selected before test scoring, including the no-receipt fallback."""
from associative_memory import session_context as ctx, return_receipts as rr
from .paths import ROOT, RUN, save, read, sha
from .audit import LOCK

DEST = ROOT/'configs/return-context.json'


def export():
    assert sha(RUN/'context.lock.json')==LOCK
    lock = read(RUN/'context.lock.json')
    assert lock['columns']==list(ctx.COLUMNS+rr.STATUS+rr.RESPONSE)
    out = dict(schema=1,columns=lock['columns'],frozen=LOCK)
    for name in ('response','full'):
        filename = name+'.trees.json'
        assert sha(RUN/filename)==lock['files'][filename]
        out[name] = dict(pack=read(RUN/filename),settings=lock['settings'][name][name])
    save(DEST,out)
    print(sha(DEST),DEST.stat().st_size)


if __name__=='__main__':
    export()
