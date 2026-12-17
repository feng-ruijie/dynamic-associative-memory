"""Non-generating verification of scoped memory reports, local references and primary parity."""
from pathlib import Path
import json,re
from .io import RUN,read,sha,ROOT

EXP=ROOT/'benchmarks/reproduction/experiments'


def links(path):
    hrefs=re.findall(r'\]\(([^)\s]+)\)',path.read_text(encoding='utf8'))
    count=0
    for text in hrefs:
        if '://' in text or text.startswith('#'):
            continue
        dest=(path.parent/text.split('#')[0]).resolve()
        if not dest.exists():
            raise FileNotFoundError(dest)
        count+=1
    print(path.name,count,'local references verified')


def check():
    for path in [ROOT/'HANDOFF.md',Path(__file__).with_name('README.md'),ROOT/'scripts/companion_study/README.md',
                 EXP/'association-study-20261215.md']:
        links(path)
    source=RUN/'workspace'
    snapshot=RUN/'check'
    if (source/'finished.json').exists():
        assert (source/'raw.jsonl').read_bytes().startswith((snapshot/'sample.jsonl').read_bytes())
        fixed=read(snapshot/'primary.json')
        final=read(source/'scored.json')
        assert len(fixed)==len(final)==768
        for left,right in zip(fixed,final,strict=True):
            assert left['id']==right['key'] and left['probe']==right['probe']
            assert all(plan==right['decisions'][arm]['plan'] for arm,plan in left['results'].items())
        print('All primary plans identical to the interim snapshot.')
    for folder in [ROOT/'scripts/companion_study',ROOT/'scripts/scope_study']:
        for path in folder.glob('*.py'):
            compile(path.read_text(encoding='utf8'),str(path),'exec')


if __name__=='__main__':
    assert __debug__
    check()
