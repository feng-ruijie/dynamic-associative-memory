from scripts.session_return.corpus import ROOT, RUN as PRIOR, read, save, sha, now

RUN = ROOT / 'runs/adaptive-association-20261215'
RUN.mkdir(exist_ok=True)
STAGE = RUN / 'reserve'
CONFIG = ROOT / 'configs/adaptive-session.json'
REPORT = ROOT / 'benchmarks/reproduction/experiments' / (RUN.name + '.json')
