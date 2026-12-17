from .public_data import OUT,REPOS,HEADS,predict,companion_transfer,return_policy
from .common import ROOT,now,sha,save,read,SRC


def main():
    cohort=read(OUT/'registered.json')
    assert all(sha(ROOT/k)==v for k,v in cohort['inputs'].items())
    save(OUT/'models.json',{key:read(p) for key,p in HEADS.items()})
    sources=[OUT/'models.json',SRC/'public_run.py',OUT/'new.npz',OUT/'seen.npz',
             SRC.parent/'companion_study/predict.py',ROOT/'associative_memory/return_policy.py']
    for mode in ('new','seen'):
        assert read(OUT/(mode+'.design.json'))['design']==sha(OUT/(mode+'.npz'))
    lock=dict(created=now(),enrollment=sha(OUT/'registered.json'),cold_columns=companion_transfer.LABELS,
              files={f.name:sha(f) for f in sources},rule='Confirmatory scoring without refitting; numeric only.')
    save(OUT/'inference.json',lock)
    print(sha(OUT/'inference.json'))


if __name__=='__main__':
    assert __debug__
    main()
