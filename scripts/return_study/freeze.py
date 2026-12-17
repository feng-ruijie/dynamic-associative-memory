"""Freeze the development selections and endpoint definitions."""
from pathlib import Path
from associative_memory import adaptive, adaptive_session, return_policy, session_context as ctx
from .feedback import DIRECT, DISRUPT, ALL, PAIRED
from .paths import ROOT, RUN, now, read, save, sha

PARTS = ('test','old_reserve','old_hold')


def main():
    frontier = read(RUN/'frontier.json')['groups']
    initial = read(RUN/'selection.json')['selected']
    settings = {}
    point = dict(power=1.,cascade=0.,bias=0.)
    for key in ('previous','ablate'):
        settings[key] = {key:point}
    for key,parameters in {**initial,**frontier}.items():
        settings[key] = {key:parameters['guard']['settings'], key+'_mle':parameters['mle']['settings'],
                         key+'_point':point}
    settings['timing']['direct_matched'] = settings['response']['response']
    settings['static']['static_matched'] = settings['full']['full']
    files = [Path(adaptive.__file__), Path(return_policy.__file__), Path(__file__).with_name('predict.py'),
             adaptive_session.CONFIG, adaptive_session.POLICY]
    for part in PARTS:
        files.extend([RUN/(part+'.npz'),RUN/(part+'.time.npz')])
    for group in settings:
        f = RUN/(group+'.trees.json')
        assert read(RUN/(group+'.fit.json'))['model']==sha(f)
        files.append(f)
    files = {f.name:sha(f) for f in files}
    lock = dict(done=now(),files=files,splits=PARTS,settings=settings,columns=ALL,
        direct=DIRECT,disrupt=DISRUPT,base_binding=ctx.DYNAMIC,response_pair=PAIRED,
        labels={k:sha(RUN/(k+'.labels.json')) for k in PARTS},
        protocols={k:sha(RUN/k) for k in ('split.json','selection.json','receipts.json','frontier.json')},
        primary='New connected-component test, rolling known tasks, top-1 response vs adaptive incumbent. '
                'Use already available receipt timing. Report mistaken switches among stays and successful '
                'returns among switches separately. Also compare full vs incumbent without receipt information.',
        attribution='response vs timing and direct_matched (same available status, current channel, histories '
                    'and clocks, no learned repeated association features). Separate association permutations. '
                    'These contrasts diagnose information vs modeling gains.',
        selective='On all events including unknown tasks, answer only if p(known)*top mass > .80. '
                  'Wrong cost 5, clarify 1, correct 0. Compare to always ask and apply identical rule to timing. '
                  'Report coverage, incorrect resolutions, new task false accept and raw calibration.',
        slices='Terminal request, switch, stay, only-without-text, natural text, short nonempty <=10 terms, '
               'gap since actual target >= day or >= week, non-API, ties. Old splits strictly regression.',
        ci='Paired 10000 resamples of whole user-repository components, seed 20261215; secondary '
           'regression uses repository. No model selection on test. Script hashes replace file timestamps.')
    save(RUN/'context.lock.json',lock)
    print(sha(RUN/'context.lock.json'),len(files))


if __name__ == '__main__':
    main()
