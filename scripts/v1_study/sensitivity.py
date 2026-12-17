"""The same inputs, with the final-segment overwrite prevented in a separate arm."""
from .common import RUN,read,sha,save,SRC,now


def prepare(original,destination):
    src=RUN/original
    dest=RUN/destination
    cfg=read(src/'light.lock.json')
    save(dest/'diaries.json',read(src/'diaries.json'))
    assert sha(dest/'diaries.json')==cfg['input']
    cfg['comparison']=dict(folder=original,baseline=sha(src/'light.lock.json'),
       noticed='Observed in four development histories, not selected by test performance.',
       treatment='Compose the list returned at add_messages with the remaining list at the final cut. '
                 'No other changes to input, extraction, update or search logic. Reuse the same first '
                 'output if and only if project, stage, full messages and multiplicity match the baseline. '
                 'Revalidate all downstream requests. Report logical and newly generated calls separately.')
    cfg['registered']=now()
    cfg['scripts']['light_complete.py']=sha(SRC/'light_complete.py')
    save(dest/'light.lock.json',cfg)
    print(sha(dest/'light.lock.json'))
