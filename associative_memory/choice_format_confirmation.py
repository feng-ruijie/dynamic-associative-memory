"""Apply the registered output-format comparison to a new dialogue."""
import argparse
from pathlib import Path

from . import choice_format_trial as format_trial
from .cli import read_json, write_json
from .model_cache import ModelCache, ROOT
from .usage_data import digest


def confirm(run, out):
    registration = read_json(out/'registration.json')
    source = run/'protocol.json'
    if (registration['benchmark_sha256']!=digest(source)
            or registration['method_sha256']!=digest(Path(format_trial.__file__))):
        raise ValueError('Registered benchmark or format method changed')
    cases,protocol = format_trial.cases(run)
    if registration['questions']!=[case['index'] for case in cases]:
        raise ValueError('The fresh candidate sample differs from the registered set')
    cache = ModelCache(max_calls=16*len(format_trial.ARMS),context_length=protocol['server_context'])
    if cache.digests!=read_json(run/'inference.json')['digests']:
        raise ValueError('Local generation model changed')
    rows = [format_trial.evaluate(cache,case,protocol['choice_temperature']) for case in cases]
    summaries = {arm:format_trial.measure(rows,arm) for arm in format_trial.ARMS}
    keeps = all(r['author_enum']['accepted'] is True for r in rows
                if r['supported'] and r['author_free']['accepted'] is True)
    gained = summaries['author_enum']['traps_rejected']-summaries['author_free']['traps_rejected']
    passed = keeps and gained>0
    write_json(out/'scores.json',dict(registration=registration,verified_benchmark_sha256=digest(run/'scores.json'),
               summary=summaries,confirmed=passed,preserved_baseline_accepted_positives=keeps,
               extra_correct_trap_rejections=gained,cases=rows,calls=cache.log,cloud_calls=0))
    print(protocol['namespace'],summaries,'confirmed:',passed,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/official_replication_42')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/choice_format_conv42')
    args = parser.parse_args()
    confirm(args.run,args.output)
