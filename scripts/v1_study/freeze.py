"""Pre-registration for the independent 600-query multi-method study."""
from pathlib import Path
from .common import SRC,ROOT,RUN,CORE,now,read,sha,save,files,READER
from . import recall,challenge
from associative_memory.v1.ranking import Settings,POLICIES
from dataclasses import asdict

LOCK=RUN/'protocol.json'


def verify():
    cfg=read(LOCK)
    for file,expected in cfg['inputs'].items():
        assert sha(ROOT/file)==expected,file
    assert cfg['parameters']==asdict(Settings())
    return cfg


def main():
    source=[CORE/(k+'.py') for k in ('__init__','journal','evidence','intent','request','ranking','engine','materials')]
    source+=[CORE.parent/(k+'.py') for k in ('session_recall','local_binding','memory_path','episode_change',
                     'context_binding','directive_ledger','scoped_planner','scope_memory','task_resume')]
    source+=[SRC/(k+'.py') for k in ('common','freeze','independent','challenge','episodes','measures','diary',
         'light','light_complete','sensitivity','batch','lm_probe','vectors','embedding','frontend','native','recall')]
    source+=[READER,recall.TOKENIZER,RUN/'intent-dev/report.json',RUN/'intent-regression/report.json',
             RUN/'lm-dev/archived.tar.gz',RUN/'lm-cover-dev/archived.tar.gz',
             RUN/challenge.DEV/'native/summary.json',RUN/challenge.DEV/'initial-report.json']
    assert not (RUN/'independent/answers.json').exists()
    protocol=dict(registered=now(),inputs=files(source),parameters=asdict(Settings()),methods=list(POLICIES),
        external=list(recall.ARMS),evidence=dict(k=recall.K,token_limit=recall.BUDGET,
            top60='LightMem combined top 60, no evidence cap, secondary only. All questions have identical '
                'candidate letters, prompt instructions, clock, current request, and state engine. '
                'Matched arms use at most twelve complete records and 1536 Qwen tokens; chronological display.'),
        primary=['Complete original-action accuracy of V1 versus simple daily capped .8 decay.',
                 'Matched evidence-only memory choice: V1 source cards versus LightMem original LoCoMo ingest.'],
        secondary=['Compare covered LightMem to original, also compare 60-memory retrieval. Full journal, '
                 'recency and dense similarity are controls. Compare absolute task choice, full plan and costs.',
                 'Separate no-abstention, semantic, single-use, count, decay, adaptive, no-shift, no-context, '
                 'no-linked-material and permutation controls. Never substitute oracle scores for end-to-end.',
                 'Report needed and excess asks, wrong answers, coverage, evidence recovery, exact parameters, '
                 'both worlds correct, gap and language, clean and irregular portions. Nonzero claims are not required.'],
        design='50 new projects, each with two bound histories. 100 prefixes, six independent downstream '
               'queries each. Identical wordings and visible roster within a pair. Profile halves have '
               'regular vs irregular retained histories. Intervals use paired complete project bootstrap '
               '10000 draws, seed 20261216, nominal 95% and two-primary Bonferroni 97.5% for both endpoints. '
               'This is controlled simulation. No scores used for selecting episodes or exposures.',
        fairness='All methods see the same pre-query facts. The client supplies task bindings and operation receipts. '
                 'The structured policies receive typed observations; LightMem ingests a serialized chronological '
                 'diary including task bindings, state, page, tags, one-off operations and explicit natural-language '
                 'scope changes. The same 4B reader maps retrieved evidence to a discrete task or complete role '
                 'tuple. Scope codes are not sent to that reader. Also report V1 with its own state-aware policy. '
                 'These are separate questions, not interchangeable scores.',
        baseline='LightMem upstream 80211869f55e9c2276a7e7f564356d6cb03b7d8c; pinned LoCoMo flat extraction '
                 'prompt and offline updates, 0.90 cutoff. BF16 local transport. Original final-turn flush primary. '
                 'Independent sensitivity keeps already emitted segments. No handling based on correctness.',
        score='Correct complete plan = strict JSON equality of action, task, relevant tool, all effective '
              'arguments or run ID and status. Error descriptions and displayed alternatives excluded. '
              'Invalid output counts as a miss; an active blocking invalid write earns no clarification credit. '
              'A memory choice returns a candidate ID or Q for clarification. A wrong linked tuple is incorrect. '
              'Loss = 5 wrong, 1 unnecessary clarification, 0 correct. No decision is execution authority.',
        language='Intent uses the four-class JSON prompt selected on development. Only the natural-language '
                 'request is input. Explicit parameter slots are parsed separately. The writer recognizes '
                 'scope text; typed reference effects are diagnostic only.',
        leakage='Holdout labels stay local. Per-project state is isolated and all events strictly precede probes. '
                'Only observed requests, not previous simulated answers, may be stored. Record every raw '
                'completion once. No retries or selective removals for malformed, refused or capped generations.')
    save(LOCK,protocol)
    verify()
    print(sha(LOCK))


if __name__=='__main__':
    assert __debug__
    main()
