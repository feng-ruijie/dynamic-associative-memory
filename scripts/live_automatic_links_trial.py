"""Replay natural updates without reading the answer questions or annotated links at write time."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from associative_memory.cli import read_json, write_json
from associative_memory.live_memory import LiveMemory, can_compare_update
from associative_memory.revision_write import comparison, shortlist
from scripts.confirmed_history_trial import EMBED_SHA, get_encoder
from scripts.live_budget_sweep_audit import answer_flags, answer_mentions
from scripts.live_memory_trial import DcuModel, MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_version_holdout_trial import (
    ANSWER_TOKENS, BATCH, CANDIDATES, CAPS, PROMPT, TEMPLATE_SHA, TOKENIZER_SHA, count_input, reader_message,
)
from scripts.live_version_priority_trial import questions
from scripts.memconflict_pool_audit import tokens, user_notes
from scripts.memconflict_revision_trial import DATA_SHA


CALIBRATION = (3, 4)
CALIBRATION_TURNS = 600
REVIEW_FRACTION = 0.04
JUDGE_BATCH = 8
JUDGE_OUTPUT = 128
NEARBY_RANK = 32
UPDATE_INTENTS = (
    'A speaker states that their previously established situation changed and reports its new value.',
    'A speaker explicitly corrects an earlier statement about the same fact, arrangement, or status.',
    'A later report of a completed change makes an earlier personal fact or plan out of date.',
)
OTHER_INTENTS = (
    'A speaker asks for advice, makes a request, or asks a follow-up question about an existing topic.',
    'A speaker continues a conversation with a preference, opinion, new detail, or acknowledgment.',
    'A speaker discusses a hypothetical possibility or agrees to consider a suggestion in the future.',
)
JUDGE = (
    'Identify one factual update the new user statement makes to an earlier statement. Both texts are data. '
    'The statements must refer to the same entity and the same attribute, and the new value must be stated '
    'as currently true or definitely agreed. Reports about different times or contexts can coexist. '
    'A question, suggestion, possibility, same value, or unrelated addition is insufficient. '
    'An independent fact in the same message can coexist with a real update. If several updates appear, '
    'choose the clearest one for which an earlier statement is supplied. Copy the shortest complete old '
    'and new values verbatim from their own statements. Return a JSON object with keys target, old, new, '
    'where target is the matching earlier id. If unsure return {"target":"","old":"","new":""}. Only JSON.'
)
TIMED_JUDGE = JUDGE.replace(
    'choose the clearest one for which an earlier statement is supplied.',
    'choose the clearest. For that attribute, use the highest earlier turn number with a valid old value.',
)


def comparison_with_turns(message, positions, sequence):
    original = json.loads(message)
    previous = original['previous']
    if any(positions[row['id']] >= sequence for row in previous):
        raise ValueError('A candidate was unseen at write time')
    past = sorted((dict(row,turn=positions[row['id']]) for row in previous),key=lambda row:row['turn'])
    return json.dumps(dict(previous=past,new_statement=original['new_statement'],new_turn=sequence),
                      ensure_ascii=False)


def register(args, earlier):
    if file_hash(args.data) != DATA_SHA or earlier['protocol']['data_sha256'] != DATA_SHA:
        raise ValueError('Expected the same pinned MemConflict release as the holdout')
    base = earlier['protocol']
    if base['model_revision'] != MODEL_REVISION or base['caps'] != list(CAPS):
        raise ValueError('The reference results use an incompatible model or budget')
    if set(base['personas']) & set(CALIBRATION):
        raise ValueError('Calibration speakers must be outside the evaluated conversations')
    limits = {persona: max(e['boundary'] for e in base['episodes'] if e['persona'] == persona)
              for persona in base['personas']}
    plan = dict(data_sha256=DATA_SHA, reference_sha256=file_hash(args.reference),
                code_sha256=file_hash(Path(__file__)),
                memory_sha256=file_hash(Path('associative_memory/live_memory.py')),
                matcher_sha256=file_hash(Path('associative_memory/revision_write.py')),
                encoder_code_sha256=file_hash(args.encoder), encoder_sha256=EMBED_SHA,
                model_revision=MODEL_REVISION, model_weights=list(SHARD_HASHES), precision='BF16',
                tokenizer_sha256=TOKENIZER_SHA, chat_template_sha256=TEMPLATE_SHA,
                calibration_personas=list(CALIBRATION), calibration_turns=CALIBRATION_TURNS,
                target_review_fraction=REVIEW_FRACTION, update_intents=list(UPDATE_INTENTS),
                other_intents=list(OTHER_INTENTS), write_prompt=TIMED_JUDGE if args.timing_pilot else JUDGE,
                write_batch_size=JUDGE_BATCH,
                write_answer_tokens=JUDGE_OUTPUT, read_prompt=PROMPT, read_batch_size=BATCH,
                read_answer_tokens=ANSWER_TOKENS, caps=list(CAPS), candidate_limit=CANDIDATES,
                limits={str(persona): count for persona, count in limits.items()},
                scope='Every user turn through each held-out conversation cutoff competes for writing. '
                      'The gate threshold is calibrated from unlabeled turns of other speakers. Until the '
                      'answer stage the writer sees only each new turn and earlier unmodified messages. '
                      'Possible links preserve both messages and become visible only at the new turn. '
                      'Repack the plain baseline from the same replay and reuse answers only for exact prompt matches. '
                      'The reference confirmed-link control uses identical questions and reader caps.')
    if args.candidate_audit is not None:
        plan['reranking'] = dict(audit_sha256=file_hash(args.candidate_audit),
                                 reviewed_sha256=file_hash(args.reviewed),
                                 prior_judgments_sha256=file_hash(args.prior_judgments) if args.prior_judgments else None,
                                 arm='clause_rerank', nearby_rank=NEARBY_RANK)
    if args.timing_pilot is not None:
        plan['timed_writer'] = dict(pilot_sha256=file_hash(args.timing_pilot),
                                    pilot_candidates_sha256=file_hash(args.pilot_candidates),
                                    earlier_boundaries=['original','as_of'])
    if args.prior_readout is not None:
        plan['prior_readout_sha256'] = file_hash(args.prior_readout)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'protocol.json'
    if path.is_file() and read_json(path) != plan:
        raise ValueError('The registered automatic link experiment changed')
    write_json(path, plan)

    streams, calibration = {}, []
    with args.data.open(encoding='utf-8') as source:
        for persona, line in enumerate(source):
            if persona in limits:
                streams[persona] = list(user_notes(json.loads(line)))[:limits[persona]]
            elif persona in CALIBRATION:
                calibration.extend(list(user_notes(json.loads(line)))[:CALIBRATION_TURNS])
    if any(len(streams[persona]) != count for persona, count in limits.items()):
        raise ValueError('The conversation is shorter than the registered stream')
    print('REGISTERED',len(streams),'conversations',sum(limits.values()),'turns',flush=True)
    return plan, streams, calibration


def prepare(args, plan, streams, calibration, encoder):
    path = args.output/'candidates.json'
    positive = encoder.encode_many(['\n'+text for text in UPDATE_INTENTS])
    negative = encoder.encode_many(['\n'+text for text in OTHER_INTENTS])

    def margins(notes):
        embedded = encoder.encode_many(['\n'+row['text'] for row in notes])
        return (embedded @ positive.T).max(axis=1) - (embedded @ negative.T).max(axis=1)

    reference = margins(calibration)
    if path.is_file():
        ready = read_json(path)
        if ready['protocol'] != plan:
            raise ValueError('Cached write candidates differ from the registration')
        for notes in streams.values():
            margins(notes)
        return ready
    threshold = float(np.quantile(reference, 1-REVIEW_FRACTION))
    ready = dict(protocol=plan, calibration_count=len(calibration), threshold=threshold,
                 calibration_selected=int((reference >= threshold).sum()), streams={}, candidates=[])
    for persona, notes in streams.items():
        scores = margins(notes)
        timeline = []
        counts = Counter()
        for seq, (note, margin) in enumerate(zip(notes, scores, strict=True), 1):
            message = note['text']
            counts['turns'] += 1
            if margin >= threshold:
                counts['selected'] += 1
                if timeline and can_compare_update(message):
                    candidates = shortlist(timeline, message.strip(), encoder)
                    if candidates:
                        ready['candidates'].append(dict(persona=persona, seq=seq, id=note['id'], margin=float(margin),
                                                        sources=[r['turn_id'] for r in candidates],
                                                        message=comparison(candidates, message)))
                        counts['compared'] += 1
            timeline.append(dict(turn_id=note['id'], seq=seq, content=message, topic='', replaces=None))
        ready['streams'][str(persona)] = dict(counts)
        print('CANDIDATES',persona,dict(counts),flush=True)
    write_json(path,ready)
    return ready


def get_reader(args):
    for name, expected in [('tokenizer.json', TOKENIZER_SHA), ('chat_template.jinja', TEMPLATE_SHA)]:
        if file_hash(args.model_dir/name) != expected:
            raise ValueError(f'Tokenizer differs: {name}')
    return DcuModel(args.model_dir, args.output/'receipts')


def prepare_reranked(args, plan, streams, calibration, encoder):
    reviewed = read_json(args.reviewed)
    audit = read_json(args.candidate_audit)
    provenance = audit['protocol']
    if (provenance['candidates_sha256'] != plan['reranking']['reviewed_sha256']
            or provenance['reference_sha256'] != plan['reference_sha256']
            or provenance['encoder_code_sha256'] != plan['encoder_code_sha256']):
        raise ValueError('The reranking did not use the registered write requests and encoder')
    previous = {(row['persona'],row['id']):row for row in reviewed['candidates']}
    proposed = {(row['persona'],row['id']):row for row in audit['candidates']}
    if (previous.keys()!=proposed.keys() or len(previous)!=len(reviewed['candidates'])
            or len(proposed)!=len(audit['candidates'])):
        raise ValueError('Reranking must cover every registered write request exactly once')
    histories = {persona:{row['id']:(i,row['text']) for i,row in enumerate(notes,1)}
                 for persona,notes in streams.items()}
    pilot_requests = None
    if 'timed_writer' in plan:
        fixed = read_json(args.pilot_candidates)['candidates']
        pilot_requests = {(row['persona'],row['id']):row for row in fixed}
        if pilot_requests.keys()!=previous.keys() or len(fixed)!=len(previous):
            raise ValueError('The timed pilot used a different set of write requests')
    candidates = []
    for key, row in previous.items():
        persona, identity = key
        proposal = proposed[key]['sources']
        if row['sources']!=proposal['offered']:
            raise ValueError('The original candidates differ from the reranking audit')
        ids = proposal[plan['reranking']['arm']]
        at, message = histories[persona][identity]
        if (row['seq']!=at or not can_compare_update(message) or not ids
                or len(ids)>provenance['limit'] or len(set(ids))!=len(ids)
                or any(source not in histories[persona] or histories[persona][source][0]>=at for source in ids)):
            raise ValueError('A reranked candidate was outside the visible history')
        prior = [dict(turn_id=source,topic='',content=histories[persona][source][1]) for source in ids]
        base_request = comparison(prior,message)
        item = dict(row,sources=ids,message=base_request)
        if 'timed_writer' in plan:
            if pilot_requests[key] != item:
                raise ValueError('A reranked request differs from the timed pilot input')
            item['judge_message'] = comparison_with_turns(
                base_request,{source:histories[persona][source][0] for source in ids},at)
        candidates.append(item)
    # Use the original embedding batch boundaries for the question-time control.
    for texts in (UPDATE_INTENTS,OTHER_INTENTS):
        encoder.encode_many(['\n'+text for text in texts])
    encoder.encode_many(['\n'+row['text'] for row in calibration])
    for notes in streams.values():
        encoder.encode_many(['\n'+row['text'] for row in notes])
    prepared = dict(reviewed,protocol=plan,candidates=candidates)
    write_json(args.output/'candidates.json',prepared)
    print('RERANKED',len(candidates),'reviewed messages',flush=True)
    return prepared


def writer_message(row):
    return row.get('judge_message',row['message'])


def writer_input_size(tokenizer, prompt, message):
    chat = [dict(role='system',content=prompt),dict(role='user',content=message)]
    return len(tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=True,
                                             enable_thinking=False,return_dict=True)['input_ids'])


def cached_timing_answers(args, plan, candidates, tokenizer):
    pilot = read_json(args.timing_pilot)
    config = pilot['protocol']
    actual = dict(candidate_sha256=plan['timed_writer']['pilot_candidates_sha256'],
                  reference_sha256=plan['reference_sha256'],model_revision=plan['model_revision'],
                  weights=plan['model_weights'],prompt=plan['write_prompt'],
                  batch_size=plan['write_batch_size'],output_tokens=plan['write_answer_tokens'])
    if any(config.get(field)!=value for field,value in actual.items()):
        raise ValueError('The timed pilot used different candidates or writer settings')
    by_key = {(row['persona'],row['id']):row for row in candidates}
    cached = {}
    for prior in pilot['rows']:
        row = by_key[prior['persona'],prior['id']]
        message = writer_message(row)
        if prior['sources']!=row['sources'] or prior['revised_input']!=writer_input_size(tokenizer,plan['write_prompt'],message):
            raise ValueError('A timed request differs from its cached pilot')
        cached[message] = prior['answer']
    return cached


def verify_candidates(args, plan, prepared, reader):
    path = args.output/'judgments.json'
    if path.is_file():
        known = read_json(path)
        if known['protocol'] != plan or len(known['rows']) != len(prepared['candidates']):
            raise ValueError('Cached predictions have a different registration')
        return known
    candidates = prepared['candidates']
    cached = {}
    if args.timing_pilot is not None:
        cached = cached_timing_answers(args,plan,candidates,reader.tokenizer)
    elif args.prior_judgments is not None:
        previous = read_json(args.prior_judgments)
        for key in ('model_revision','model_weights','write_prompt','write_answer_tokens','write_batch_size',
                    'tokenizer_sha256','chat_template_sha256'):
            if previous['protocol'][key]!=plan[key]:
                raise ValueError('The earlier judgments used a different writer')
        cached = {row['message']:row['answer'] for row in previous['rows']}
    prompt = plan['write_prompt']
    requests = list(dict.fromkeys(writer_message(row) for row in candidates))
    fresh = [msg for msg in requests if msg not in cached]
    generated = reader.generate_many(prompt,fresh,JUDGE_OUTPUT,JUDGE_BATCH) if fresh else []
    cached.update(zip(fresh,generated,strict=True))
    rows = [dict(row,answer=cached[writer_message(row)]) for row in candidates]
    input_tokens = sum(writer_input_size(reader.tokenizer,prompt,message) for message in requests)
    known = dict(protocol=plan, rows=rows, unique_requests=len(requests), input_tokens=input_tokens,
                 new_requests=len(fresh))
    write_json(path,known)
    return known


def replay(memory, persona, notes, encoder, judgments, *, frozen_candidates=False):
    edges, outcomes = {}, {}
    for seq, note in enumerate(notes, 1):
        pending = judgments.get((persona,note['id']))
        if pending is None:
            memory.append('history',note['id'],note['text'])
            continue

        def judge(candidates, message):
            if seq != pending['seq'] or comparison(candidates,message) != pending['message']:
                raise RuntimeError('The online write path has different candidates than the frozen request')
            return pending['answer']

        ids = pending['sources'] if frozen_candidates else None
        result = memory.receive('history',note['id'],note['text'],encoder=encoder,judge=judge,candidate_ids=ids)
        outcomes[note['id']] = result['status']
        if 'possible_change' in result:
            edges[note['id']] = result['possible_change']
    return edges, outcomes


def prepare_answers(memory, persona, entries, encoder, tokenizer, policies):
    packed = []
    for index, entry in entries:
        first, middle, latest = entry['witnesses']
        for question in entry['questions']:
            kind = question['kind']
            boundary = question.get('as_of',entry['boundary'])
            wanted = {'current':latest,'previous':middle,'as_of':middle,'original':first}[kind]

            @lru_cache(maxsize=2048)
            def input_for(context):
                return count_input(tokenizer,reader_message(context,boundary,question['text']))

            for cap in CAPS:
                def recall(view, follow_possible, possible_rank_limit=None):
                    return memory.recall('history', question['text'], view=view, as_of=boundary,
                                         follow_possible=follow_possible, encoder=encoder, limit=CANDIDATES+2,
                                         candidate_limit=CANDIDATES,budget_bytes=50_000_000,
                                         context_fits=lambda ctx: input_for(ctx)<=cap,
                                         possible_rank_limit=possible_rank_limit)

                plain = recall('history',False)
                plain_count = input_for(plain['context'])
                for policy, rank_limit in policies.items():
                    linked = recall('linked_history',True,rank_limit)
                    context = linked['context']
                    count = input_for(context)
                    if (max(count,plain_count)>cap or linked['as_of']!=boundary or plain['as_of']!=boundary
                            or any(row['seq']>boundary for found in (plain,linked) for row in found['records'])):
                        raise ValueError('Automatic retrieval exceeded the input or time boundary')
                    sources = linked['source_ids']
                    packed.append(dict(episode=index,persona=persona,kind=kind,boundary=boundary,cap=cap,policy=policy,
                                       sources=sources,input_tokens=count,witness=wanted in sources,
                                       both_versions=middle in sources and latest in sources,
                                       message=reader_message(context,boundary,question['text']),
                                       history_input_tokens=plain_count, history_witness=wanted in plain['source_ids'],
                                       history_sources=plain['source_ids'],
                                       history_message=reader_message(plain['context'],boundary,question['text']),
                                       expected=question['expected'],alternatives=question['alternatives']))
            input_for.cache_clear()
    return packed


def transition_audit(episodes, judgments, edges):
    result = []
    for entry in episodes:
        for i in (1,2):
            previous, current = entry['witnesses'][i-1:i+1]
            persona = entry['persona']
            considered = judgments.get((persona,current))
            found = edges[persona].get(current)
            result.append(dict(persona=persona,field=entry['field'],previous=previous,current=current,
                               compared=considered is not None,
                               target_visible=considered is not None and previous in considered['sources'],
                               exact_target=found is not None and found['target']==previous,
                               expected_values=found is not None and all(
                                   answer_mentions(tokens(found[key]), expected)
                                   for key,expected in zip(('old','new'),entry['values'][i-1:i+1],strict=True)),
                               proposed=found))
    return result


def evaluation_entries(earlier, streams, with_snapshots):
    entries = list(enumerate(earlier['protocol']['episodes']))
    if not with_snapshots:
        return entries
    positions = {persona:{row['id']:i for i,row in enumerate(notes,1)} for persona,notes in streams.items()}
    return [(index,dict(entry,questions=questions(entry,*[positions[entry['persona']][source]
                                                         for source in entry['witnesses'][:2]])[:4]))
            for index,entry in entries]


def cached_readout(plan, recorded):
    settings = ('reference_sha256','model_revision','model_weights','precision','tokenizer_sha256',
                'chat_template_sha256','read_prompt','read_answer_tokens','read_batch_size')
    if any(recorded['protocol'].get(key)!=plan[key] for key in settings):
        raise ValueError('Cached read answers use a different corpus or reader configuration')
    exact = {}
    for row in recorded['rows']:
        for key,answer in [('history_message_sha256','history_answer'),('message_sha256','answer')]:
            if exact.setdefault(row[key],row[answer])!=row[answer]:
                raise ValueError('One cached prompt has conflicting answers')
    return exact


def read_answers(args, earlier, prepared, plan, streams, encoder, reader, judgments):
    entries = evaluation_entries(earlier,streams,'timed_writer' in plan)
    baseline = {(r['episode'],r['kind'],r['cap'],r['view']):r for r in earlier['rows']}
    votes = {(r['persona'],r['id']):r for r in judgments['rows']}
    all_edges, all_outcomes, packed = {}, {}, []
    policies = {'automatic':None}
    if 'reranking' in plan:
        policies['nearby_links'] = plan['reranking']['nearby_rank']
    for persona, notes in streams.items():
        with LiveMemory(':memory:') as memory:
            edges, outcomes = replay(memory, persona, notes, encoder, votes, frozen_candidates='reranking' in plan)
            all_edges[persona], all_outcomes[persona] = edges, outcomes
            packed.extend(prepare_answers(memory,persona,[(i,e) for i,e in entries if e['persona']==persona],
                                          encoder,reader.tokenizer,policies))
        print('REPLAYED', persona, len(notes), len(edges), len(packed), flush=True)
    audit = transition_audit([entry for _,entry in entries],votes,all_edges)
    if len(packed) != sum(len(entry['questions']) for _,entry in entries)*len(CAPS)*len(policies):
        raise ValueError('Missing registered questions')
    answers = {row['message']:row['answer'] for row in earlier['rows']}
    requests = list(dict.fromkeys(row[key] for row in packed for key in ('history_message','message')))
    reused_readouts = 0
    if args.prior_readout is not None:
        exact = cached_readout(plan,read_json(args.prior_readout))
        for message in requests:
            digest = sha256(message.encode()).hexdigest()
            if message not in answers and digest in exact:
                answers[message] = exact[digest]
                reused_readouts += 1
    fresh = [message for message in requests if message not in answers]
    answers.update(zip(fresh,reader.generate_many(PROMPT,fresh,ANSWER_TOKENS,BATCH),strict=True))
    for row in packed:
        key = (row['episode'],row['kind'],row['cap'])
        plain, confirmed = baseline.get((*key,'history')), baseline.get((*key,'linked_history'))
        history_message = row.pop('history_message')
        message = row.pop('message')
        history_answer, reply = answers[history_message], answers[message]
        history_flags = answer_flags(history_answer,row['expected'],row['alternatives'])
        row.update(answer=reply, **answer_flags(reply,row['expected'],row['alternatives']),
                   history_correct=history_flags['correct'],confirmed_correct=confirmed['correct'] if confirmed else None,
                   history_answer=history_answer, history_repacked=plain is not None and history_message!=plain['message'],
                   history_message_sha256=sha256(history_message.encode()).hexdigest(),
                   changed_context=message!=history_message, message_sha256=sha256(message.encode()).hexdigest())
    comparison_summary = {'latest': [], 'earlier_boundaries': []}
    for name,kinds in [('latest',('current','previous')),('earlier_boundaries',('as_of','original'))]:
        for policy in policies:
            for cap in CAPS:
                group = [r for r in packed if r['cap']==cap and r['policy']==policy and r['kind'] in kinds]
                if group:
                    comparison_summary[name].append(dict(policy=policy,cap=cap,n=len(group),
                                           changed=sum(r['changed_context'] for r in group),
                                           history_correct=sum(r['history_correct'] for r in group),
                                           automatic_correct=sum(r['correct'] for r in group),
                                           annotated_correct=sum(r['confirmed_correct'] for r in group) if name=='latest' else None,
                                           wins=sum(r['correct'] and not r['history_correct'] for r in group),
                                           losses=sum(r['history_correct'] and not r['correct'] for r in group),
                                           witness=sum(r['witness'] for r in group),
                                           history_witness=sum(r['history_witness'] for r in group),
                                           mean_history_input=mean(r['history_input_tokens'] for r in group),
                                           mean_input=mean(r['input_tokens'] for r in group)))
    summary = dict(stream_turns=sum(len(notes) for notes in streams.values()),
                   gate_selected=sum(s.get('selected',0) for s in prepared['streams'].values()),
                   compared=len(votes),matcher_input_tokens=judgments['input_tokens'],
                   advisory_links=sum(len(edges) for edges in all_edges.values()),
                   write_outcomes=dict(Counter(status for rows in all_outcomes.values() for status in rows.values())),
                   transitions=len(audit),transition_compared=sum(r['compared'] for r in audit),
                   transition_target_visible=sum(r['target_visible'] for r in audit),
                   transition_exact_target=sum(r['exact_target'] for r in audit),
                   transition_expected_values=sum(r['expected_values'] for r in audit),
                   history_repacked=sum(r['history_repacked'] for r in packed if r['policy']=='automatic'),
                   new_matcher_requests=judgments.get('new_requests',judgments['unique_requests']),
                   new_read_prompts=len(fresh),reused_readouts=reused_readouts,
                   comparisons=comparison_summary['latest'],snapshot_comparisons=comparison_summary['earlier_boundaries'])
    write_json(args.output/'results.json',dict(protocol=plan,summary=summary,stream_counts=prepared['streams'],
                                              links=all_edges,transition_audit=audit,rows=packed))
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','run'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--candidate-audit',type=Path)
    parser.add_argument('--reviewed',type=Path)
    parser.add_argument('--prior-judgments',type=Path)
    parser.add_argument('--timing-pilot',type=Path)
    parser.add_argument('--pilot-candidates',type=Path)
    parser.add_argument('--prior-readout',type=Path,help='Reuse answers only for exact matching read prompts')
    args = parser.parse_args()
    if args.phase=='run' and args.model_dir is None:
        parser.error('run needs --model-dir')
    if bool(args.candidate_audit)!=bool(args.reviewed):
        parser.error('reranking needs --candidate-audit and --reviewed')
    if bool(args.timing_pilot)!=bool(args.pilot_candidates) or args.timing_pilot and not args.candidate_audit:
        parser.error('the timed writer needs its pilot, the pilot candidates, and reranking inputs')
    earlier = read_json(args.reference)
    plan, streams, calibration = register(args,earlier)
    encoder = get_encoder(args.encoder)
    if args.candidate_audit is None:
        prepared = prepare(args,plan,streams,calibration,encoder)
    else:
        prepared = prepare_reranked(args,plan,streams,calibration,encoder)
    if args.phase=='run':
        reader = get_reader(args)
        votes = verify_candidates(args,plan,prepared,reader)
        read_answers(args,earlier,prepared,plan,streams,encoder,reader,votes)
