"""Full chronological, local 4B LightMem rerun on the frozen 32 MemConflict questions."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
from itertools import groupby
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from associative_memory.cli import read_json, write_json
from scripts.live_amem_nonchange_trial import StructuredReader
from scripts.live_automatic_links_trial import writer_input_size
from scripts.live_memory_trial import MODEL_REVISION, SHARD_HASHES, file_hash
from scripts.live_nonchange_baseline import COHORT_SHA, DATA_SHA, load_sample, reader_pins


BATCH = 12
LIMIT = 16000


def save(path, data):
    temp = path.with_suffix('.tmp')
    write_json(temp, data)
    temp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LocalCalls:
    def __init__(self, reader, out, trial):
        self.reader = reader
        self.out = out
        self.trial = trial
        self.tokenizer = reader.tokenizer
        self.grammar = StructuredReader(reader, out/'structured')
        self.path = out/'validated-writes'
        self.path.mkdir(exist_ok=True)

    def generate(self, *args):
        return self.reader.generate(*args)

    def constrained(self, system, message, schema, limit):
        import torch
        batch = self.tokenizer.apply_chat_template(
            [dict(role='system',content=system),dict(role='user',content=message)],
            tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt',
        ).to(self.reader.device)
        with torch.inference_mode():
            return self.grammar.generate_constrained(batch,schema,limit)[0]

    def validate(self, text, ids):
        self.trial.checked_facts(text)
        from lightmem.memory.utils import clean_response
        if any(fact['source_id'] not in ids for fact in clean_response(text)):
            raise ValueError('source_id absent from input')

    def _batch(self, system, texts, limit):
        import torch
        try:
            return self.reader.generate_many(system,texts,limit,len(texts))
        except torch.OutOfMemoryError:
            if len(texts) == 1:
                raise
        torch.cuda.empty_cache()
        mid = len(texts)//2
        print('LIGHTMEM_BATCH_REDUCED',len(texts),mid,flush=True)
        return self._batch(system,texts[:mid],limit) + self._batch(system,texts[mid:],limit)

    def generate_many(self, system, texts, limit, batch_size):
        paths = {msg:self.path/(sha256(json.dumps([system,msg,limit],ensure_ascii=False).encode()).hexdigest()+'.json')
                 for msg in texts}
        missing = [msg for msg,path in paths.items() if not path.is_file()]
        if missing:
            print('LIGHTMEM_WRITE_BATCH',len(missing),flush=True)
            replies = self._batch(system,missing,limit)
            for msg,text in zip(missing,replies,strict=True):
                ids = sorted({int(i) for i in re.findall(r'(?m)^(?:\[[^\n\]]+\] )?(\d+)\.user:',msg)})
                if not ids:
                    raise ValueError('Missing user source IDs in LightMem request')
                row = dict(system=system,input=msg,output=text,retried=False)
                try:
                    self.validate(text,ids)
                except ValueError as error:
                    row.update(initial_output=text, initial_error=str(error), retried=True)
                    schema = dict(type='object',required=['data'],properties=dict(data=dict(type='array',items=dict(
                        type='object',required=['fact','source_id'],properties=dict(
                            fact=dict(type='string'),source_id=dict(type='integer',enum=ids))))))
                    row['output'] = self.constrained(system,msg,schema,limit)
                    try:
                        self.validate(row['output'],ids)
                    except ValueError:
                        save(paths[msg].with_suffix('.failed'),row)
                        raise
                row['input_tokens'] = writer_input_size(self.tokenizer,system,msg)
                row['output_text_tokens'] = len(self.tokenizer(row['output'],add_special_tokens=False).input_ids)
                save(paths[msg],row)
        return [read_json(paths[msg])['output'] for msg in texts]


def ranked_evidence(memory, question):
    original = memory.embedding_retriever.search
    found = []
    def capture(*args,**kwargs):
        values = original(*args,**kwargs)
        found.extend(values)
        return values
    memory.embedding_retriever.search = capture
    try:
        memory.retrieve(question,limit=5)
    finally:
        memory.embedding_retriever.search = original
    return [dict(rank=i,memory=v['payload']['memory'],timestamp=v['payload']['time_stamp'],
                 score=float(v['score']),id=str(v['id'])) for i,v in enumerate(found,1)]


def run(reader,out,start):
    official = load_module('full32_official',out/'sources/memconflict_official.py')
    trial = load_module('full32_trial',out/'sources/trial.py')
    source = Path('.local/baselines/lightmem-upstream')
    if subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()!=trial.REVISION:
        raise ValueError('LightMem revision changed')
    upstream_dir = out/'sources/upstream'
    driver = official.upstream(upstream_dir,'eval_a_mem')
    scorer = official.upstream(upstream_dir,'eval_scoring')
    cohort = Path('runs/scnet-live-memconflict-predecessor/results/protocol.json')
    data = Path('.local/datasets/memconflict/Step4_4.jsonl')
    cases, histories = load_sample(cohort,data)
    case_keys = [(x['persona'],x['session'],x['id']) for x in cases]
    registered = read_json(out/'sources/cohort32.json')
    if set(case_keys) != set(map(tuple,registered['case_keys'])) or len(cases)!=32:
        raise ValueError('Question cohort changed')
    corpus_ids = {i:json.loads(line)['ID'] for i,line in enumerate(data.open(encoding='utf-8')) if i in histories}
    args = SimpleNamespace(model_dir=Path('.local/scnet_models/Qwen3.5-4B'),
        embedding=Path('.local/scnet_models/all-MiniLM-L6-v2'),
        compressor=Path('.local/scnet_models/llmlingua-2-bert-base-multilingual-cased-meetingbank'),write_limit=LIMIT)
    config = trial.conf(args)
    pins = reader_pins(args.model_dir)
    plan = dict(model='Qwen3.5-4B',model_revision=MODEL_REVISION,weights=list(SHARD_HASHES),
        tokenizer_sha256=pins['tokenizer_sha256'],template_sha256=pins['template_sha256'],data_sha256=DATA_SHA,
        cohort_sha256=COHORT_SHA,case_keys=[list(k) for k in case_keys],lightmem_revision=trial.REVISION,
        memconflict_revision=official.REVISION,local_config=config,max_writer_tokens=LIMIT,write_batch=BATCH,
        eos_ids=reader.model.generation_config.eos_token_id,temperature=0,thinking=False,answer_top_k=3,stored_top_k=5,
        precision='BF16',attention='eager',answer_cap=4096,judge_cap=4096,external_api_calls=0,
        text_embedder_sha256=file_hash(args.embedding/'model.safetensors'),
        compressor_sha256=file_hash(args.compressor/'model.safetensors'),
        local_files={name:file_hash(out/'sources'/name) for name in ('full.py','trial.py','cohort32.json')},
        writing='Fresh extraction and index; strict complete facts, same-prompt constrained retry on format/source errors.',
        judgment='Local 4B using upstream MemConflict judge rubric. Counts any upstream fallback separately.')
    if (out/'protocol.json').exists() and read_json(out/'protocol.json') != plan:
        raise ValueError('Registered protocol changed')
    save(out/'protocol.json',plan)
    proxy = LocalCalls(reader,out,trial)
    native,calls,generate = trial.setup(source,proxy,BATCH,LIMIT,False)
    grouped = defaultdict(list)
    for case in cases:
        grouped[case['persona'],case['boundary']].append(case)
    final = []
    def answer_request(system_prompt,user_prompt,**kwargs):
        text = reader.generate(system_prompt,user_prompt,4096)
        n = writer_input_size(reader.tokenizer,system_prompt,user_prompt)
        m = len(reader.tokenizer(text,add_special_tokens=False).input_ids)
        return text,dict(prompt_tokens=n,input_tokens=n,output_tokens=m,total_tokens=n+m,total_cost_usd=0)
    driver.llm_request = answer_request
    for person, notes in histories.items():
        completed = out/f'persona-{person}.json'
        if completed.exists():
            prior = read_json(completed)
            native.GLOBAL_TOPIC_IDX = prior['topic_end']
            final.append(prior)
            continue
        attempt = out/'indexes'/f'{person}-{uuid4().hex[:10]}'
        attempt.parent.mkdir(exist_ok=True)
        config = trial.conf(args)
        config['embedding_retriever']['configs'].update(path=str(attempt),on_disk=True)
        memory = native.LightMemory.from_config(config)
        pending_sessions, pending_prompts, questions = [], set(), []
        total_entries = completed_sessions = 0
        def apply_window():
            nonlocal total_entries, completed_sessions
            ready = generate(pending_prompts)
            for boundary,sid,pending in pending_sessions:
                memory.manager.ready = ready
                try:
                    responses = memory.manager.meta_text_extract(**pending['extract'])
                finally:
                    memory.manager.ready = {}
                conversion = {k:v for k,v in pending['convert'].items() if k!='extracted_results'}
                total_entries += trial.write_verified_session(memory,native,responses,conversion)
                completed_sessions += 1
                at_boundary = grouped[person,boundary]
                if at_boundary:
                    memory.construct_update_queue_all_entries()
                    memory.offline_update_all_entries(score_threshold=trial.SLEEP_THRESHOLD,max_workers=2)
                for case in at_boundary:
                    retrieved = ranked_evidence(memory,case['question'])
                    context = driver.Build_Retrieved_Memory_Context(retrieved[:3],str(corpus_ids[person]))
                    text,cost,ms = driver.Generate_Answer_With_Retrieved_Memory(driver.A_MEM_ANSWER_SYSTEM_PROMPT,
                                                                                context,case['question'])
                    questions.append(dict(Session_ID=sid, question_id=case['id'], question=case['question'],
                        answer=case['reference'],conflict_type=case['kind'], Model_Answer=text, Retrieved_Memories=retrieved,
                        Actual_Top_K=3,answer_usage=cost,answer_ms=ms,persona=person,boundary=boundary))
                    print('LIGHTMEM_FULL_ANSWER',person,sid,case['id'],flush=True)
            save(out/'progress.json',dict(at=datetime.now(timezone.utc).isoformat(),persona=person,
                sessions=completed_sessions,written=total_entries,unique_writer_receipts=len(list(proxy.path.glob('*.json'))),
                questions=len(questions)+sum(len(x['questions']) for x in final)))
            print('LIGHTMEM_FULL_WINDOW',person,completed_sessions,total_entries,'notes',flush=True)
            pending_sessions.clear()
            pending_prompts.clear()
        for sid, group in groupby(enumerate(notes,1),key=lambda pair:pair[1]['session']):
            batch = list(group)
            messages = [dict(role=role,content=text,time_stamp=str(n['date'])) for _,n in batch
                        for role,text in [('user',n['text']),('assistant','')]]
            pending = trial.capture_session(native,memory,messages)
            pending_sessions.append((batch[-1][0],sid,pending))
            pending_prompts.update(pending['prompts'])
            if len(pending_prompts)>=BATCH:
                apply_window()
        if pending_sessions:
            apply_window()
        if not total_entries:
            raise ValueError(f'No index entries for persona {person}')
        memory.embedding_retriever.client.close()
        result=dict(persona=person,ID=corpus_ids[person],questions=questions,index_path=str(attempt),indexed_entries=total_entries,
                    sessions=completed_sessions,visible_messages=len(notes),topic_end=native.GLOBAL_TOPIC_IDX)
        save(completed,result)
        final.append(result)
    allq=[q for p in final for q in p['questions']]
    if set((q['persona'],q['Session_ID'],q['question_id']) for q in allq)!=set(case_keys) or len(allq)!=32:
        raise ValueError('Incomplete answer cohort')
    save(out/'predictions.json',final)
    def judge_request(system_prompt,user_prompt,**kwargs):
        text, cost = answer_request(system_prompt,user_prompt)
        match = re.search(r'\{.*\}',text,re.S)
        return json.loads(match.group(0) if match else text),cost
    scorer.project_llm_request = judge_request
    grades=[]
    for q in allq:
        verdict,cost=scorer.Evaluate_Single_Question(q,['Model_Answer'],True,5)
        grades.append(dict(persona=q['persona'],session=q['Session_ID'],id=q['question_id'],kind=q['conflict_type'],
                           verdict=verdict,cost=cost))
        save(out/'judgments.json',grades)
    totals = defaultdict(list)
    for g in grades:
        totals[g['kind']].append(g['verdict']['Metrics'][g['kind'].split('_')[0]+'_answer_accuracy'])
    save(out/'results.json',dict(protocol=plan,answer_accuracy_by_kind={k:sum(v)/len(v) for k,v in totals.items()},
        judge_methods=Counter(g['verdict']['Judge_Method'] for g in grades),questions=len(allq),
        written=sum(p['indexed_entries'] for p in final),elapsed_seconds=perf_counter()-start,
        api_calls=0,api_cost_cny=0,human_verified=False))
    print('LIGHTMEM_FULL_DONE',len(allq),flush=True)
