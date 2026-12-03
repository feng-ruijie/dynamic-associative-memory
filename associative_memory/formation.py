"""Automatic local-model memory formation and evidence-backed content links."""
from itertools import combinations
import json
import numpy as np

from .embedding import representation
from .local_smoke import object_schema, text

EXTRACTION_PROMPT = ('从原始对话提取可持久化记忆，输出JSON。每条只表达一个事实，保留具体对象、人名、时间、原因与不确定性。'
    '覆盖所有明确事实，负责人和日期分别保存，不能只提取句子的最后一项。未定计划也要保留可能等限定。'
    '礼貌回复可以不生成记忆。source_ids只选给定原文ID。entity_keys使用原文实际出现的具体人物、项目、机构或事件名称，'
    '不用用户、项目、旅行等宽泛词；不要虚构名称。只根据原文，禁止补充猜测。')
LINK_PROMPT = ('判断新记忆与候选记忆是否描述同一具体实体或具体事件。实体包括人物、项目、机构、产品、地点。'
    '不同属性（如同一项目的负责人和发布日期）仍然可属于同一实体。宽泛主题相似不建立联系；同名但明确为不同人不合并。'
    '只输出有证据的关系；没有则返回空links。target_id必须来自候选列表。')


def extract_batch(cache, records):
    ids=[r['interaction_id'] for r in records]
    schema=object_schema({'memories':{'type':'array','maxItems':12,'items':object_schema({
        'content':text(), 'memory_type':{'type':'string','enum':['fact','event','decision','preference','experience']},
        'source_ids':{'type':'array','items':{'type':'string','enum':ids},'minItems':1},
        'entity_keys':{'type':'array','items':text(),'maxItems':5}})}})
    messages=[dict(role='system',content=EXTRACTION_PROMPT),dict(role='user',content=json.dumps([
        {k:r.get(k) for k in ('interaction_id','content','speaker_id','recorded_at')} for r in records],ensure_ascii=False))]
    source_map={r['interaction_id']:r for r in records}
    response=cache.chat(messages,schema,'formation',1536)
    items=json.loads(response['message']['content']).get('memories')
    if not isinstance(items,list): raise ValueError('Invalid extraction list')
    accepted=[]
    for item in items:
        if not isinstance(item.get('content'),str) or not item['content'].strip(): raise ValueError('Empty memory')
        sources=item.get('source_ids')
        if not isinstance(sources,list) or not sources or not set(sources)<=set(ids): raise ValueError('Unprovided source ID')
        entities=item.get('entity_keys',[])
        # Entity candidates must be grounded verbatim, not model-invented keys.
        entities=[e for e in entities if isinstance(e,str) and e.strip() and any(e in source_map[s]['content'] for s in sources)]
        accepted.append(dict(content=item['content'],memory_type=item['memory_type'],source_ids=list(dict.fromkeys(sources)),
                             entity_keys=sorted(set(entities)),source_quotes=[source_map[s]['content'] for s in dict.fromkeys(sources)]))
    return accepted


def form_memories(store, cache, system_view, batch_size=3):
    audit=[]
    for scenario in system_view['namespaces']:
        ns=scenario['namespace_id']; raw=scenario['raw_interactions']
        for record in raw: store.add_raw(record)
        count=0
        for start in range(0,len(raw),batch_size):
            batch=raw[start:start+batch_size]
            for item in extract_batch(cache,batch):
                count+=1
                store.add_node(dict(namespace_id=ns,memory_id=f'm{count:05}',**item))
            print(f'提取 {ns}: {min(start+batch_size,len(raw))}/{len(raw)} 原文，{count} 节点',flush=True)
        covered={s for n in store.list_nodes(ns) for s in n['source_ids']}
        audit.append(dict(namespace_id=ns,raw_count=len(raw),memory_count=count,
                          uncovered_source_ids=[r['interaction_id'] for r in raw if r['interaction_id'] not in covered]))
    return audit


def form_retained_notes(store, cache, system_view, batch_size=4):
    """Keep source-bearing notes; model metadata cannot delete original facts.

    This is a distinct formation ablation, inspired by A-MEM's original-content
    notes. It is not a claim that a generated summary preserves every fact.
    """
    audit=[]
    for scenario in system_view['namespaces']:
        ns=scenario['namespace_id']; raw=scenario['raw_interactions']
        for record in raw: store.add_raw(record)
        count=0; defaults=0
        for start in range(0,len(raw),batch_size):
            batch=raw[start:start+batch_size]; ids=[r['interaction_id'] for r in batch]
            schema=object_schema({'notes':{'type':'array','items':object_schema({
                'source_id':{'type':'string','enum':ids},'context':text(),
                'entity_keys':{'type':'array','items':text()},'keywords':{'type':'array','items':text()}})}})
            response=cache.chat([dict(role='system',content='为每条原始记录生成一条检索辅助元数据。context简述该条的对象与主题，entity_keys用原文出现的具体实体名称，keywords提取少量词。不得引入原文没有的事实。每个source_id输出一次。原文由程序保留。'),
                                 dict(role='user',content=json.dumps([{k:r.get(k) for k in ('interaction_id','content','speaker_id','recorded_at')} for r in batch],ensure_ascii=False))],schema,'retained_notes',1024)
            items=json.loads(response['message']['content']).get('notes',[]); by_id={}
            for item in items:
                sid=item.get('source_id')
                if sid not in ids or sid in by_id: raise ValueError('Invalid/duplicate note source')
                by_id[sid]=item
            for record in batch:
                if record['content'].strip() in {'好的','好的。','谢谢','谢谢！','明白了。'}: continue
                sid=record['interaction_id']; item=by_id.get(sid,{})
                if not item: defaults+=1
                entities=[e for e in item.get('entity_keys',[]) if isinstance(e,str) and e.strip() and e in record['content']]
                keywords=[k for k in item.get('keywords',[]) if isinstance(k,str) and k.strip() and k in record['content']]
                count+=1
                store.add_node(dict(namespace_id=ns,memory_id=f'm{count:05}',content=record['content'],
                    context=item.get('context',''),source_ids=[sid],source_quotes=[record['content']],
                    entity_keys=sorted(set(entities)),keywords=sorted(set(keywords))))
            print(f'保留原文 {ns}: {min(start+batch_size,len(raw))}/{len(raw)}，{count} 节点',flush=True)
        audit.append(dict(namespace_id=ns,raw_count=len(raw),memory_count=count,metadata_missing_count=defaults))
    return audit


def link_memories(store, cache, encoder, namespaces, candidate_k=5):
    counts={}
    # Populate doc vectors before chat calls to avoid loading models per node.
    vectors={ns:encoder.encode_many([representation(n) for n in store.list_nodes(ns)]) for ns in namespaces}
    for ns in namespaces:
        nodes=store.list_nodes(ns); matrix=vectors[ns]; count=0
        for index,node in enumerate(nodes):
            if not index: continue
            scores=matrix[:index]@matrix[index]
            nearby=sorted(range(index),key=lambda j:(-float(scores[j]),nodes[j]['memory_id']))[:candidate_k]
            same=[j for j in range(index) if set(node['entity_keys'])&set(nodes[j]['entity_keys'])]
            candidates=list(dict.fromkeys(nearby+same[:candidate_k]))[:candidate_k*2]
            allowed={nodes[j]['memory_id']:nodes[j] for j in candidates}
            schema=object_schema({'links':{'type':'array','items':object_schema({
                'target_id':{'type':'string','enum':list(allowed)},
                'relation_type':{'type':'string','enum':['same_entity','same_event']}})}})
            def shown(n): return {k:n[k] for k in ('memory_id','content','entity_keys','source_quotes')}
            response=cache.chat([dict(role='system',content=LINK_PROMPT),dict(role='user',content=json.dumps(
                {'new_memory':shown(node),'candidates':[shown(allowed[mid]) for mid in allowed]},ensure_ascii=False))],schema,'linking',768)
            links=json.loads(response['message']['content']).get('links')
            if not isinstance(links,list): raise ValueError('Invalid links')
            seen=set()
            for link in links:
                target=link.get('target_id'); relation=link.get('relation_type')
                if target not in allowed or relation not in {'same_entity','same_event'}: raise ValueError('Invalid link target/type')
                if (target,relation) in seen: continue
                seen.add((target,relation))
                store.add_semantic_edge(dict(namespace_id=ns,node_lo=node['memory_id'],node_hi=target,
                    relation_type=relation,semantic_score=0.9,evidence_ids=sorted(set(node['source_ids']+allowed[target]['source_ids'])),
                    rationale='本地模型依据原文接受的内容关联；0.9为固定排序分数，不是正确概率',builder_version='qwen35-local-v1'))
                count+=1
        counts[ns]=count
        print(f'建图 {ns}: {len(nodes)} 节点，{count} 内容边',flush=True)
    return counts
