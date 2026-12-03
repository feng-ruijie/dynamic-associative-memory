"""Compare complete paired runs and audit refusals, errors, and negative controls."""
import argparse
from collections import defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sqlite3
from statistics import mean

from .budget import count_tokens
from .model_cache import ROOT, canonical
from .optimize_eval import CONTROLS, MODES
from .reader import is_refusal
from .run_validation import load_completed_run

LABEL = {'before':'旧版', 'reader_only':'只改回答', 'memory_only':'只改记忆', 'after':'新版'}


def audit_run(folder, labels, split):
    manifest, golds, rows = load_completed_run(folder, labels)
    official=json.loads((folder/'official_scores.json').read_text(encoding='utf-8'))
    if official['results_sha256'] != sha256((folder/'results.jsonl').read_bytes()).hexdigest():
        raise ValueError('Stale official scores')
    scores={(c['mode'],c['namespace_id'],c['query_id']):c for c in official['cases']}
    if len(scores)!=len(rows) or len(scores)!=len(official['cases']):
        raise ValueError('Missing or duplicated official scores')
    controls=[json.loads(line) for line in (folder/'controls.jsonl').read_text(encoding='utf-8').splitlines()]
    ns=next(iter(golds))
    if len(golds)!=1:raise ValueError('Expected one conversation per split')
    system=json.loads((Path(labels).parent/'system.json').read_text(encoding='utf-8'))
    raw={r['interaction_id']:r for s in system['namespaces'] if s['namespace_id']==ns for r in s['raw_interactions']}
    expected={(mode, f'control-{i}', q) for mode in MODES for i,q in enumerate(CONTROLS,1)}
    if len(controls)!=len(expected) or {(r['mode'],r['query_id'],r['question']) for r in controls}!=expected:
        raise ValueError('Negative controls missing or changed')
    device=manifest['models']; fp=manifest['config']['tokenizer_sha256']
    observed=defaultdict(dict); keys={}
    # Compare answer traces to the selections persisted by the actual retriever.
    connection=sqlite3.connect((folder/'memory.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        logged={(rid,qid):json.loads(payload) for rid,qid,payload in connection.execute(
            'SELECT run_id,event_id,payload FROM retrieval_events WHERE run_id IN (?,?)',
            (ns+'__legacy_paired',ns+'__compact_paired'))}
    finally:
        connection.close()
    for r in rows+controls:
        result=r['retrieval']; src=result['source_ids']; mode=r['mode']; ctx=result['context']
        prompt=manifest['old_reader'] if MODES[mode][1]=='old' else manifest['new_reader']
        schema={'type':'object','properties':{'answer':{'type':'string'},'source_ids':{'type':'array',
            'items':{'type':'string','enum':src} if src else {'type':'string'}}},'required':['answer','source_ids'],'additionalProperties':False}
        payload=dict(model='qwen3.5:4b',digest=device['qwen3.5:4b'],messages=[dict(role='system',content=prompt),
            dict(role='user',content=ctx+'\nQuestion: '+r['question'])],schema=schema,max_output=384,num_ctx=4096,temperature=0,think=False)
        cached=json.loads((ROOT/'.local/model_cache'/(sha256(canonical(payload).encode()).hexdigest()+'.json')).read_text(encoding='utf-8'))
        if json.loads(cached['message']['content'])!=r['answer']:raise ValueError('Unverified answer')
        tokens=count_tokens(ctx,fp)
        if tokens!=result['context_tokens'] or tokens>2000:raise ValueError('Incorrect context token budget')
        qid=r['query_id']; keys[(mode,qid)]=result['context_hash']
        event=logged[(ns+'__'+MODES[mode][0]+'_paired',qid)]
        if (event['context_hash']!=sha256(ctx.encode('utf-8')).hexdigest() or event['source_ids']!=src
                or event['update_applied'] or event['pre_step']!=event['post_step']):
            raise ValueError('Prediction disagrees with frozen retrieval event')
        refusal=is_refusal(r['answer']['answer'])
        item=dict(question=r['question'],answer=r['answer']['answer'],refused=refusal,source_ids=src,
                  cited=r['answer']['source_ids'],tokens=tokens,
                  cited_text={sid:raw[sid]['content'] for sid in r['answer']['source_ids']})
        if qid.startswith('control-'):
            item['negative_control']=True
        else:
            score=scores[(mode,ns,qid)]
            if score['answer']!=item['answer']:raise ValueError('Scorer answer mismatch')
            gold=next(g for g in golds[ns] if g['query_id']==qid)
            groups=[set(s) for s in gold['evidence_sets'] if s]
            coverage=max((len(g & set(src))/len(g) for g in groups),default=None)
            item.update(f1=score['official_f1'],category=gold['category'],gold=gold['answers'],evidence=gold['evidence_sets'],
                        coverage=coverage,
                        citation_complete=any(g<=set(item['cited']) for g in groups) if groups else None)
        observed[mode][qid]=item
    for qid in observed['before']:
        if keys['before',qid]!=keys['reader_only',qid] or keys['after',qid]!=keys['memory_only',qid]:
            raise ValueError('Reader ablation differs in evidence')
    summary={}
    for mode in MODES:
        items=[i for i in observed[mode].values() if 'f1' in i]
        neg=[i for i in observed[mode].values() if i.get('negative_control')]
        refuses=[i for i in items if i['refused']]
        summary[mode]=dict(n=len(items),f1=100*mean(i['f1'] for i in items),refusals=len(refuses),
            literal_unknown=sum(i['answer'].strip().lower() in ('unknown','不知道') for i in items),
            refusal_no_evidence=sum(i['coverage']==0 for i in refuses),
            refusal_full_evidence=sum(i['coverage']==1 for i in refuses),
            refusal_partial_evidence=sum(i['coverage'] is not None and 0<i['coverage']<1 for i in refuses),
            refusal_unlabeled=sum(i['coverage'] is None for i in refuses),
            recall=100*mean(i['coverage'] for i in items if i['coverage'] is not None),
            avg_tokens=mean(i['tokens'] for i in items),mean_sources=mean(len(i['source_ids']) for i in items),
            nonrefusal_zero_f1=sum(i['f1']==0 and not i['refused'] for i in items),
            answered_without_citations=sum(not i['refused'] and not i['cited'] for i in items),
            negative_refusals=sum(i['refused'] for i in neg),n_negative=len(neg),
            by_category={cat:100*mean(i['f1'] for i in items if i['category']==cat) for cat in sorted({i['category'] for i in items})})
    differences=[observed['after'][q]['f1']-v['f1'] for q,v in observed['before'].items() if 'f1' in v]
    resolved=[observed['after'][qid] for qid,old in observed['before'].items()
              if 'f1' in old and old['refused'] and not observed['after'][qid]['refused']]
    return dict(split=split,namespace_id=ns,summary=summary,cases=dict(observed),
                paired=dict(improved=sum(d>1e-9 for d in differences),declined=sum(d < -1e-9 for d in differences),
                            tied=sum(abs(d)<=1e-9 for d in differences)),
                newly_answered=dict(total=len(resolved),full_f1=sum(v['f1']>=1-1e-9 for v in resolved),
                                    partial_f1=sum(0<v['f1']<1-1e-9 for v in resolved),
                                    zero_f1=sum(v['f1']==0 for v in resolved)),
                verified_cache_rows=len(keys),distinct_retrieval_events=len(logged),
                models=device,scorer_hash=official['source_sha256'],config=manifest['compact_config'],
                labels_hash=manifest['labels_sha256'],old_reader=manifest['old_reader'],new_reader=manifest['new_reader'])


def write_comparison(audits,dest):
    if len(audits)>1:
        for field in ('models','scorer_hash','config','old_reader','new_reader'):
            if audits[0][field]!=audits[1][field]:raise ValueError(f'Protocol drift: {field}')
    dest.mkdir(parents=True,exist_ok=True)
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>记忆检索优化实验</title><style>body{max-width:1000px;margin:32px auto;padding:0 20px;font:16px/1.6 system-ui;color:#172335}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd4dd;text-align:left}th{background:#eff3f7}summary{cursor:pointer}details{margin:.5em 0}h2{margin-top:2em}</style>',
           '<h1>记忆检索优化实验</h1><p>固定本地 Qwen3.5 4B，记忆上限 2000 tokens，每个对话 30 道有参考答案的题和 6 道缺失信息探针。表中 F1 使用 LoCoMo 官方分词评分，满分 100。拒答含 Unknown 及常见同义表达，逐题文本可供复核。</p>']
    for a in audits:
        parts.append(f'<h2>{escape(a["split"])} · {escape(a["namespace_id"])}</h2><table><tr><th>版本</th><th>问答 F1</th><th>证据召回 %</th><th>拒答 / 30</th><th>答出但 F1 为零</th><th>应拒答 / 6 中实际拒答</th><th>平均 tokens</th></tr>')
        for mode,s in a['summary'].items():
            parts.append(f'<tr><td>{LABEL[mode]}</td><td>{s["f1"]:.2f}</td><td>{s["recall"]:.1f}</td><td>{s["refusals"]}</td><td>{s["nonrefusal_zero_f1"]}</td><td>{s["negative_refusals"]}</td><td>{s["avg_tokens"]:.0f}</td></tr>')
        parts.append('</table><p>逐题比较中，F1 提高 {improved} 题，下降 {declined} 题，持平 {tied} 题。</p>'.format(**a['paired']))
        parts.append('<h3>拒答时模型看到了什么</h3><table><tr><th>版本</th><th>未找到标注证据</th><th>只找到部分</th><th>已找到全部</th><th>缺少标注</th></tr>')
        for mode in ('before','after'):
            s=a['summary'][mode]
            parts.append(f'<tr><td>{LABEL[mode]}</td><td>{s["refusal_no_evidence"]}</td><td>{s["refusal_partial_evidence"]}</td><td>{s["refusal_full_evidence"]}</td><td>{s["refusal_unlabeled"]}</td></tr>')
        parts.append('</table><h3>逐题对照</h3>')
        for qid,b in a['cases']['before'].items():
            new=a['cases']['after'][qid]
            parts.append('<details><summary>'+escape(qid+' '+b['question'])+'</summary>')
            for mode in MODES:
                v=a['cases'][mode][qid]
                score=f' · F1 {v["f1"]*100:.1f}' if 'f1' in v else ''
                parts.append('<p><b>'+LABEL[mode]+'</b> '+escape(v['answer'])+score+' · 引用 '+escape(', '.join(v['cited']))+'</p>')
            parts.append('<p>参考答案 '+escape(' / '.join(new.get('gold',['应拒答'])))+'</p>')
            if new['cited_text']:
                parts.append('<details><summary>查看新版引用的对话原文</summary>')
                for sid,quote in new['cited_text'].items():
                    parts.append('<p>['+escape(sid)+'] '+escape(quote)+'</p>')
                parts.append('</details>')
            parts.append('</details>')
    parts.append('<p>两个对话的题共享各自的历史。拒答和零 F1 依赖措辞，不能逐条替代人工事实核查。缺失信息探针为人为设计，独立于公开题计分。</p></html>')
    (dest/'report.html').write_text(''.join(parts),encoding='utf-8')
    (dest/'audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dev',type=Path,required=True);p.add_argument('--heldout',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    audits=[audit_run(a.dev,ROOT/'data/locomo/conv-30/evaluation.json','开发对话')]
    if a.heldout:audits.append(audit_run(a.heldout,ROOT/'data/locomo/conv-26/evaluation.json','预留对话'))
    write_comparison(audits,a.output)
    for audit in audits:print(audit['namespace_id'],json.dumps(audit['summary'],ensure_ascii=False),audit['paired'])
