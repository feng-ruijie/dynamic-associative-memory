"""Score all prespecified questions with the pinned author's own F1 code."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
from html import escape
import importlib.util
import json
from pathlib import Path
from statistics import mean
from typing import Dict

import numpy as np

from .cli import write_json
from .official_pilot import ARMS, HASHES, ROOT, SOURCE, SYSTEM, UPSTREAM, digest, read
from .budget import count_tokens, tokenizer_fingerprint
from .reader import is_refusal
from .model_cache import canonical
from .fixed_reader import repair_upstream_sources

CATEGORIES = {1:'多跳',2:'时间',3:'开放域',4:'单跳',5:'对抗'}
NAMES = {'author':'A-MEM 作者实现','ours':'我们的系统','shared_reader':'我们的记忆配作者读者与 MiniLM'}


def author_scorer():
    """Execute the pinned calculate_metrics/score_prediction body, omitting unused auxiliary metrics."""
    file=UPSTREAM/'utils.py'
    if digest(file)!=HASHES['utils.py']:raise ValueError('Author scorer changed')
    loader=UPSTREAM/'load_dataset.py'
    raw=loader.read_bytes()
    from hashlib import sha1
    if sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()!='a0ba2d016c99ce067e31f8559aecc292ff2be8a5':
        raise ValueError('Unexpected author reference loader')
    spec=importlib.util.spec_from_file_location('amem_qa_format',loader)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names={'simple_tokenize','calculate_metrics','score_prediction','is_not_mentioned'}
    body=[n for n in ast.parse(file.read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(body)!=len(names):raise ValueError('Missing scoring method')
    skip=dict(calculate_rouge_scores=lambda *_:{},calculate_bleu_scores=lambda *_:{},calculate_bert_scores=lambda *_:{},
              calculate_meteor_score=lambda *_:None,calculate_sentence_similarity=lambda *_:None)
    scope=dict(QA=module.QA,Dict=Dict,**skip)
    exec(compile(ast.Module(body,[]),str(file),'exec'),scope)
    return module.QA,scope['score_prediction']


def paired(rows, arm, group):
    subset=[r for r in rows if r['category'] in group]
    deltas=np.asarray([r[arm]['f1']-r['author']['f1'] for r in subset])
    # Conditional on this conversation; stratify by question category.
    rng=np.random.default_rng(42)
    batches=[np.asarray([r[arm]['f1']-r['author']['f1'] for r in subset if r['category']==c]) for c in sorted(group)]
    means=sum(rng.choice(d,(10000,len(d)),replace=True).sum(axis=1) for d in batches)/len(subset)
    return dict(n=len(subset),delta_points=100*float(deltas.mean()),wins=int((deltas>1e-12).sum()),
                ties=int((np.abs(deltas)<=1e-12).sum()),losses=int((deltas< -1e-12).sum()),
                within_conversation_bootstrap_95=list(np.quantile(means*100,[.025,.975])))


def verify_response(record, model_digest, temperature, stored_prompt=None, deployment_question=None):
    key=record['answer_key']; cache=ROOT/'.local/model_cache'/(key+'.json')
    response=read(cache)
    answer=json.loads(response['message']['content'])
    if response['model']!='qwen3.5:4b' or not response['done'] or response['done_reason']!='stop' or answer['answer']!=record['answer']:
        raise ValueError('Answer differs from inference receipt')
    if deployment_question is not None:
        from .reader import SHORT_READER
        from .local_smoke import object_schema, text
        ids = compact_ids(record['context'])
        if len(ids) != len(set(ids)) or not set(record['actual_citations']) <= set(ids):
            raise ValueError('Invalid source list in compact answer')
        schema = object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids}}})
        messages = [dict(role='system',content=SHORT_READER),
                    dict(role='user',content=record['context']+'\nQuestion: '+deployment_question)]
    else:
        schema={'type':'object','properties':{'answer':{'type':'string'}},'required':['answer'],'additionalProperties':False}
        messages = [dict(role='system',content='You must respond with a JSON object.'),dict(role='user',content=stored_prompt)]
    payload=dict(model=response['model'],digest=model_digest,messages=messages,schema=schema,
                 max_output=2048,num_ctx=16384,temperature=temperature,think=False)
    if sha256(canonical(payload).encode()).hexdigest()!=key:raise ValueError('Reader prompt or parameters differ')
    return response['prompt_eval_count'],response['eval_count']


def compact_ids(context):
    import re
    return re.findall(r'^\[(D\d+:\d+)\] ',context,re.MULTILINE)


def audit(path):
    protocol=read(path/'protocol.json')
    infer=read(path/'inference.json')
    namespace=protocol['namespace']
    system=path/'system.json' if 'our_configuration' in protocol else SYSTEM
    if not infer['complete'] or not infer['calls'] or infer['cloud_calls']!=0:raise ValueError('Incomplete pilot')
    if (digest(SOURCE)!=protocol['source_sha256'] or digest(system)!=protocol['system_sha256']
            or infer['namespace']!=namespace):raise ValueError('Data or namespace mismatch')
    expected=protocol['questions']; previous=set(protocol['previous_questions_excluded'])
    if len(expected)!=40 or len(set(expected))!=40 or set(p.name for p in path.glob('q*.json'))!={f'q{i:04}.json' for i in expected}:
        raise ValueError('Incomplete or duplicate questions')
    samples=read(SOURCE);sample=samples[protocol['sample_index']]
    if sample['sample_id']!=namespace:raise ValueError('Conversation mismatch')
    QA,score=author_scorer()
    rows=[];fp=tokenizer_fingerprint()
    raw=read(system)['namespaces'][0]['raw_interactions']
    known_sources={r['interaction_id'] for r in raw}
    for idx in expected:
        qid=f'q{idx:04}'; row=read(path/(qid+'.json')); gold=sample['qa'][idx]
        question,cat=row['question'],row['category']
        if (row['question_index']!=idx or question!=gold['question'] or cat!=gold['category'] or qid in previous):
            raise ValueError('Question mismatch or previously used question')
        qa=QA(question=question,category=cat,answer=gold.get('answer'),adversarial_answer=gold.get('adversarial_answer'),evidence=gold['evidence'])
        native=row['author'];shared=row['shared_reader'];ours=row['ours']
        if (native['prompt'].replace(native['context'],shared['context'],1)!=shared['prompt']
            or shared['budget']!=native['context_tokens'] or shared['context_tokens']>shared['budget']):
            raise ValueError('Shared-reader control mismatch')
        if ours['context_tokens']>protocol['our_memory_budget']:raise ValueError('Compact budget exceeded')
        case=dict(qid=qid,question=question,category=cat,reference=str(qa.reference()),evidence=qa.evidence)
        if cat==5:case['offered_distractor']=qa.adversarial_answer
        for arm in ARMS:
            item=row[arm]
            if item['context_tokens']!=count_tokens(item['context'],fp):raise ValueError('Context token mismatch')
            prompt=item.get('prompt')
            if arm=='ours' and cat==5:prompt=native['prompt'].replace(native['context'],ours['context'],1)
            prompt_tokens,output_tokens=verify_response(item,infer['digests'][infer['model']],0.5 if cat==5 else 0.7,prompt,
                                                        question if arm=='ours' and cat!=5 else None)
            if arm=='ours' and cat!=5:
                from .reader import SHORT_READER
                stored_response=read(ROOT/'.local/model_cache'/(item['answer_key']+'.json'))
                if json.loads(stored_response['message']['content'])['source_ids']!=item['actual_citations']:
                    raise ValueError('Changed citations')
            reference,metrics=score(item['answer'],qa,False)
            _,legacy=score(item['answer'],qa,True)
            if arm=='author':
                _,selected_sources,unresolved=repair_upstream_sources(item['context'],raw)
            else:
                selected_sources,unresolved=compact_ids(item['context']),0
            support=set(qa.evidence)
            coverage=len(support & set(selected_sources))/len(support) if cat!=5 and support and support<=known_sources else None
            case[arm]=dict(answer=item['answer'],f1=metrics['f1'],legacy_f1=legacy['f1'],
                adversarial_correct=metrics.get('adversarial_correct'),context_tokens=item['context_tokens'],
                source_ids=selected_sources,unresolved_source_lines=unresolved,evidence_recall=coverage,
                prompt_tokens=prompt_tokens,output_tokens=output_tokens,refusal_like=is_refusal(item['answer']))
        rows.append(case)
    if Counter(r['category'] for r in rows)!={c:8 for c in CATEGORIES}:raise ValueError('Wrong question mix')
    summaries={}
    for arm in ARMS:
        answerable=[r for r in rows if r['category']!=5]
        adv=[r for r in rows if r['category']==5]
        measured=[r[arm]['evidence_recall'] for r in answerable if r[arm]['evidence_recall'] is not None]
        summaries[arm]=dict(answerable_f1=100*mean(r[arm]['f1'] for r in answerable),
            all_f1=100*mean(r[arm]['f1'] for r in rows),answerable_refusals=sum(r[arm]['refusal_like'] for r in answerable),
            evidence_recall=100*mean(measured) if measured else None,annotated_questions=len(measured),
            refusal_with_full_evidence=sum(r[arm]['refusal_like'] and r[arm]['evidence_recall']==1 for r in answerable),
            non_refusal_zero_f1=sum(not r[arm]['refusal_like'] and r[arm]['f1']==0 for r in answerable),
            adversarial_correct=sum(r[arm]['adversarial_correct'] for r in adv),
            legacy_adversarial_f1=100*mean(r[arm]['legacy_f1'] for r in adv),
            by_category={str(c):100*mean(r[arm]['f1'] for r in rows if r['category']==c) for c in CATEGORIES},
            mean_context=mean(r[arm]['context_tokens'] for r in rows))
    report=dict(protocol=protocol,summary=summaries,paired={arm:paired(rows,arm,{1,2,3,4}) for arm in ARMS[1:]},
        all_five_paired={arm:paired(rows,arm,set(CATEGORIES)) for arm in ARMS[1:]},cases=rows,
        build=read(path/'author_build.json'),scorer_sha256=HASHES['utils.py'],verified_answers=3*len(rows))
    if (report['build']['records']!=len(raw) or report['build']['notes']!=len(raw)
            or report['build']['failures'].get('llm_call',0)):
        raise ValueError('Author construction incomplete or had a transport failure')
    if 'our_configuration' in protocol:
        build=read(path/'our_build.json')
        if (build['system_sha256']!=protocol['system_sha256'] or build['models']!=protocol['models']
                or infer['digests']!=protocol['models'] or digest(path/'our_build.sqlite')!=build['snapshot_sha256']):
            raise ValueError('Replication model or note construction mismatch')
        report['our_build']=build
    report['primary_point_estimate_exceeds_author']=report['paired']['ours']['delta_points']>0
    report['all_five_point_estimate_exceeds_author']=report['all_five_paired']['ours']['delta_points']>0
    report['official_build_fallback_counts']=report['build']['failures']
    report['transport']=dict(model_digest=infer['digests'][infer['model']],cloud_calls=infer['cloud_calls'],
        context_length=infer['context_length'],local_requests=sum(not c['cached'] for c in infer['calls']))
    write_json(path/'scores.json',report)
    return report


def render_report(path, report):
    def e(value):return escape(str(value))
    primary=report['paired']['ours']; summary=report['summary']
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>与 A-MEM 官方实现的本机对照</title><style>body{max-width:1050px;margin:36px auto;padding:0 24px;font:16px/1.65 system-ui;color:#182333}table{width:100%;border-collapse:collapse}td,th{border:1px solid #cbd2dc;padding:7px 10px;text-align:left}th{background:#edf2f7}details{margin:8px 0}summary{cursor:pointer}small{color:#52606d}</style><h1>与 A-MEM 官方实现的本机对照</h1>',
          f'<p>{e(report["protocol"]["namespace"])} 完整 {report["build"]["records"]} 条对话记录，新抽取 40 道题。32 道可回答题上，我们与 A-MEM 的作者口径 F1 差为 {primary["delta_points"]:+.2f} 点，改善 {primary["wins"]} 题，持平 {primary["ties"]} 题，退化 {primary["losses"]} 题。</p>',
          '<p>两边均使用本机 Qwen3.5 4B 量化模型，关闭思考，生成窗口 16384。作者核心及问答方法取自固定提交。A-MEM 采用默认检索 k=10，完整检索文本传入读者。作者模型请求通过本机 Ollama 传输，完整提示和采样参数见每题日志。A-MEM 和成品系统分别使用 MiniLM 和 Qwen 向量模型。</p>',
          '<p>共用读者组在我们的记忆上使用 MiniLM、作者生成的同一关键词和相同回答提示。该组每题的上下文上限为作者实际取出的 token 数。内容图生成和准备好的元数据仍来自我们的正常建库流程。对抗题采用作者给出的两项及同一随机顺序。</p>',
          '<table><tr><th>方法</th><th>可回答题 F1</th><th>五类 F1</th><th>可回答题拒答</th><th>正确拒绝诱饵</th><th>平均记忆 tokens</th></tr>']
    for arm,s in summary.items():
        html.append(f'<tr><td>{e(NAMES[arm])}</td><td>{s["answerable_f1"]:.2f}</td><td>{s["all_f1"]:.2f}</td><td>{s["answerable_refusals"]}/32</td><td>{s["adversarial_correct"]}/8</td><td>{s["mean_context"]:.0f}</td></tr>')
    low,high=primary['within_conversation_bootstrap_95']
    html.append(f'</table><p>32 道可回答题按题型进行配对重采样，F1 差值的 95% 区间为 [{low:+.2f}, {high:+.2f}]。区间描述该段对话内的题目抽样波动，跨对话与模型采样的波动需另行测量。</p><h2>分题型 F1</h2><table><tr><th>题型</th>'+''.join('<th>'+e(NAMES[m])+'</th>' for m in ARMS)+'</tr>')
    for c,name in CATEGORIES.items():
        html.append('<tr><td>'+e(name)+'</td>'+''.join(f'<td>{summary[m]["by_category"][str(c)]:.2f}</td>' for m in ARMS)+'</tr>')
    html.append('</table><h2>证据与拒答</h2><table><tr><th>方法</th><th>平均标注证据召回</th><th>标注证据齐全仍拒答</th><th>作答后 F1 为零</th></tr>')
    for arm,s in summary.items():
        recall='N/A' if s['evidence_recall'] is None else f'{s["evidence_recall"]:.1f}%'
        html.append(f'<tr><td>{e(NAMES[arm])}</td><td>{recall}（{s["annotated_questions"]} 题）</td><td>{s["refusal_with_full_evidence"]}</td><td>{s["non_refusal_zero_f1"]}</td></tr>')
    html.append('</table><p>评分采用作者代码中的词集合 F1。对抗题使用作者修正后的参考答案，旧版诱饵参考口径另存于 scores.json。本次题目共用一段对话历史。</p><h2>逐题回答</h2>')
    if report['official_build_fallback_counts']:
        html.append('<p>作者实现处理模型输出时记录到以下内部回退事件。计数为 '
                    +e(report['official_build_fallback_counts'])+'。</p>')
    for case in report['cases']:
        html.append('<details><summary>'+e(case['qid']+' '+case['question'])+'</summary><p>参考答案 '+e(case['reference'])+'</p>')
        for m in ARMS:html.append('<p>'+e(NAMES[m])+' · '+e(case[m]['answer'])+f' · F1 {100*case[m]["f1"]:.1f}</p>')
        html.append('</details>')
    calendar=path/'calendar_trial.json'
    if calendar.exists():
        trial=read(calendar)
        html.append('<h2>时间表达优化试验</h2><p>同一批证据上，为可确定的相对年份、月份或天数补充日历换算。开发题 F1 从 '
                    +f'{trial["dev"]["old"]:.2f} 变为 {trial["dev"]["new"]:.2f}，新题从 {trial["fresh"]["old"]:.2f} 变为 {trial["fresh"]["new"]:.2f}。'
                    +'采用条件要求两组题均有提升。本轮结论为'+('通过' if trial['promote'] else '保留实验版本')+'。</p>')
    extra=ROOT/'runs/attribution_mix_16/summary.json'
    if report['protocol']['namespace']=='conv-26' and extra.exists():
        trial=read(extra)
        html.append('<h2>人物归属核查</h2><p>另抽 8 道有依据的候选答案与 8 道诱饵，使用相同选项形式。额外核查前后的正确率分别为 '
                    +f'{trial["before"]["accuracy"]*100:.2f}% 和 {trial["after"]["accuracy"]*100:.2f}%。'
                    +'正确拒绝诱饵的题数分别为 '+str(trial['before']['correct_rejections'])+' 与 '+str(trial['after']['correct_rejections'])+'。'
                    +'另一次核查发现单跳题 q0094 的人物指代与标注原文不一致。题目称彩绘碗属于 Melanie，证据 D4:5 中 Caroline 对 Melanie 说这是自己的碗。原始评分保留。</p>')
    (path/'report.html').write_text(''.join(html)+'</html>',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    directory=parser.parse_args().run
    report=audit(directory)
    render_report(directory,report)
    print(json.dumps({'summary':report['summary'],'paired':report['paired']},ensure_ascii=False,indent=2))
