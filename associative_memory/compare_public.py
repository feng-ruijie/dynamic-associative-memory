"""Audited comparison of all fixed public runs, including strong controls."""
from collections import defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path

from .budget import count_tokens,tokenizer_fingerprint
from .cli import write_json
from .local_smoke import object_schema,text
from .model_cache import canonical,ROOT
from .report import write_report,NAMES
from .run_validation import load_completed_run

RUNS=[('locomo30_amem_reader_en',512),('locomo30_local_reader_en',512),
      ('locomo30_amem_2000',2000),('locomo30_local_reader_2000',2000),('locomo30_raw_fill_2000',2000),('locomo30_vector_fill_2000',2000)]


def main():
    labels_path=ROOT/'data/locomo/conv-30/evaluation.json'
    token_hash=tokenizer_fingerprint();summary=[];case_scores={};model_digests=set();reader_specs=set();proof=[]
    for name,budget in RUNS:
        folder=ROOT/'runs'/name
        manifest,labels,rows=load_completed_run(folder,labels_path)
        official=json.loads((folder/'official_scores.json').read_text(encoding='utf-8'))
        if not official.get('completion_checked') or official['results_sha256']!=sha256((folder/'results.jsonl').read_bytes()).hexdigest():
            raise ValueError('Official scorer results are stale')
        protocol=manifest['reader_protocol']
        reader_specs.add(canonical({k:protocol[k] for k in ('system_prompt','model','context_length','max_output_tokens','temperature','think')}))
        model_digest=manifest.get('models',manifest.get('llm'))[protocol['model']]
        model_digests.add(model_digest)
        scored={(c['mode'],c['namespace_id'],c['query_id']):c for c in official['cases']}
        actual=defaultdict(list);verified_cache=0
        for row in rows:
            mode=row.get('mode','amem_original_core');key=(mode,row['namespace_id'],row['query_id'])
            case=scored[key]
            if case['answer']!=row['answer']['answer']:raise ValueError('Score uses another answer')
            context=row.get('retrieval',row)['context'];ids=row.get('retrieval',row)['source_ids']
            tokens=count_tokens(context,token_hash)
            if tokens>budget or tokens!=row.get('context_tokens',row.get('retrieval',{}).get('context_tokens')):
                raise ValueError('Actual tokenization does not match saved budget count')
            schema=object_schema({'answer':text(),'source_ids':{'type':'array','items':{'type':'string','enum':ids} if ids else text()}})
            payload=dict(model=protocol['model'],digest=model_digest,
                messages=[dict(role='system',content=protocol['system_prompt']),dict(role='user',content=context+'\nQuestion: '+row['question'])],
                schema=schema,max_output=protocol['max_output_tokens'],num_ctx=protocol['context_length'],temperature=0,think=False)
            cache_file=ROOT/'.local/model_cache'/(sha256(canonical(payload).encode()).hexdigest()+'.json')
            cached=json.loads(cache_file.read_text(encoding='utf-8'))
            if json.loads(cached['message']['content'])!=row['answer']:raise ValueError('Answer differs from actual model response cache')
            verified_cache+=1
            actual[mode].append(dict(f1=case['official_f1'],tokens=tokens,recall=row['metrics']['evidence_recall'],
                all_evidence=row['metrics']['all_evidence_success'],category=case['category'],query_id=row['query_id']))
            case_scores[(budget,mode,row['query_id'])]=case
        for mode,cases in actual.items():
            f1=sum(c['f1'] for c in cases)/len(cases)
            if abs(f1-official['means'][mode])>1e-12:raise ValueError('Incorrect aggregate score')
            avg=lambda field:sum(c[field] for c in cases if c[field] is not None)/sum(c[field] is not None for c in cases)
            summary.append(dict(run=name,budget=budget,mode=mode,questions=len(cases),official_f1=f1,
                average_context_tokens=avg('tokens'),evidence_recall=avg('recall'),all_evidence=avg('all_evidence'),
                category_f1={str(cat):sum(c['f1'] for c in cases if c['category']==cat)/sum(c['category']==cat for c in cases)
                             for cat in sorted({c['category'] for c in cases})}))
        write_report(folder,labels_path)
        proof.append(dict(run=name,question_rows=len(rows),actual_tokens_checked=True,answers_verified_against_cache=verified_cache,
            results_sha256=sha256((folder/'results.jsonl').read_bytes()).hexdigest(),scorer_sha256=official['source_sha256']))
    if len(model_digests)!=1 or len(reader_specs)!=1:raise ValueError('Reader model or generation protocol differs')
    if len({p['scorer_sha256'] for p in proof})!=1:raise ValueError('Different official scorers')
    paired=[]
    query_ids=sorted({q for b,m,q in case_scores})
    for budget in (512,2000):
        differences=[case_scores[(budget,'static',q)]['official_f1']-case_scores[(budget,'vector',q)]['official_f1'] for q in query_ids]
        paired.append(dict(budget=budget,static_vs_vector_mean_delta=sum(differences)/len(differences),
                           improved=sum(x>1e-12 for x in differences),declined=sum(x< -1e-12 for x in differences),
                           unchanged=sum(abs(x)<=1e-12 for x in differences)))
    lookup={(s['budget'],s['mode']):s for s in summary}
    deltas=dict(static_vs_raw_fill_2000=lookup[(2000,'static')]['official_f1']-lookup[(2000,'raw_budget_fill')]['official_f1'],
                static_vs_vector_2000=lookup[(2000,'static')]['official_f1']-lookup[(2000,'vector')]['official_f1'],
                static_vs_vector_fill_2000=lookup[(2000,'static')]['official_f1']-lookup[(2000,'vector_budget_fill')]['official_f1'])
    out=ROOT/'runs/public_comparison';out.mkdir(parents=True,exist_ok=True)
    write_json(out/'comparison.json',dict(summary=summary,paired=paired,deltas=deltas,audit=proof,
        limitations=['单对话30题，不能作统计显著性或完整LoCoMo结论','2000-token和充分填充基线为探索性诊断，保留512-token主结果',
                     'A-MEM是作者核心代码本地适配，embedding与本系统不同，不能据此声称超过原论文',
                     '公开组没有支持历史，动态图等于静态图，动态独立收益尚未证明']))
    body=[]
    order=['raw','raw_budget_fill','vector','vector_budget_fill','static','dynamic','amem_original_core']
    for budget in (512,2000):
        body.append(f'<h2>{budget} tokens</h2><table><tr><th>方法</th><th>官方 F1</th><th>证据召回</th><th>平均实际 tokens</th><th>逐题报告</th></tr>')
        for s in sorted([s for s in summary if s['budget']==budget],key=lambda s:order.index(s['mode'])):
            body.append(f'<tr><td>{escape(NAMES[s["mode"]])}</td><td>{100*s["official_f1"]:.2f}</td><td>{100*s["evidence_recall"]:.2f}%</td><td>{s["average_context_tokens"]:.1f}</td><td><a href="../{s["run"]}/report.html">打开</a></td></tr>')
        body.append('</table>')
    body.append('<h2>图扩展相对结构化向量的逐题变化</h2><ul>')
    for p in paired:body.append(f'<li>{p["budget"]} tokens：改善 {p["improved"]} 题，退化 {p["declined"]} 题，持平 {p["unchanged"]} 题；平均 F1 差 {100*p["static_vs_vector_mean_delta"]:+.2f} 个点。</li>')
    body.append('</ul>')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>公开子集实验对照</title><style>body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;max-width:1050px;margin:36px auto;padding:0 24px;color:#182333}h1{font-size:28px}h2{font-size:21px;margin-top:28px}table{width:100%;border-collapse:collapse}th,td{padding:10px;border:1px solid #cbd2dc;text-align:left}th{background:#edf2f7}a{color:#165a9c}pre{white-space:pre-wrap;background:#f5f7f9;padding:16px}</style><h1>动态关联记忆系统 公开子集实验对照</h1><p>LoCoMo conv-30 完整369条记录，固定30道问题；全部使用本地Qwen3.5 4B和统一英文回答协议，0次云端推理调用。F1按0至100展示。</p><p>512-token是先固定的主对照；2000-token与充分填充原始向量是后续探索性预算诊断。所有结果完整保留，不能只引用最优一栏。</p>'''
    html+='<p><strong>A-MEM基线定位更正：</strong>下表的A-MEM项省略了原评测器的查询扩展与分类提示，并额外裁剪了上下文，是受限核心诊断，不能作为标准A-MEM基线或超越原论文的证据。</p>'
    native_path=ROOT/'runs/amem_native_evaluator_local'
    if (native_path/'official_scores.json').exists():
        native_manifest,_,native_rows=load_completed_run(native_path,labels_path)
        native_score=json.loads((native_path/'official_scores.json').read_text(encoding='utf-8'))
        if native_score['results_sha256']!=sha256((native_path/'results.jsonl').read_bytes()).hexdigest():raise ValueError('Native score stale')
        score=native_score['means']['amem_original_core']
        average_tokens=sum(r['context_tokens'] for r in native_rows)/len(native_rows)
        html+='<h2>恢复作者问答流程的单独补测</h2><p>同一批30题，恢复原代码查询扩展和题型提示、使用完整检索上下文后，官方F1为 '+f'{100*score:.2f}'+'；平均检索上下文 '+f'{average_tokens:.0f}'+' tokens。生成窗口16384、温度0.7，未额外裁剪到512/2000。它与下表条件不同，不能直接排名。<a href="../amem_native_evaluator_local/report.html">逐题结果与完整差异</a></p>'
    html+=''.join(body)
    html+='<h2>如何解读</h2><p>2000-token下，静态图相对充分填充的原始向量为 '+f'{100*deltas["static_vs_raw_fill_2000"]:+.2f}'+' 个 F1 点；相对结构化向量仅 '+f'{100*deltas["static_vs_vector_2000"]:+.2f}'+' 个点。不能把全部提升归功于图，更不能称为动态学习收益。</p><p>主要收益与结构化元数据及证据预算有关。图扩展在紧预算下明显退化，2000-token下也有8题的F1低于结构化向量。充分填充更多材料并不一定更好；两个填充对照均完整保留。</p><p>A-MEM参考行使用原作者的记忆核心与MiniLM，但更换了生成模型和评测协议，未包含原评测器的全部查询扩展及分类提示，不是原论文分数复现或公平SOTA排名。</p><p>仅一个对话、30题。官方F1是词项重合指标，不等于人工语义正确率；引用仍需检查原文支持。</p><h2>证据校验</h2><pre>'+escape(json.dumps(proof,ensure_ascii=False,indent=2))+'</pre></html>'
    (out/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps(dict(summary=summary,paired=paired),ensure_ascii=False,indent=2));print(out/'report.html')


if __name__=='__main__':main()
