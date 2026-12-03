"""Verify paired trial records and render a self-contained local results page."""
import argparse
from html import escape
from itertools import product
import os
from pathlib import Path
from statistics import mean

import numpy as np

from .cli import ROOT, read_json, write_json
from .store import Store
from .usage_data import DATA, ORDERS, digest
from .usage_study import GRAPHS, METHODS, PROTOCOL, chinese_refusal


NAMES = dict(vector='直接检索', static='静态内容图', dynamic='动态共同检索',
             shuffled='打乱记忆配对', frequency='按历史频次加分')
CONDITIONS = dict(continuity='延续前一主题', shift='切换主题', distraction='近似实体干扰')
GNAME = dict(automatic='模型自动建图', annotated='人工标记实体关系')


def metrics(rows):
    answers = [r for r in rows if 'prediction' in r]
    return dict(unique_questions=len({r['id'] for r in rows}), observations=len(rows),
                recall=100*mean(r['source_recall'] for r in rows), complete=100*mean(r['complete'] for r in rows),
                mean_selected=mean(len(r['selected_ids']) for r in rows), answer_count=len(answers),
                answer_f1=100*mean(r['char_f1'] for r in answers) if answers else None,
                exact=100*mean(r['exact_match'] for r in answers) if answers else None,
                refusals=sum(r['refusal'] for r in answers) if answers else None)


def paired(rows):
    keys = {(r['id'],r['order'],r['method']):r for r in rows}
    changes = []
    for s in rows:
        if s['method'] != 'static':
            continue
        d = keys[s['id'],s['order'],'dynamic']
        changes.append(dict(id=s['id'], scenario=s['scenario'], condition=s['condition'], order=s['order'],
                            delta=d['source_recall']-s['source_recall'],
                            set_changed=set(s['source_ids'])!=set(d['source_ids'])))
    by_scene = {}
    for c in changes:
        by_scene.setdefault((c['condition'],c['scenario']),[]).append(c['delta'])
    rng = np.random.default_rng(42)
    strata = [[mean(values) for (condition,_),values in by_scene.items() if condition==k] for k in CONDITIONS]
    sims = sum(rng.choice(x,size=(10000,len(x))).sum(axis=1) for x in strata) * 100 / len(by_scene)
    return dict(delta=100*mean(c['delta'] for c in changes),
                interval=[float(x) for x in np.quantile(sims,[.025,.975])],
                better=sum(c['delta']>0 for c in changes), same=sum(c['delta']==0 for c in changes),
                worse=sum(c['delta']<0 for c in changes), changed=sum(c['set_changed'] for c in changes),
                by_order=[100*mean(c['delta'] for c in changes if c['order']==i) for i in range(len(ORDERS))],
                by_condition={k:100*mean(c['delta'] for c in changes if c['condition']==k) for k in CONDITIONS})


def audit(build, out, data):
    meta, protocol = read_json(build/'build.json'), read_json(out/'protocol.json')
    labels = read_json(data/'labels.json')
    if protocol['build'] != digest(build/'build.json') or meta['inputs']['labels.json'] != digest(data/'labels.json'):
        raise ValueError('Construction or labels differ from protocol')
    rows, support = read_json(out/'questions.json'), read_json(out/'supports.json')
    expected = {(g,m,o,q['id']) for g,m,o in product(GRAPHS,METHODS,range(len(ORDERS)))
                for scene in labels.values() for q in scene['questions']}
    actual = {(r['graph'],r['method'],r['order'],r['id']) for r in rows}
    if actual != expected or len(rows)!=len(expected):
        raise ValueError('Missing or repeated trial')
    gold = {q['id']:(ns,s,q) for ns,s in labels.items() for q in s['questions']}
    for row in rows:
        ns,scene,q = gold[row['id']]
        targets = set(q['evidence'])
        found = set(row['source_ids']) & targets
        qa = row['method'] in PROTOCOL['answer_methods'] and row['order']==PROTOCOL['answer_order']
        if (row['question']!=q['question'] or row['reference']!=q['answer'] or row['gold_sources']!=q['evidence']
                or row['scenario']!=ns or row['split']!=scene['split'] or row['condition']!=scene['condition']
                or (row['source_recall'],row['complete'])!=(len(found)/len(targets),int(found==targets))
                or ('prediction' in row)!=qa or row['context_tokens']>protocol['configuration']['budget_tokens']
                or len(row['selected_ids'])>protocol['configuration']['max_selected_nodes']
                or (qa and (not set(row['prediction']['source_ids'])<=set(row['source_ids'])
                            or row['refusal']!=chinese_refusal(row['prediction']['answer'])))):
            raise ValueError(f'Invalid trial {row["id"]}')
    ranked = read_json(out/'retrieval.json')
    if (len(ranked)!=len(rows) or any(any(r[k]!=brief[k] for k in ('graph','id','method','order','source_ids','context'))
                                     for r,brief in zip(ranked,rows))):
        raise ValueError('Retrieval and answer records differ')
    summary = {}
    for graph in GRAPHS:
        trials = support[graph]
        if (len(trials)!=len(labels)*len(ORDERS)
                or not all(t['frozen_verified'] and t['zero_history_parity'] for t in trials.values())):
            raise ValueError('Missing freeze or zero-history verification')
        summary[graph] = {}
        for split in ('dev','test'):
            subset = [r for r in rows if r['graph']==graph and r['split']==split]
            summary[graph][split] = dict(methods={m:metrics([r for r in subset if r['method']==m]) for m in METHODS},
                                         paired=paired(subset))
        summary[graph]['shuffle'] = dict(trials=len(trials), unchanged=sum(t['shuffle']['changed']==0 for t in trials.values()),
            mean_edges=mean(t['shuffle']['edges'] for t in trials.values()),
            changed=sum(t['shuffle']['changed'] for t in trials.values()), edges=sum(t['shuffle']['edges'] for t in trials.values()))
        with Store(build/(graph+'.sqlite')) as db:
            sources = {ns:{n['memory_id']:n['source_ids'] for n in db.list_nodes(ns)} for ns in labels}
        misses = [r for r in ranked if r['graph']==graph and r['method']=='dynamic'
                  and r['order']==0 and r['split']=='test' and not r['complete']]
        outside = sum(not set(r['gold_sources']) <= {s for n in r['candidate_ids'] for s in sources[r['scenario']][n]}
                      for r in misses)
        summary[graph]['first_order_misses']=dict(incomplete=len(misses), missing_from_candidates=outside,
                                                  ranked_out=len(misses)-outside)
    calls = read_json(build/'construction_calls.json') + read_json(out/'calls.json')
    summary['execution'] = dict(local_requests=sum(not c['cached'] for c in calls), cache_hits=sum(c['cached'] for c in calls),
                                token_ceiling=max(r['context_tokens'] for r in rows), rows=len(rows),
                                answers=sum('prediction' in r for r in rows), model=meta['models'],
                                zero_history_and_frozen_checks=sum(len(v) for v in support.values()))
    summary['files'] = {n:digest(out/n) for n in ('protocol.json','retrieval.json','supports.json','questions.json','calls.json')}
    write_json(out/'summary.json',summary)
    return rows,summary


def table(head, body):
    def tr(cells, tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in cells)+'</tr>'
    return '<table><thead>'+tr(head,'th')+'</thead><tbody>'+''.join(tr(row,'td') for row in body)+'</tbody></table>'


def report(build, out, data):
    rows, summary = audit(build,out,data)
    pilot = ROOT/'runs/official_pilot_40'
    optimization = ROOT/'runs/memory_optimization_report'
    public = read_json(pilot/'scores.json')
    def link(path,label):
        return '<a href="'+escape(Path(os.path.relpath(path,out)).as_posix(),quote=True)+'">'+escape(label)+'</a>'
    content = ['<h1>动态关联记忆系统实验结果</h1><p>OS人能飞　冯瑞杰、赖均朗</p>',
               '<h2>同机公开问答</h2><p>双方用同一台 RTX 5060 笔记本和本地 Qwen3.5 4B，对同一段历史中的 40 道新题作答。公开题没有模拟使用历史。表内为作者口径的词集合 F1，满分 100。全部题使用作者修正后的对抗评分。</p>']
    content.append(table(['方法','32 道可回答题','全部 40 题','可回答题拒答','对抗题答对'],
                         [(name,f'{v["answerable_f1"]:.2f}',f'{v["all_f1"]:.2f}',v['answerable_refusals'],f'{v["adversarial_correct"]}/8')
                          for key,name in [('author','A-MEM 作者实现'),('ours','我们的系统'),('shared_reader','我们的记忆配作者回答提示与向量模型')]
                          for v in [public['summary'][key]]]))
    content += ['<p>'+link(pilot/'report.html','40 题逐题答案、原文和评分')+'　'+link(optimization/'report.html','另两组 30 题优化前后的配对结果')+'</p>',
                '<h2>使用历史能否帮助找回证据</h2><p>每个中文自建情景有 10 条事实。先用 4 个请求模拟使用，再冻结记忆，检索 2 个后续问题。每题最多选 3 条、128 个模型词元。用 3 种顺序重复相同的早期请求。6 个开发情景和 18 个测试情景共用写作结构，结论限于这批合成任务。</p>',
                '<p>召回率是每题找回的标注原文比例的平均数。证据齐全率要求找齐该题全部标注原文。部分问题可能用更短的证据路径作答。只有静态和动态两组在第一种顺序下调用相同的本地模型回答，答案分数按中文字符重叠计算。</p>']
    for graph in GRAPHS:
        block = summary[graph]['test']
        content.append('<h3>'+GNAME[graph]+' · 36 道测试题</h3>')
        content.append(table(['方法','证据召回率','证据齐全率','首个顺序答案 F1','完全匹配','拒答'],
                        [(NAMES[m],f'{v["recall"]:.2f}%',f'{v["complete"]:.2f}%',
                          f'{v["answer_f1"]:.2f}' if v['answer_count'] else '—',
                          f'{v["exact"]:.2f}%' if v['answer_count'] else '—',
                          str(v['refusals']) if v['answer_count'] else '—') for m,v in block['methods'].items()]))
        p = block['paired']
        content.append(f'<p>相对静态图，动态更新的召回率差值为 {p["delta"]:+.2f} 个百分点。按情景分层重采样的 95% 区间为 {p["interval"][0]:+.2f} 至 {p["interval"][1]:+.2f}。36 道题各跑 3 次，共 108 次配对，其中 {p["better"]} 次提升、{p["same"]} 次持平、{p["worse"]} 次下降。三个顺序的差值分别为 '+ '、'.join(f'{v:+.2f}' for v in p['by_order'])+' 个百分点。</p>')
        content.append(table(['测试情景','动态减静态的召回率差值（百分点）'],[(CONDITIONS[k],f'{v:+.2f}') for k,v in p['by_condition'].items()]))
    stats=summary['automatic']['shuffle']
    misses=summary['automatic']['first_order_misses']
    content.append(f'<p>自动图第一种顺序下，动态方法有 {misses["incomplete"]} 道题没有找齐标注原文。其中 {misses["missing_from_candidates"]} 道在候选阶段已缺少原文，另外 {misses["ranked_out"]} 道的候选包含全部标注原文，但在排序和预算裁剪后丢失。</p>')
    content.append(f'<p>人工关系图与自动图共用同一批节点。打乱配对保留节点度数和有效权重的多重集，不能保证每个节点的权重总和相等。自动图的 {stats["trials"]} 次学习中有 {stats["unchanged"]} 次未能改变配对，共替换 {stats["changed"]}/{stats["edges"]} 条边。频率对照在静态候选池内给曾被选中的节点加分。直接检索也使用相同的紧凑证据和相邻原文规则。</p>')
    subset = [r for r in rows if r['graph']=='automatic' and r['split']=='test' and r['order']==0]
    keyed = {(r['id'],r['method']):r for r in subset}
    content.append('<h2>自动图逐题结果</h2><p>下表展示第一种顺序的全部 36 道测试题。展开问题可核对静态、动态两组的原始证据及模型引用。</p>')
    for d in [r for r in subset if r['method']=='dynamic']:
        s=keyed[d['id'],'static']
        content.append('<details><summary>'+escape(d['id']+'　'+d['question'])+'</summary><p>参考答案　'+escape(d['reference'])+'　标注原文　'+escape('、'.join(d['gold_sources']))+'</p>')
        for row in (s,d):
            pred=row['prediction']
            content.append('<p><b>'+NAMES[row['method']]+'</b>　'+escape(pred['answer'])+'　引用 '+escape('、'.join(pred['source_ids']) or '无')+'</p><pre>'+escape(row['context'])+'</pre>')
        content.append('</details>')
    content+=['<h2>运行记录</h2><p>'+'　'.join(link(out/file,name) for file,name in [('summary.json','开发集、测试集和文件校验值'),('protocol.json','配置与顺序'),('supports.json','支持问题与配对轨迹'),('retrieval.json','全部检索排序'),('questions.json','逐题评分')])+'</p>']
    style='body{max-width:860px;margin:3rem auto;padding:0 1.2rem;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#202727}h1,h2,h3{line-height:1.3}h2{margin-top:2.3em}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.45em;border-bottom:1px solid #cbd3d3}th:first-child,td:first-child{text-align:left}th{background:#edf3f2}a{color:#175c60}details{border-bottom:1px solid #ddd;padding:.5em 0}summary{cursor:pointer}pre{white-space:pre-wrap;background:#f1f4f4;padding:1em}'
    (out/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>动态关联记忆系统实验结果</title><style>'+style+'</style><main>'+''.join(content)+'</main></html>',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=DATA)
    args=parser.parse_args()
    report(args.build,args.output,args.data)
