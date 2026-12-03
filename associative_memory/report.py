"""Write a self-contained, local HTML experiment report from completed runs."""
import argparse
from collections import defaultdict
from html import escape
from hashlib import sha256
import json
from pathlib import Path

from .run_validation import load_completed_run

NAMES={'raw':'原始向量','raw_budget_fill':'原始向量充分填充预算','vector':'结构化向量','vector_budget_fill':'结构化向量充分填充预算','static':'静态关联图','dynamic':'动态关联图','amem_original_core':'A-MEM 受限核心诊断（非完整复现）'}


def write_report(run_dir, labels_path, destination=None):
    manifest,labels,rows=load_completed_run(run_dir,labels_path)
    run_dir=Path(run_dir)
    destination=Path(destination) if destination else run_dir/'report.html'
    lookup={(ns,q['query_id']):q for ns,qs in labels.items() for q in qs}
    by_mode=defaultdict(list);by_question=defaultdict(dict)
    for row in rows:
        mode=row.get('mode','amem_original_core');by_mode[mode].append(row)
        by_question[(row['namespace_id'],row['query_id'])][mode]=row
    official_path=run_dir/'official_scores.json'
    official=None
    if official_path.exists():
        official=json.loads(official_path.read_text(encoding='utf-8'))
        if not official.get('completion_checked') or official.get('results_sha256')!=sha256((run_dir/'results.jsonl').read_bytes()).hexdigest():
            raise ValueError('Official scores are incomplete or refer to different result rows')
    metric='LoCoMo 官方 F1' if official else '字符 F1（开发诊断）'
    native=manifest.get('evaluation_variant')=='upstream advancedMemAgent methods restored'
    method_name=lambda mode:'A-MEM 原作者问答流程（本地模型）' if native and mode=='amem_original_core' else NAMES[mode]
    official_cases={(r['mode'],r['namespace_id'],r['query_id']):r['official_f1'] for r in official['cases']} if official else {}
    def average(method,key):
        vals=[r['metrics'].get(key) for r in by_mode[method] if r['metrics'].get(key) is not None]
        return sum(vals)/len(vals) if vals else None
    def fmt(value):return 'N/A' if value is None else f'{100*value:.1f}%'
    table=[]
    for mode in by_mode:
        f1=official['means'][mode] if official else average(mode,'char_f1')
        table.append('<tr><td>'+escape(method_name(mode))+'</td><td>'+str(len(by_mode[mode]))+'</td><td>'+fmt(average(mode,'evidence_recall'))+
                     '</td><td>'+fmt(average(mode,'all_evidence_success'))+'</td><td>'+fmt(average(mode,'exact_match'))+'</td><td>'+fmt(f1)+'</td></tr>')
    cases=[]
    changes=defaultdict(int)
    for key, methods in by_question.items():
        gold=lookup[key]
        if 'vector' in methods and 'static' in methods:
            v=methods['vector']['metrics'].get('exact_match');s=methods['static']['metrics'].get('exact_match')
            if v is not None and s is not None:changes['改善' if s>v else '退化' if s<v else '持平']+=1
        body=[]
        for mode,row in methods.items():
            retrieved=row.get('retrieval',row)
            case_f1=official_cases[(mode,key[0],key[1])] if official else row['metrics'].get('char_f1')
            body.append('<h4>'+escape(method_name(mode))+'</h4><p><strong>回答：</strong>'+escape(row['answer']['answer'])+'</p>'
                '<p>'+escape(metric)+'：'+fmt(case_f1)+'；严格匹配：'+fmt(row['metrics'].get('exact_match'))+'</p>'
                '<p>模型建议引用：'+escape(', '.join(row['answer'].get('source_ids',[])))+'；上下文中的来源：'+escape(', '.join(retrieved['source_ids']))+'</p>'
                '<details><summary>查看完整上下文与检索路径</summary><pre>'+escape(retrieved.get('context',''))+'</pre><pre>'+
                escape(json.dumps(retrieved.get('ranked',[]),ensure_ascii=False,indent=2))+'</pre></details>')
        cases.append('<details class="case"><summary>'+escape(key[0]+'/'+key[1]+' '+gold['query'])+'</summary>'
                     '<p>标准答案：'+escape(' / '.join(gold.get('answers',[])))+'</p>'
                     '<p>标注证据组：'+escape(json.dumps(gold.get('evidence_sets',[]),ensure_ascii=False))+'</p>'+''.join(body)+'</details>')
    scope='公开数据子集，不能代表完整 LoCoMo 或论文分数' if official else '本次指定样本的开发诊断；字符 F1 不是 LoCoMo 官方分数。'
    scope+=' '+manifest.get('dataset_description',manifest.get('limitations',[''])[0])
    checks_path=run_dir/'checks.json'
    checks=json.loads(checks_path.read_text(encoding='utf-8')) if checks_path.exists() else []
    check_text=f'{len(checks)} 项运行状态检查全部通过' if checks and all(c.get('passed') for c in checks) else '该旧版产物未保存独立检查清单；评分完整性已重新校验'
    if checks and not all(c.get('passed') for c in checks):raise ValueError('Run invariant check failed')
    budget=manifest.get('budget_tokens',manifest.get('config',{}).get('budget_tokens'))
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>动态关联记忆系统 实验报告</title><style>
body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#17202a;max-width:1080px;margin:32px auto;padding:0 24px;background:#fff}
h1{font-size:28px}h2{font-size:21px;margin-top:30px}h4{margin-bottom:4px}p{margin:8px 0}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{border:1px solid #cbd2d9;padding:10px 12px;text-align:left}th{background:#eef2f6}.case{border-top:1px solid #ccd3dc;padding:14px 0}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;word-break:break-word;background:#f5f7fa;padding:12px;font-size:13px}small{color:#52606d}
</style><h1>动态关联记忆系统 实验报告</h1>'''
    if 'upstream_commit' in manifest:
        if native:
            html+='<p><strong>本次已恢复作者的查询扩展与分类回答提示，并使用完整检索内容。仍更换了本地模型并沿用之前的记忆构建参数，不是论文原分数复现，也不能与2000-token统一对照直接排名。</strong></p>'
        else:
            html+='<p><strong>基线定位更正：此处是受限的记忆核心诊断，省略了作者的查询扩展与分类回答提示，并额外裁剪了上下文。不能把本分数当作标准 A-MEM 性能，也不能据此声称超过原论文。</strong> <a href="../amem_native_evaluator_local/report.html">查看恢复作者问答流程的补测</a></p>'
    budget_description='生成窗口：'+str(budget)+' tokens；未额外裁剪记忆' if native else '统一记忆预算：'+str(budget)+' tokens'
    html+='<p>'+escape(scope)+'</p><p>'+budget_description+'；独立情景：'+str(len(labels))+'；不同问题：'+str(len(lookup))+'。</p>'
    html+='<p>'+escape(check_text)+'</p><h2>同条件对照</h2><table><tr><th>方法</th><th>题数</th><th>证据召回</th><th>完整证据命中</th><th>严格答案匹配</th><th>'+escape(metric)+'</th></tr>'+''.join(table)+'</table>'
    html+='<p>静态图相对结构化向量的严格匹配变化：'+escape('，'.join(f'{k} {changes[k]} 题' for k in ('改善','退化','持平')))+'。</p>'
    html+='<p>严格答案匹配对额外文字敏感，不等于人工正确率。模型建议的引用只校验编号存在，尚未证明每条引用足以支持答案。动态组没有支持历史时会退化为静态组；成绩相同不能证明动态机制有效。</p>'
    html+='<p>公开证据指标按数据集标注的原文 ID 计算，不保证每组标注都是最小充分证据；未标注的负例不被自动视为无关。</p>'
    html+='<h2>逐题证据</h2>'+''.join(cases)+'<h2>运行配置与限制</h2><pre>'+escape(json.dumps(manifest,ensure_ascii=False,indent=2))+'</pre><small>报告由已完成的本地结果生成，无外部脚本或网络资源。</small></html>'
    destination.write_text(html,encoding='utf-8')
    return destination


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--labels',required=True);p.add_argument('--output')
    a=p.parse_args();print(write_report(a.run,a.labels,a.output))


if __name__=='__main__':main()
