import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import islice, permutations
import json
from pathlib import Path
import platform
import sys
import time
import uuid
import numpy as np

from . import __version__
from .config import Config
from .embedding import LexicalEncoder, representation
from .evaluation import evidence_metrics, summarize
from .retrieval import Retriever
from .store import Store

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def format_metric(value):
    return "N/A" if value is None else f"{value:.3f}"


def config_from(path):
    return Config(**read_json(path)) if path else Config()


def ingest(store, payload):
    if payload.get("schema_version") != 1:
        raise ValueError("Only fixture schema_version 1 is supported")
    for namespace in payload["namespaces"]:
        ns = namespace["namespace_id"]
        for key, method in [("raw_interactions", store.add_raw), ("memories", store.add_node),
                            ("semantic_edges", store.add_semantic_edge)]:
            for item in namespace[key]:
                if item["namespace_id"] != ns:
                    raise ValueError("Fixture namespace mismatch")
                method(item)


def retriever_for(store, run_id):
    run = store.get_run(run_id)
    if run['config'].get('encoder_id') == 'qwen3-embedding:0.6b':
        from .model_cache import ModelCache, SemanticEncoder
        cache=ModelCache()
        if run['config'].get('embedding_digest') != cache.digests['qwen3-embedding:0.6b']:
            raise ValueError('Embedding model changed since this run was built')
        return Retriever(store,SemanticEncoder(cache),Config(**run['config']))
    ns = run["namespace_id"]
    if run["mode"] == "raw":
        texts = [r["content"] for r in store.list_raw(ns)]
    else:
        texts = [representation(n) for n in store.list_nodes(ns) if n.get("index_status", "active") != "rejected"]
    return Retriever(store, LexicalEncoder(texts), Config(**run["config"]))


def retrieve_event(store, run_id, query, event_id, phase, retriever=None):
    old = store.get_event(run_id, event_id)
    if old is not None:
        if old["query"] != query or old["phase"] != phase:
            raise ValueError("event_id already belongs to another query or phase")
        return old
    result = (retriever or retriever_for(store, run_id)).retrieve(run_id, query)
    result.update(event_id=event_id, phase=phase)
    return store.record_event(run_id, result)


def run_demo(args):
    config = config_from(args.config)
    # The system view is loaded independently of the evaluator labels.
    system_view = read_json(args.data)
    out = Path(args.output).resolve() if args.output else ROOT / "runs" / datetime.now(timezone(timedelta(hours=8))).strftime("local-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rows, run_specs, checks = [], [], []
    modes = ("raw", "vector", "static", "dynamic")
    with Store(out / "memory.sqlite") as store:
        ingest(store, system_view)
        for scenario in system_view["namespaces"]:
            ns = scenario["namespace_id"]
            supports = scenario["support_queries"]
            orders = list(islice(permutations(range(len(supports))), args.orders)) or [()]
            for order_index, order in enumerate(orders):
                for mode in modes:
                    rid = f"{ns}__{mode}__order{order_index}"
                    store.create_run(rid, ns, mode, config.to_dict())
                    run_specs.append(dict(run_id=rid, namespace_id=ns, mode=mode,
                                          order_index=order_index, support_order=[supports[i] for i in order]))
        store.backup(out / "initial.sqlite")
        # Exact zero-history parity check, using support text, never gold.
        for scenario in system_view["namespaces"]:
            ns = scenario["namespace_id"]
            probe = scenario["support_queries"][0]["query"] if scenario["support_queries"] else "记忆"
            static = retriever_for(store, f"{ns}__static__order0").retrieve(f"{ns}__static__order0", probe)
            dynamic = retriever_for(store, f"{ns}__dynamic__order0").retrieve(f"{ns}__dynamic__order0", probe)
            keys = ("candidate_ids", "selected_ids", "source_ids", "context", "seeds", "ranked")
            passed = all(static[key] == dynamic[key] for key in keys)
            checks.append(dict(check="zero_history_parity", namespace_id=ns, passed=passed))
            if not passed:
                raise RuntimeError("Empty usage graph changed retrieval results")
        for spec in run_specs:
            retriever = retriever_for(store, spec["run_id"])
            for support in spec["support_order"]:
                retrieve_event(store, spec["run_id"], support["query"], support["query_id"], "support", retriever)
        store.backup(out / "learned.sqlite")
        # Only here does the evaluator receive labels. The retriever receives
        # the current question string, never the label object.
        labels = read_json(args.labels)["namespaces"]
        for spec in run_specs:
            rid, ns = spec["run_id"], spec["namespace_id"]
            if not labels.get(ns):
                raise ValueError(f"No evaluation queries for namespace {ns}")
            before = store.state_hash(ns, rid)
            retriever = retriever_for(store, rid)
            for gold in labels[ns]:
                known_sources = {r["interaction_id"] for r in store.list_raw(ns)}
                labeled_sources = set(gold.get("irrelevant_source_ids", []))
                for group in gold.get("evidence_sets", []):
                    labeled_sources.update(group)
                if not labeled_sources <= known_sources:
                    raise ValueError(f"Unknown evidence ID in evaluator labels for {ns}")
                event = retrieve_event(store, rid, gold["query"], gold["query_id"], "query", retriever)
                rows.append(dict(run_id=rid, namespace_id=ns, mode=spec["mode"], order_index=spec["order_index"],
                                 query_id=gold["query_id"], query=gold["query"],
                                 metrics=evidence_metrics(event, gold), retrieval=event))
            after = store.state_hash(ns, rid)
            checks.append(dict(check="frozen_state", run_id=rid, passed=before == after, state_hash=after))
            if before != after:
                raise RuntimeError("Frozen evaluation mutated memory state")
        event_count = sum(len(store.list_events(spec["run_id"])) for spec in run_specs)
        namespace_exports = {s["namespace_id"]: store.export_state(s["namespace_id"]) for s in system_view["namespaces"]}
    summary = summarize(rows)
    with (out / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(out / "summary.json", summary)
    write_json(out / "checks.json", checks)
    write_json(out / "memory_export.json", namespace_exports)
    manifest = {
        "version": __version__, "python": platform.python_version(), "numpy": np.__version__, "encoder": LexicalEncoder.model_id,
        "fixture_kind": system_view.get("fixture_kind"), "config": config.to_dict(),
        "budget_unit": "utf8_bytes_not_model_tokens", "feedback": "selected_simulated",
        "generation": "disabled", "api_calls": 0, "qa_metrics": "not_measured",
        "input_hashes": {str(Path(path).resolve()): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                         for path in [args.data, args.labels, args.config] if path},
        "code_hashes": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(Path(__file__).parent.glob("*.py"))},
        "runs": run_specs, "event_count": event_count, "retrieval_count": len(rows),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "limitations": ["人工开发样例和人工内容图，不是独立测试集", "词项TF-IDF，不是预训练语义向量",
                        "UTF-8字节预算，不是真实模型token预算", "未调用生成模型，未测问答准确率",
                        "多顺序不增加独立情景数量，不能据此作统计显著性结论"],
    }
    write_json(out / "manifest.json", manifest)
    names = dict(raw="原始向量", vector="结构化向量", static="静态关联图", dynamic="动态关联图")
    lines = ["动态关联记忆系统 本地首版运行", "", "仅人工开发情景的检索诊断；不是模型效果验证。",
             "向量：本地字词 TF-IDF；上下文预算：UTF-8 字节；API 调用：0；未生成答案。", ""]
    for mode in modes:
        metrics = summary[mode]["macro"]
        lines.append(f"{names[mode]}: 证据召回={format_metric(metrics['evidence_recall'])}, 完整证据命中={format_metric(metrics['all_evidence_success'])}, 平均上下文字节={format_metric(metrics['context_bytes'])}")
    lines += ["", f"情景数={len(system_view['namespaces'])}; 检索次数={len(rows)}; 状态检查={len(checks)} 全通过。",
              "查看 results.jsonl 的 ranked.paths、selected_ids、source_ids 和 context 可逐条追踪。",
              "initial.sqlite 是学习前快照，learned.sqlite 是支持阶段后快照，memory.sqlite 含完整事件日志。"]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n结果目录：{out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="动态关联记忆系统 本地原型（不调用API）")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="运行人工情景的四组检索对照")
    demo.add_argument("--data", default=str(ROOT / "data/demo/system.json"))
    demo.add_argument("--labels", default=str(ROOT / "data/demo/evaluation.json"))
    demo.add_argument("--config", default=str(ROOT / "configs/local_demo.json"))
    demo.add_argument("--output")
    demo.add_argument("--orders", type=int, choices=(1, 2, 3), default=3)
    load = sub.add_parser("load", help="导入人工结构化记忆，不进行自动提取")
    load.add_argument("--data", required=True); load.add_argument("--db", required=True)
    new = sub.add_parser("new-run", help="从空使用图创建隔离运行")
    new.add_argument("--db", required=True); new.add_argument("--namespace", required=True)
    new.add_argument("--run-id", required=True); new.add_argument("--mode", choices=("raw","vector","static","dynamic"), required=True)
    new.add_argument("--config")
    for action in ("query", "support"):
        p = sub.add_parser(action, help="冻结检索" if action == "query" else "提交一次模拟共同检索反馈")
        p.add_argument("--db", required=True); p.add_argument("--run-id", required=True)
        p.add_argument("--text", required=True); p.add_argument("--event-id", required=(action == "support"))
    export = sub.add_parser("export", help="导出记忆和可选运行状态")
    export.add_argument("--db", required=True); export.add_argument("--namespace", required=True)
    export.add_argument("--run-id"); export.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            run_demo(args); return 0
        if args.command != "load" and not Path(args.db).is_file():
            raise ValueError("Database does not exist; use load or demo first")
        with Store(args.db) as store:
            if args.command == "load":
                ingest(store, read_json(args.data)); payload = {"loaded": args.data, "database": args.db}
            elif args.command == "new-run":
                store.create_run(args.run_id, args.namespace, args.mode, config_from(args.config).to_dict())
                payload = store.get_run(args.run_id)
            elif args.command in ("query", "support"):
                payload = retrieve_event(store, args.run_id, args.text, args.event_id or str(uuid.uuid4()), args.command)
            else:
                payload = store.export_state(args.namespace, args.run_id)
            text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
            if args.command == "export" and args.output:
                with Path(args.output).open("x", encoding="utf-8") as handle:
                    handle.write(text + "\n")
            else:
                print(text)
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
