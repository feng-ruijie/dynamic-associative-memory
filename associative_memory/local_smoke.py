"""Small real-model feasibility probes; not a benchmark or correctness guarantee."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time

from .cli import retriever_for
from .local_model import LocalModel
from .store import Store

ROOT = Path(__file__).resolve().parents[1]


def object_schema(properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def text():
    return {"type": "string"}


def extraction_schema(ids):
    item = object_schema({"content": text(), "memory_type": {"type": "string", "enum": ["fact", "event", "decision", "preference"]},
                          "source_ids": {"type": "array", "items": {"type": "string", "enum": ids}, "minItems": 1},
                          "source_quote": text()})
    return object_schema({"memories": {"type": "array", "items": item, "maxItems": 6}})


RELATION_SCHEMA = object_schema({"related": {"type": "boolean"},
                                 "relation_type": {"type": "string", "enum": ["same_entity", "same_event", "none"]},
                                 "reason": text()})


def extraction_check(value, records, empty=False, uncertain=False):
    rows = value.get("memories")
    if not isinstance(rows, list):
        return {"structure_and_sources_valid": False}
    valid = True
    for row in rows:
        ids = row.get("source_ids", [])
        quote = row.get("source_quote", "")
        valid &= (isinstance(row.get("content"), str) and bool(row["content"].strip())
                  and isinstance(ids, list) and bool(ids) and all(i in records for i in ids)
                  and isinstance(quote, str) and bool(quote)
                  and any(quote in records[i] for i in ids if i in records))
    result = {"structure_and_sources_valid": bool(valid), "memory_count": len(rows)}
    if empty:
        result["empty_response_not_stored"] = rows == []
    if uncertain:
        result["uncertainty_preserved"] = bool(rows) and any(
            word in row["content"] for row in rows for word in ("可能", "未确定", "不确定", "没确定", "尚未"))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="本地 Qwen3.5 4B 可行性小测，不访问云模型")
    parser.add_argument("--output")
    parser.add_argument("--db", default=str(ROOT / "runs/v0_1_verified/memory.sqlite"))
    parser.add_argument("--prompt-version", choices=("baseline", "explicit"), default="explicit")
    args = parser.parse_args(argv)
    if not Path(args.db).is_file():
        raise FileNotFoundError("请先运行本地检索 demo，或用 --db 指定已有记忆数据库；本测试不会静默跳过回答环节。")
    out = Path(args.output).resolve() if args.output else ROOT / "runs" / datetime.now(timezone(timedelta(hours=8))).strftime("local-model-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    model = LocalModel(timeout=240)
    installed = model.models()
    if model.model not in [m.get("name") for m in installed.get("models", [])]:
        raise RuntimeError("Model missing; run scripts/start_local_model.ps1 -PullModel first")
    rows = []

    def probe(case_id, stage, system, user, schema, checker, max_output=768):
        start = time.perf_counter()
        record = dict(case_id=case_id, stage=stage, prompt={"system":system,"user":user}, schema=schema)
        try:
            response = model.chat([dict(role="system",content=system), dict(role="user",content=user)], schema, max_output)
            value = json.loads(response["message"]["content"])
            record.update(response=response, parsed=value, checks=checker(value), completed=True)
            count, duration = response.get("eval_count",0), response.get("eval_duration",0)
            record["generation_tokens_per_second"] = count/(duration/1e9) if duration else None
        except Exception as exc:
            record.update(completed=False, error=f"{type(exc).__name__}: {exc}")
        record["wall_seconds"] = round(time.perf_counter()-start,3)
        rows.append(record)
        with (out/"responses.jsonl").open("a",encoding="utf-8") as handle:
            handle.write(json.dumps(record,ensure_ascii=False)+"\n")
        print(case_id, json.dumps(record.get("checks", record.get("error")),ensure_ascii=False),
              f"{record['wall_seconds']}s", flush=True)

    extract_system = "只根据给定对话抽取可持久化信息，输出指定JSON。每条记忆尽量只表达一个事实，保留对象、时间与不确定性。source_ids必须指向原文，source_quote必须逐字摘录对应原文。礼貌回复不产生记忆，返回空数组。禁止补充常识或猜测。"
    if args.prompt_version == "explicit":
        extract_system += "必须覆盖每句中的所有独立信息，特别是人物姓名、负责人、项目、日期，不只提取最后一个信息。人物任职和提交日期应分别保存。尚未确定的计划也可作为记忆，但content必须保留可能、未确定等限定词，不能因不确定就删除。输出前逐项检查有没有漏掉原文的人名或明确安排。"
    records = {"r1":"晨星项目由冯瑞杰负责，设计书计划周五提交。", "r2":"远山项目由赖均朗负责，演示安排在周三。"}
    def factual_check(value):
        checks=extraction_check(value,records)
        content="\n".join(row.get("content","") for row in value.get("memories",[]))
        checks["names_and_dates_retained"]=all(word in content for word in ("冯瑞杰","赖均朗","周五","周三"))
        return checks
    probe("extract_facts", "extraction", extract_system, json.dumps(records,ensure_ascii=False),
          extraction_schema(list(records)), factual_check)
    records_empty = {"r1":"好的，谢谢！", "r2":"明白了。"}
    probe("extract_empty", "extraction", extract_system, json.dumps(records_empty,ensure_ascii=False),
          extraction_schema(list(records_empty)), lambda v: extraction_check(v,records_empty,empty=True),256)
    records_uncertain = {"r1":"我可能下周去杭州，还没确定。"}
    probe("extract_uncertain", "extraction", extract_system, json.dumps(records_uncertain,ensure_ascii=False),
          extraction_schema(list(records_uncertain)), lambda v: extraction_check(v,records_uncertain,uncertain=True),384)

    relation_system = "判断给定两条记忆是否指向同一个具体实体或同一个具体事件。仅表面主题相似或同名不算同一实体。输出指定JSON；不相关时related=false且relation_type=none。"
    if args.prompt_version == "explicit":
        relation_system += "实体包括人、具体项目、产品和地点。先列出两条记忆中明确提到的实体，若存在共同具体实体就标same_entity；两条分别介绍同一项目的负责人和发布日期，也属于同一实体，不能因属性不同判为无关。同名但原文明说不同人时才不合并。这里判断的是内容联系，不要求两个句子表达同一个事实。"
    probe("relation_positive", "relation", relation_system,
          "A：Atlas 项目的负责人是小林。\nB：Atlas 项目计划在周五发布。", RELATION_SCHEMA,
          lambda v: {"expected_relation": v.get("related") is True and v.get("relation_type")=="same_entity"},256)
    probe("relation_negative", "relation", relation_system,
          "A：心理咨询师 Sarah 在领养支持会议上给了我职业建议。\nB：我的同事 Sarah 负责采购，她不是那位心理咨询师。", RELATION_SCHEMA,
          lambda v: {"different_people_not_linked": v.get("related") is False and v.get("relation_type")=="none"},256)

    if Path(args.db).is_file():
        cases = [("answer_career","career","我在哪里认识影响职业选择的心理咨询师？","领养支持会议"),
                 ("answer_projects","projects","需要在周五上线的项目由谁负责？","小林"),
                 ("answer_abstain","career","那位心理咨询师的手机号码是多少？",None)]
        with Store(args.db) as store:
            for cid, ns, question, expected in cases:
                rid=f"{ns}__static__order0"
                before=store.state_hash(ns,rid)
                retrieval=retriever_for(store,rid).retrieve(rid,question)
                ids=retrieval["source_ids"]
                schema=object_schema({"answer":text(),"source_ids":{"type":"array","items":{"type":"string","enum":ids}}})
                def checker(v, expected=expected, ids=ids):
                    answer=v.get("answer","")
                    return {"source_ids_valid":isinstance(v.get("source_ids"),list) and set(v["source_ids"])<=set(ids),
                            "expected_answer_or_abstention": expected in answer if expected else any(w in answer for w in ("不知道","未提供","没有提供","无法","未提及","没有提到","不清楚","没有记录"))}
                probe(cid,"retrieved_answer","仅根据上下文回答问题。没有证据时明确说不知道，不编造。source_ids只填写答案确实依据的原始source ID；拒答时可为空。输出指定JSON。",
                      retrieval["context"]+"\n问题："+question,schema,checker,384)
                if before != store.state_hash(ns,rid):
                    raise RuntimeError("Frozen retrieval state unexpectedly changed")
    loaded=model.status()
    complete=[r for r in rows if r["completed"]]
    speeds=[r["generation_tokens_per_second"] for r in complete if r.get("generation_tokens_per_second")]
    summary={"model":model.model,"base_url":model.base_url,"num_ctx":4096,"think":False,"prompt_version":args.prompt_version,
             "installed_models":installed,"loaded_models":loaded,"calls":len(rows),
             "completed_calls":len(complete),"cloud_api_calls":0,
             "generation_tokens_per_second_mean":sum(speeds)/len(speeds) if speeds else None,
             "total_wall_seconds":sum(r["wall_seconds"] for r in rows),
             "case_checks":{r["case_id"]:r.get("checks",{"error":r.get("error")}) for r in rows},
             "failed_checks":[f"{r['case_id']}.{key}" for r in rows for key,value in r.get("checks",{}).items() if value is False],
             "limitations":["仅8个定向可行性探针，不是准确率benchmark","结构与来源校验不能证明所有提取内容正确","检索仍用旧版TF-IDF，未接入真实embedding","原记忆库未由本次提取结果替换"]}
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Results:",out,flush=True)
    return 0 if len(complete)==len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
