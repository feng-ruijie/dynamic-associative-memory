"""Build authored diagnostic fixtures. No model or benchmark claims."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def scenario(name, records, edges, supports):
    raw, nodes = [], []
    for i, (text, entities) in enumerate(records, 1):
        raw.append(dict(namespace_id=name, interaction_id=f"r{i:02}",
                        session_id=f"s{(i-1)//2+1}", turn_id=str(i),
                        speaker_id="用户", speaker_role="user", content=text,
                        source_order=i, recorded_at=f"2026-10-{i:02}T12:00:00+08:00"))
        nodes.append(dict(namespace_id=name, memory_id=f"m{i:02}", content=text,
                          context="", memory_type="fact", source_ids=[f"r{i:02}"],
                          entity_keys=entities, keywords=[], index_status="active"))
    relationships = [dict(namespace_id=name, node_lo=f"m{a:02}", node_hi=f"m{b:02}",
                          relation_type="same_entity", semantic_score=0.9,
                          evidence_ids=[f"r{a:02}", f"r{b:02}"], status="active",
                          rationale="人工核验样例中两条记录指向同一具体实体") for a, b in edges]
    return dict(namespace_id=name, raw_interactions=raw, memories=nodes,
                semantic_edges=relationships,
                support_queries=[dict(query_id=f"support-{i}", query=q) for i,q in enumerate(supports)])


def main():
    namespaces = [
        scenario("career", [
            ("我在领养支持会议上认识了心理咨询师 Sarah。", ["person:counselor_sarah"]),
            ("心理咨询师 Sarah 鼓励我把心理咨询作为职业方向。", ["person:counselor_sarah"]),
            ("为准备心理咨询职业，我报名了周末培训。", ["course:counseling"]),
            ("同事 Sarah 负责公司的采购，她不是那位心理咨询师。", ["person:colleague_sarah"]),
            ("我的生日是十二月十日。", ["user:birthday"]),
            ("我每天早上喝一杯咖啡。", ["user:coffee"]),
            ("上次志愿服务在城北图书馆开展。", ["event:volunteer"]),
            ("最近读的小说叫山间来信。", ["book:letters"]),
            ("我下个月计划去苏州旅行。", ["trip:suzhou"]),
            ("健身教练建议我每周游泳两次。", ["person:coach"])
        ], [(1,2)], ["心理咨询师 Sarah 是怎么认识的，她给了我什么职业建议？",
                      "回顾与心理咨询师 Sarah 的相识以及职业方向。",
                      "我报名了什么培训，为什么准备这个职业？"]),
        scenario("projects", [
            ("Atlas 项目的负责人是小林。", ["project:atlas"]),
            ("Atlas 项目计划在周五发布。", ["project:atlas"]),
            ("小林负责检查上线前的无障碍功能。", ["person:lin"]),
            ("Nova 项目负责人是小周。", ["project:nova"]),
            ("Nova 项目计划在周三发布。", ["project:nova"]),
            ("Atlas 的文档保存在团队网盘。", ["project:atlas"]),
            ("采购申请需要小郑签字。", ["process:purchasing"]),
            ("培训课程安排在周六上午。", ["course:training"]),
            ("测试电脑放在第三会议室。", ["device:test_pc"]),
            ("外部讲座主题是数据库索引。", ["event:lecture"])
        ], [(1,2),(1,6),(2,6),(4,5)], ["Atlas 项目由谁负责，安排哪天发布？",
                                                "Atlas 的发布日期和负责人是什么？",
                                                "Nova 项目的负责人和发布日期分别是什么？"]),
        scenario("topic_shift", [
            ("杭州旅行安排在五月。", ["trip:hangzhou"]),
            ("杭州旅行住在西湖附近。", ["trip:hangzhou"]),
            ("杭州旅行想去吃片儿川。", ["trip:hangzhou"]),
            ("我入职远山公司的日期是六月三日。", ["job:yuanshan"]),
            ("远山公司的入职联系人是王老师。", ["job:yuanshan"]),
            ("周末要去城市公园散步。", ["event:walk"]),
            ("喜欢的运动是羽毛球。", ["user:sport"]),
            ("南京的朋友叫阿宁。", ["person:ning"]),
            ("最近在学习烘焙。", ["course:baking"]),
            ("家里的路由器放在客厅。", ["device:router"])
        ], [(1,2),(1,3),(2,3),(4,5)], ["杭州旅行什么时候去，住在哪里？",
                                                      "杭州旅行的住宿和想吃的食物是什么？",
                                                      "再回顾杭州行程时间和住宿安排。"])
    ]
    system = dict(schema_version=1, fixture_kind="manual_memory_and_graph_diagnostic",
                  description="三个公开可检查的人工开发情景；不是 LoCoMo，不是独立测试集。", namespaces=namespaces)
    labels = {"career": [
        ("q1", "我在哪里认识影响自己职业选择的心理咨询师？", [["r01","r02"]]),
        ("q2", "公司负责采购的 Sarah 是谁？", [["r04"]])],
        "projects": [("q1", "需要在周五上线的项目由谁负责？", [["r01","r02"]]),
                     ("q2", "小周负责的项目安排在周几发布？", [["r04","r05"]])],
        "topic_shift": [("q1", "入职远山公司的时间和联系人是什么？", [["r04","r05"]]),
                        ("q2", "我五月旅行的住宿区域是哪里？", [["r01","r02"]])]}
    evaluation = {"schema_version": 1, "namespaces": {}}
    for name, queries in labels.items():
        evaluation["namespaces"][name] = [
            dict(query_id=qid, query=q, evidence_sets=sets,
                 irrelevant_source_ids=[f"r{i:02}" for i in range(1,11) if f"r{i:02}" not in set(sum(sets,[]))])
            for qid,q,sets in queries]
    answers={
        'career': [['领养支持会议','在领养支持会议上'],['同事Sarah','同事 Sarah','我的同事Sarah']],
        'projects': [['小林'],['周三','星期三']],
        'topic_shift': [['六月三日，王老师','六月3日，王老师','6月3日，王老师'],['西湖附近']]
    }
    for name, queries in evaluation['namespaces'].items():
        for index,query in enumerate(queries): query['answers']=answers[name][index]
    out = ROOT / "data" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in [("system.json",system),("evaluation.json",evaluation)]:
        (out/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Wrote 3 authored scenarios, 30 raw records, 30 nodes, 6 evaluation queries.")


if __name__ == "__main__":
    main()
