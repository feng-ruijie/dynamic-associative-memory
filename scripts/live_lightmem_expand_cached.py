"""Rebuild causal Qdrant prefixes from frozen LightMem facts and saved vectors."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import pickle
import re
import sqlite3
import sys
from time import perf_counter
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def key(q):
    return q["persona"], q["Session_ID"], q["question_id"]


def fact_sequence(base, people, locks):
    """Recover original extraction order; preserve even duplicate facts."""
    ends = sorted((p["topic_end"], p["persona"]) for p in people)
    by_person = defaultdict(list)
    observed_topics = set()
    for path in sorted((base/"validated-writes").glob("*.json")):
        assert digest(path) == locks["writes"][path.name]
        r = read(path)
        sources, topics = {}, []
        for line in r["input"].splitlines():
            group = re.fullmatch(r"--- Topic (\d+) ---", line)
            if group:
                topics.append(int(group[1]))
            message = re.match(r"^\[([^,]+), [^\]]+\] (\d+)\.user:", line)
            if message:
                sources[int(message[2])] = (message[1], topics[-1])
        assert topics and not observed_topics.intersection(topics)
        observed_topics.update(topics)
        person = next(i for end,i in ends if topics[0] < end)
        assert next(i for end,i in ends if topics[-1] < end) == person
        text = r["output"].strip()
        if text.startswith("```"):
            text = text.split("\n",1)[1].rsplit("```",1)[0]
        obj = json.loads(text)
        facts = obj["data"] if isinstance(obj,dict) else obj
        by_person[person].append((min(topics), [(a["fact"],*sources[a["source_id"]]) for a in facts]))
    assert len(locks["writes"]) == len(list((base/"validated-writes").glob("*.json"))) == 996
    assert observed_topics == set(range(ends[-1][0]))
    return {p:[fact for _,chunk in sorted(chunks) for fact in chunk] for p,chunks in by_person.items()}


def cached_points(index, expected, sha):
    # This SQLite file must be byte-identical to the verified 32-question archive.
    assert digest(index) == sha
    db = sqlite3.connect(index.resolve().as_uri()+"?mode=ro", uri=True)
    groups = defaultdict(list)
    try:
        for blob, in db.execute("select point from points"):
            point = pickle.loads(blob)
            data = point.payload
            groups[(data["memory"], data["time_stamp"], data["topic_id"])].append(point)
    finally:
        db.close()
    assert Counter({k:len(v) for k,v in groups.items()}) == Counter(expected), "Cached facts changed after writing"
    return [groups[f].pop() for f in expected]


def run(reader, out, start):
    import transformers
    from transformers import tokenization_utils, tokenization_utils_fast
    tokenization_utils.PreTrainedTokenizer = transformers.PreTrainedTokenizer
    tokenization_utils_fast.PreTrainedTokenizerFast = transformers.PreTrainedTokenizerFast
    sys.path.insert(0,str(Path(".local/baselines/lightmem-upstream/src").resolve()))
    from lightmem.memory.lightmem import LightMemory
    from lightmem.factory.text_embedder.huggingface import TextEmbedderHuggingface
    from lightmem.factory.retriever.embeddingretriever.qdrant import Qdrant
    from lightmem.configs.retriever.embeddingretriever.qdrant import QdrantConfig
    from scripts.live_automatic_links_trial import writer_input_size

    base = Path("runs/scnet-lightmem-4b-full32-16000")
    plan = read(out/"cohort.json")
    locks = read(out/"cache-lock.json")
    for name,h in locks["files"].items():
        assert digest(Path(name))==h, f"Input changed: {name}"
    prior_plan = read(base/"protocol.json")
    old_keys = set(map(tuple,prior_plan["case_keys"]))
    all_keys = set(map(tuple,plan["case_keys"]))
    additions = set(map(tuple,plan["additional_case_keys"]))
    assert len(all_keys)==120 and len(old_keys)==32 and old_keys.isdisjoint(additions) and all_keys==old_keys|additions
    prior=read(base/"predictions.json")
    old={key(q):q for person in prior for q in person["questions"]}
    assert old_keys==old.keys()
    original=load_source("prior_full32",base/"sources/full.py")
    official=load_source("official_interface",base/"sources/memconflict_official.py")
    driver=official.upstream(base/"sources/upstream","eval_a_mem")
    docs=Path(".local/datasets/memconflict/Step4_4.jsonl")
    assert digest(docs)==plan["dataset_sha256"]
    corpus=[json.loads(x) for x in docs.read_bytes().splitlines()]
    # Original receipt types also verify that offline updates generated no new
    # facts and no deletion decisions during these eight histories.
    allowed={driver.A_MEM_ANSWER_SYSTEM_PROMPT, official.upstream(base/"sources/upstream","eval_scoring").LLM_JUDGE_SYSTEM_PROMPT}
    archive=base/"receipts"
    for path in archive.glob("*.json"):
        q=read(path)["request"]
        assert q["limit"]==16000 or q["prompt"] in allowed, "Unexpected original model call"
    ordered = fact_sequence(base, prior, locks)
    embed = TextEmbedderHuggingface(SimpleNamespace(huggingface_base_url=None,model=".local/scnet_models/all-MiniLM-L6-v2",
        model_kwargs=dict(device="cpu",local_files_only=True),embedding_dims=384))
    protocol=dict(cohort_sha256=digest(out/"cohort.json"),cache_lock_sha256=digest(out/"cache-lock.json"),
        original_protocol_sha256=digest(base/"protocol.json"),source_sha256=digest(out/"expand.py"),
        public_cohort="expanded eight-history 120",answer_model=prior_plan["model"],model_revision=prior_plan["model_revision"],
        writer_calls=0,new_fact_embeddings=0,query_embedding_model="all-MiniLM-L6-v2",
        answer_top_k=3,stored_top_k=5,answer_cap=4096,greedy=True,thinking=False,
        generation_eos_ids=reader.model.generation_config.eos_token_id,reference_questions=32,new_questions=88,
        snapshot_rule="Append only exact cached vectors/IDs for facts generated within each completed session, in original topic order. No later session is available to retrieval.")
    save(out/"protocol.json",protocol)
    selected=[]
    replay=[]
    for person in prior:
        index=person["persona"]; end=plan["history_last_sessions"][str(index)]
        gold=corpus[index]
        assert person["ID"]==gold["ID"]
        sessions=sorted([s for s in gold["Full_Session_Chain"] if s["Session_ID"]<=end],key=lambda s:s["Session_ID"])
        dates=[s["Date"][:10] for s in sessions]
        assert dates==sorted(set(dates)), "Session dates do not identify unique causal boundaries"
        point_file=Path(person["index_path"])/"collection/nonchange/storage.sqlite"
        points=cached_points(point_file,ordered[index],locks["indexes"][str(index)])
        per_date=defaultdict(list)
        for pt in points:
            date=pt.payload["time_stamp"][:10]
            assert date in dates
            per_date[date].append(pt)
        mem=LightMemory.__new__(LightMemory)
        mem.config=SimpleNamespace(index_strategy="embedding")
        mem.logger=logging.getLogger("expand_lightmem")
        mem.text_embedder=embed
        mem.embedding_retriever=Qdrant(QdrantConfig(collection_name="nonchange",path=":memory:",embedding_model_dims=384,on_disk=False))
        added=0
        for s in sessions:
            today=per_date[s["Date"][:10]]
            if today:
                mem.embedding_retriever.insert(vectors=[v.vector for v in today],ids=[v.id for v in today],
                    payloads=[{"memory":v.payload["memory"],"time_stamp":v.payload["time_stamp"]} for v in today])
                added+=len(today)
            for question in s.get("Session_Questions",[]):
                k=index,s["Session_ID"],question["question_id"]
                if k not in all_keys:continue
                evidence=original.ranked_evidence(mem,question["question"])
                assert all(v["timestamp"][:10]<=s["Date"][:10] for v in evidence)
                if k in old:
                    before=old[k]
                    assert (before["question"],before["answer"],before["conflict_type"]) == (question["question"],question["answer"],question["conflict_type"])
                    previous=before["Retrieved_Memories"]
                    same=[(a["memory"],a["timestamp"]) for a in evidence]==[(a["memory"],a["timestamp"]) for a in previous]
                    replay.append(dict(key=k,exact_ranked_contents=same,
                        same_ids=[v["id"] for v in evidence]==[v["id"] for v in previous],
                        original=previous,replayed=evidence))
                selected.append(dict(persona=index,ID=person["ID"],Session_ID=s["Session_ID"],question_id=k[2],
                    question=question["question"],answer=question["answer"],conflict_type=question["conflict_type"],
                    Actual_Top_K=3,Retrieved_Memories=evidence,visible_index_entries=added))
        assert added==person["indexed_entries"]
        mem.embedding_retriever.client.close()
        print("PREFIX_VERIFIED",index,added,len(selected),flush=True)
    save(out/"replay-check.json",replay)
    save(out/"retrieval.json",selected)
    assert len(replay)==32 and all(r["exact_ranked_contents"] for r in replay), "Original ranked evidence differs; see replay-check.json"
    assert {key(x) for x in selected}==all_keys

    def answer(system_prompt,user_prompt,**kwargs):
        value=reader.generate(system_prompt,user_prompt,protocol["answer_cap"])
        n=writer_input_size(reader.tokenizer,system_prompt,user_prompt)
        m=len(reader.tokenizer(value,add_special_tokens=False).input_ids)
        return value,dict(input_tokens=n,output_tokens=m,total_tokens=n+m,total_cost_usd=0)

    driver.llm_request=answer
    for pos,q in enumerate(selected,1):
        k=key(q)
        if k in old:
            # Preserve original scores/metadata to make judge-request digests identical.
            q.update(Retrieved_Memories=old[k]["Retrieved_Memories"],Model_Answer=old[k]["Model_Answer"],
                     answer_usage=old[k]["answer_usage"],answer_reused=True)
        else:
            context=driver.Build_Retrieved_Memory_Context(q["Retrieved_Memories"][:3],str(q["ID"]))
            text,usage,ms=driver.Generate_Answer_With_Retrieved_Memory(driver.A_MEM_ANSWER_SYSTEM_PROMPT,context,q["question"])
            assert text.strip()
            q.update(Model_Answer=text,answer_usage=usage,answer_ms=ms,answer_reused=False)
        save(out/"partial-answers.json",selected[:pos])
        if pos%10==0:print("ANSWERED",pos,flush=True)
    documents=[]
    for person in prior:
        sessions=defaultdict(list)
        for q in selected:
            if q["persona"]==person["persona"]: sessions[q["Session_ID"]].append(q)
        documents.append(dict(ID=person["ID"],Persona_Index=person["persona"],Memory_System="lightmem",
            Full_Session_Chain=[dict(Session_ID=sid,Session_Questions=qs) for sid,qs in sorted(sessions.items())]))
    dest=out/"predictions.jsonl"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(doc,ensure_ascii=False)+"\n" for doc in documents))
    tmp.replace(dest)
    save(out/"answer-summary.json",dict(questions=120,reused_answers=32,new_answers=88,writer_calls=0,
        reused_facts=sum(map(len,ordered.values())),original_ranking_checks=len(replay),
        answer_wall_seconds=perf_counter()-start,predictions_sha256=digest(dest),
        completed_at=datetime.now(timezone.utc).isoformat()))
    print("ALL_ANSWERS_READY",flush=True)
