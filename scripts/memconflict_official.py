"""Run MemConflict with its pinned upstream driver, answer prompt and evaluator."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import sha256
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch
from urllib.request import urlopen


REVISION = "ec51d5d36e87f7665d1337f3a88cbde95fc2a964"
DATA_SHA = "8ef9ec8589eccb86f63ab3a819a9180217405351a8d5846866721ea74babe092"
FILES = {
    "eval_a_mem.py": "4bff3bd912a88f430a529971117e1c24332862ae027c74a702e8d18501d001dd",
    "eval_scoring.py": "dea71ccb9058a5652ccf267143630851c7deffefeee5dde4c3b86386875d63f2",
    "llm_request.py": "01142a2b9d40c5456ac0e883324b7e6dc77872af0ea6b9d767d0689ae30eaca3",
}
DEFAULT_SOURCE = Path(".local/memconflict-official") / REVISION
DEFAULT_DATA = Path(".local/datasets/memconflict/Step4_4.jsonl")
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def fetch(source, data_path):
    downloads = [(source / name, f"Evaluation/{name}", expected) for name, expected in FILES.items()]
    downloads.append((data_path, "Data/Step4_4.jsonl", DATA_SHA))
    for path, remote, expected in downloads:
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Existing file differs from the pinned revision: {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/TaoZhen1110/MemConflict/{REVISION}/{remote}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Upstream digest mismatch for {remote}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)


def upstream(source, module):
    for name, expected in FILES.items():
        if not (source / name).is_file() or digest(source / name) != expected:
            raise ValueError(f"Missing or unexpected {name} in {source}. Run the fetch command.")
    sys.path.insert(0, str(source.resolve()))
    try:
        imported = importlib.import_module(module)
        for name in (module, "llm_request"):
            loaded = sys.modules.get(name)
            if loaded and Path(loaded.__file__).resolve() != (source / f"{name}.py").resolve():
                raise RuntimeError(f"Unpinned {name} module already loaded")
        return imported
    finally:
        sys.path.pop(0)


def cohort_keys(path):
    if path is None:
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))["case_keys"]
    keys = {tuple(key) for key in rows}
    if not keys or len(keys) != len(rows) or any(len(key) != 3 for key in keys):
        raise ValueError("Expected unique (persona index, session ID, question ID) keys")
    return keys


def profiles(data, keys):
    if digest(data) != DATA_SHA:
        raise ValueError("Expected the pinned public MemConflict corpus")
    matched = set()
    output = []
    with data.open(encoding="utf-8") as reader:
        for index, line in enumerate(reader):
            profile = json.loads(line)
            chain = profile["Full_Session_Chain"]
            last = -1
            for position, session in enumerate(chain):
                selected = []
                for question in session.get("Session_Questions", []):
                    key = index, session["Session_ID"], question["question_id"]
                    if keys is None or key in keys:
                        if key in matched:
                            raise ValueError(f"Duplicate corpus question {key}")
                        matched.add(key)
                        selected.append(question)
                session["Session_Questions"] = selected
                if keys is not None:
                    session["Session_Question_Count"] = len(selected)
                if selected:
                    last = position
            if last >= 0:
                if keys is not None:
                    profile["Full_Session_Chain"] = chain[:last + 1]
                output.append((index, profile))
    if keys is not None and matched != keys:
        raise ValueError(f"Cohort keys absent from the corpus: {keys - matched}")
    return output


class PredecessorMemory:
    """Our earlier-session retrieval policy, returning ranked notes to the official driver."""

    def __init__(self, encoder, sessions):
        self.encoder = encoder
        self.sessions = iter(sessions)
        self.notes = []
        self.vectors = None

    def add_note(self, content, time=None):
        self.notes.append(dict(content=content, timestamp=time, session=next(self.sessions)))
        return str(len(self.notes))

    def search_agentic(self, query, k):
        import numpy as np
        from scripts.live_memconflict_predecessor_trial import previous_hit

        if not self.notes:
            return []
        offset = 0 if self.vectors is None else len(self.vectors)
        if offset < len(self.notes):
            new = self.encoder.encode_many(["\n" + row["content"] for row in self.notes[offset:]])
            self.vectors = new if offset == 0 else np.concatenate((self.vectors, new))
        scores = self.vectors @ self.encoder.encode(query)
        ranked = sorted((i for i, value in enumerate(scores) if value > 0),
                        key=lambda i: (scores[i], i), reverse=True)
        if ranked:
            anchor = ranked[0]
            earlier = previous_hit(anchor, self.notes, scores, self.vectors[:anchor] @ self.vectors[anchor])
            if earlier is not None:
                ranked = [anchor, earlier] + [i for i in ranked[1:] if i != earlier]
        return [dict(self.notes[i], score=float(scores[i])) for i in ranked[:k]]


def project_encoder(args):
    if args.encoder:
        from scripts.confirmed_history_trial import get_encoder
        return get_encoder(args.encoder)
    from sentence_transformers import SentenceTransformer
    revision = EMBEDDING_REVISION if args.embedding_model == EMBEDDING_MODEL else None
    model = SentenceTransformer(args.embedding_model, revision=revision)

    class Encoder:
        def encode_many(self, texts):
            return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

        def encode(self, text):
            instruction = "Instruct: Given a question, retrieve passages that contain evidence to answer it.\nQuery: "
            return self.encode_many([instruction + text])[0]

    return Encoder()


def generate(args, manifest):
    driver = upstream(args.upstream, "eval_a_mem")
    if driver.llm_request is None:
        raise RuntimeError("Install openai, python-dotenv and tenacity for the official answer client")
    if not os.getenv("OPENAI_MODEL"):
        raise RuntimeError("Set OPENAI_MODEL for the official answer client")
    keys = cohort_keys(args.cohort)
    selected = profiles(args.data, keys)
    granularity = driver.Build_A_Mem_Note_Granularity()
    if args.system == "predecessor":
        encoder = project_encoder(args)
    manifest.update(system=args.system, data_sha256=DATA_SHA, cohort_sha256=digest(args.cohort) if keys else None,
                    corpus_scope="explicit subset" if keys else "full expanded public release",
                    note_granularity=granularity, answer_top_k=3, stored_top_k=5,
                    answer_prompt=driver.A_MEM_ANSWER_SYSTEM_PROMPT, answer_model=os.getenv("OPENAI_MODEL"),
                    max_tokens=os.getenv("OPENAI_MAX_TOKENS"), temperature=os.getenv("OPENAI_TEMPERATURE"),
                    amem_writer=os.getenv("A_MEM_LLM_MODEL", "gpt-4o-mini") if args.system == "amem" else None,
                    encoder_script_sha256=digest(args.encoder) if args.encoder else None,
                    embedding_revision=EMBEDDING_REVISION if args.system == "predecessor" and
                    not args.encoder and args.embedding_model == EMBEDDING_MODEL else None,
                    embedding_model=(args.embedding_model if not args.encoder else "external encoder")
                    if args.system == "predecessor" else os.getenv("A_MEM_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    if args.system == "amem":
        manifest["amem_packages"] = {name: importlib.metadata.version(name)
                                     for name in importlib.metadata.packages_distributions().get("agentic_memory", [])}
    write_json(args.out / "protocol.json", manifest)
    total = 0
    expected_total = sum(len(s["Session_Questions"]) for _, p in selected for s in p["Full_Session_Chain"])
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for index, profile in selected:
            factory = nullcontext()
            if args.system == "predecessor":
                sessions = [s["Session_ID"] for s in profile["Full_Session_Chain"]
                            for _ in driver.Build_A_Mem_Session_Notes(
                                s, driver.Build_Session_Dialogue_List(s.get("Session_Dialogue", {})), granularity)]
                memory = PredecessorMemory(encoder, sessions)
                factory = patch.object(driver, "Setup_A_Mem_System", return_value=memory)
            with factory:
                chain, n, answered_sessions, cost, user, runtime, usage = driver.Generate_Single_Persona_A_Mem_Eval(
                    profile, driver.A_MEM_ANSWER_SYSTEM_PROMPT, 3, "v1", True)
            item = driver.Build_Compact_A_Mem_Result_Item(profile, chain, n, answered_sessions,
                                                          cost, user, 3, runtime, usage)
            item["Memory_System"] = args.system
            item["Persona_Index"] = index
            if args.system == "predecessor":
                item["Predecessor_Runtime_Summary"] = item.pop("A_Mem_Runtime_Summary")
                item["Predecessor_User_ID"] = item.pop("A_Mem_User_ID")
                usage["Stage_Name"] = "predecessor_answer_generation"
            for session in item["Full_Session_Chain"]:
                session["Session_Memory_Metadata"]["Memory_System"] = args.system
                for question in session["Session_Questions"]:
                    question["Memory_System"] = args.system
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
            output.flush()
            total += n
    if total != expected_total:
        raise ValueError(f"Answered {total} of {expected_total} questions")
    return dict(personas=len(selected), answers=total)


def export_archive(args, manifest):
    archive = json.loads(args.archive.read_text(encoding="utf-8"))
    rows = {}
    keys = cohort_keys(args.cohort)
    for row in archive["rows"]:
        key = row["persona"], row["session"], row["id"]
        if keys is not None and key not in keys:
            continue
        if args.arm and (row["retrieval"], row["reader"], str(row["cap"])) != tuple(args.arm):
            continue
        if key in rows:
            raise ValueError("Archive has multiple arms per question; export one paired reader run at a time")
        rows[key] = row
    if not rows or (keys is not None and keys != rows.keys()):
        raise ValueError("Archive does not cover the selected questions for this arm")
    selected = profiles(args.data, set(rows))
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as output:
        for index, profile in selected:
            chain = []
            for session in profile["Full_Session_Chain"]:
                questions = []
                for gold in session["Session_Questions"]:
                    row = rows[index, session["Session_ID"], gold["question_id"]]
                    if (row["question"], row["reference"], row["kind"]) != (
                            gold["question"], gold["answer"], gold["conflict_type"]):
                        raise ValueError("Archive differs from corpus gold")
                    answer = row if args.answer == "current" else row["reference_4b"]
                    questions.append(dict(gold, Model_Answer=answer["answer"]))
                if questions:
                    chain.append(dict(Session_ID=session["Session_ID"], Session_Questions=questions))
            record = dict(ID=profile["ID"], Persona_Index=index, Full_Session_Chain=chain,
                          Evaluation_Scope="archived_answer_only")
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest.update(archive_sha256=digest(args.archive), data_sha256=DATA_SHA, answer_field=args.answer,
                    archived_arm=args.arm, cohort_sha256=digest(args.cohort) if keys else None,
                    scope="Historical answers with unavailable retrieval ranking")
    return dict(personas=len(selected), answers=len(rows))


def score(args, manifest):
    scorer = upstream(args.upstream, "eval_scoring")
    source_protocol = args.predictions.parent / "protocol.json"
    if source_protocol.is_file():
        source = json.loads(source_protocol.read_text(encoding="utf-8"))
        if source.get("command") in ("generate", "export-archive") and (
                source.get("status") != "completed" or source.get("predictions_sha256") != digest(args.predictions)):
            raise ValueError("The prediction run is incomplete or its output changed")
    if not args.rules_only:
        if scorer.project_llm_request is None or not os.getenv("OPENAI_MODEL"):
            raise RuntimeError("Configure the upstream judge client and OPENAI_MODEL for LLM judging")
        importlib.import_module("llm_request")._get_client()
    manifest.update(predictions_sha256=digest(args.predictions), rules_only=args.rules_only,
                    judge_model=None if args.rules_only else os.getenv("OPENAI_MODEL"))
    write_json(args.out / "protocol.json", manifest)
    counts, values = Counter(), defaultdict(list)
    costs = Counter()
    unpriced = 0
    seen = set()
    ranked_questions = []
    with args.predictions.open(encoding="utf-8") as inputs, (args.out / "judgments.jsonl").open("x", encoding="utf-8") as output:
        for line in inputs:
            profile = json.loads(line)
            historical = profile.get("Evaluation_Scope") == "archived_answer_only"
            for session in profile["Full_Session_Chain"]:
                for q in session["Session_Questions"]:
                    key = profile["ID"], session["Session_ID"], q["question_id"]
                    if key in seen or "Model_Answer" not in q:
                        raise ValueError(f"Duplicate question or missing prediction field: {key}")
                    seen.add(key)
                    if not historical and not isinstance(q.get("Retrieved_Memories"), list):
                        raise ValueError(f"Missing ranked retrieval trace: {key}")
                    verdict, cost = scorer.Evaluate_Single_Question(q, ["Model_Answer"], not args.rules_only,
                                                                  scorer.MAX_WHITE_BOX_TOP_K)
                    kind = q["conflict_type"]
                    bb = {k: verdict["Metrics"][k] for k in scorer.METRIC_SCHEMAS[kind]["black_box_metrics"]}
                    method = verdict["Judge_Method"]
                    aa = bb[f"{kind.split('_')[0]}_answer_accuracy"]
                    values[kind].append(aa)
                    counts[method] += 1
                    for k in ("input_tokens", "output_tokens", "total_cost_usd"):
                        costs[k] += cost.get(k, 0) or 0
                    if method == "llm_judge" and not cost.get("pricing_available"):
                        unpriced += 1
                    ranks = None
                    if not historical:
                        support = scorer.WHITE_BOX_METRIC_CONFIGS[kind]["support_rank_field"]
                        rank = verdict.get("White_Box_Metadata", {}).get(support, 0)
                        ranks = scorer.build_white_box_result_by_k(kind, rank, method)
                        ranked_questions.append(dict(conflict_type=kind, Evaluation_Result={"White_Box_By_K": ranks}))
                    result = dict(key=key, conflict_type=kind, answer=q["Model_Answer"], method=method,
                                  black_box=bb, white_box_by_k=ranks, reasoning=verdict["Reasoning"],
                                  error_tags=verdict.get("Error_Tags", []), cost=cost)
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output.flush()
    if not seen:
        raise ValueError("No questions found")
    by_kind = {k: mean(scores) for k, scores in values.items()}
    all_llm = counts["llm_judge"] == len(seen)
    if args.rules_only:
        status = "offline_rule_diagnostic"
    elif all_llm:
        status = "llm_judged_pending_human_review"
    else:
        status = "incomplete_llm_judging"
    return dict(evaluation_status=status, questions=len(seen), judge_methods=dict(counts),
                question_counts={k: len(v) for k, v in values.items()},
                answer_accuracy_by_kind=by_kind,
                macro_AA=mean(by_kind.values()) if set(values) == set(scorer.METRIC_SCHEMAS) else None,
                ranked_questions=len(ranked_questions),
                white_box_by_k=scorer.build_white_box_summary_by_k(ranked_questions) if ranked_questions else None,
                all_llm_judged=all_llm, human_verified=False,
                usage=dict(costs, unpriced_judgments=unpriced))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_SOURCE,
                        help="Directory containing the pinned Evaluation/*.py files")
    commands = parser.add_subparsers(dest="command", required=True)
    sources = commands.add_parser("fetch", help="Download and verify the pinned data, driver and scorer")
    sources.add_argument("--data", type=Path, default=DEFAULT_DATA)
    gen = commands.add_parser("generate")
    gen.add_argument("--system", choices=["amem", "predecessor"], required=True)
    gen.add_argument("--cohort", type=Path, help="Optional protocol JSON containing case_keys")
    gen.add_argument("--encoder", type=Path, help="Optional project DCU encoder implementation")
    gen.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    archive = commands.add_parser("export-archive")
    archive.add_argument("--archive", type=Path, required=True)
    archive.add_argument("--answer", choices=["current", "reference_4b"], required=True)
    archive.add_argument("--cohort", type=Path)
    archive.add_argument("--arm", nargs=3, metavar=("RETRIEVAL", "READER", "CAP"),
                         help="Select one arm of a multi-configuration archive")
    grade = commands.add_parser("score")
    grade.add_argument("--predictions", type=Path, required=True)
    grade.add_argument("--rules-only", action="store_true", help="Upstream offline fallback diagnostic")
    for cmd in (gen, archive, grade):
        cmd.add_argument("--out", type=Path, required=True)
    for cmd in (gen, archive):
        cmd.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.upstream, args.data)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    manifest = dict(started_at=datetime.now(timezone.utc).isoformat(), revision=REVISION, upstream_files=FILES,
                    runner_sha256=digest(Path(__file__)), command=args.command, status="running")
    write_json(args.out / "protocol.json", manifest)
    try:
        summary = {"generate": generate, "export-archive": export_archive, "score": score}[args.command](args, manifest)
        if args.command in ("generate", "export-archive"):
            manifest["predictions_sha256"] = digest(args.out / "predictions.jsonl")
        write_json(args.out / "summary.json", summary)
        manifest["status"] = "completed"
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        manifest["seconds"] = perf_counter() - start
        write_json(args.out / "protocol.json", manifest)


if __name__ == "__main__":
    main()
