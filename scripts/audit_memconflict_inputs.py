"""Verify the saved 32 reader inputs against the released corpus and prior 4B run."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


def case_key(row):
    return row["persona"], row["session"], row["id"]


def inspect(args):
    release = args.data.read_bytes().splitlines()
    initial = args.initial_data.read_bytes().splitlines()
    current = json.loads(args.reader_27b.read_bytes())
    reference = json.loads(args.reader_4b.read_bytes())
    lookup = {(case_key(row), row["retrieval"]): row for row in reference["rows"]
              if row["reader"] == "backward" and row["cap"] == 600}
    questions, messages, boundaries = {}, {}, {}
    for person, line in enumerate(release):
        sequence = 0
        for session in sorted(json.loads(line)["Full_Session_Chain"], key=lambda s: s["Session_ID"]):
            sid = session["Session_ID"]
            dialogue = session.get("Session_Dialogue") or {}
            for name in sorted(dialogue, key=lambda k: int(k.rsplit("_", 1)[-1])):
                for position, message in enumerate(dialogue[name]):
                    content = message.get("content")
                    if message.get("role") == "user" and isinstance(content, str) and content.strip():
                        sequence += 1
                        messages[person, f"{sid}/{name}/{position}"] = (sequence, content)
            boundaries[person, sid] = sequence
            for question in session.get("Session_Questions", []):
                key = person, sid, question["question_id"]
                if key in questions:
                    raise ValueError(f"Duplicate dataset key {key}")
                questions[key] = question

    rows = []
    for row in current["rows"]:
        key = case_key(row)
        question = questions[key]
        old = lookup[key, "predecessor"]
        control = lookup[key, "history"]
        if (row["question"], row["reference"], row["kind"]) != (
            question["question"], question["answer"], question["conflict_type"]
        ):
            raise ValueError(f"Question or label mismatch at {key}")
        digest = sha256(row["message"].encode()).hexdigest()
        if (digest != old["request_sha256"] or digest != row["request_sha256"]
                or row["reference_4b"]["answer"] != old["answer"] or row["sources"] != old["sources"]
                or row["boundary"] != boundaries[key[:2]] or row["input_tokens"] != old["input_tokens"]):
            raise ValueError(f"Paired input mismatch at {key}")
        evidence = [messages[row["persona"], source] for source in row["sources"]]
        if any(seq > row["boundary"] or text not in row["message"] for seq, text in evidence):
            raise ValueError(f"Evidence mismatch at {key}")
        if any(a[0] >= b[0] for a, b in zip(evidence, evidence[1:])):
            raise ValueError(f"Evidence ordering changed at {key}")
        rows.append(dict(key=key, kind=row["kind"], prompt_sha256=digest, boundary=row["boundary"],
                         sources=row["sources"], source_sequences=[seq for seq, _ in evidence],
                         input_tokens=row["input_tokens"],
                         earlier_hit_changed_prompt=digest != control["request_sha256"],
                         earlier_hit_changed_4b_answer=old["answer"] != control["answer"]))
    if len(rows) != 32 or len({tuple(row["key"]) for row in rows}) != len(rows):
        raise ValueError("Expected 32 uniquely identified answers")
    sources = [args.data, args.initial_data, args.reader_4b, args.reader_27b]
    return dict(
        recorded_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        status="completed offline audit of saved inputs",
        sha256={p.as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources},
        initial_users=len(initial), initial_rows_found_at=[release.index(line) for line in initial],
        initial_questions=sum(len(s.get("Session_Questions", [])) for line in initial
                              for s in json.loads(line)["Full_Session_Chain"]),
        release_users=len(release), unique_persona_and_qid=len({(p, q) for p, s, q in questions}),
        release_questions_by_kind=dict(Counter(q["conflict_type"] for q in questions.values())),
        cases=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "initial-data", "reader-4b", "reader-27b", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    result = inspect(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verified {len(result['cases'])} paired inputs.")
