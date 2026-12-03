"""Evaluator-only metrics. Gold labels must never be passed to retrieval."""


def evidence_metrics(result, gold):
    # The prototype serializes complete source records. source_ids refer to
    # sources actually packed, not every source touched during retrieval.
    supplied = set(result["source_ids"])
    sufficient_sets = [set(group) for group in gold.get("evidence_sets", []) if group]
    if sufficient_sets:
        recall = max(len(supplied & group) / len(group) for group in sufficient_sets)
        complete = int(any(group <= supplied for group in sufficient_sets))
    else:
        recall = complete = None
    # Absence of exhaustive negative labels is unknown, not zero noise.
    negatives = gold.get("irrelevant_source_ids")
    distractors = set(negatives) if negatives is not None else None
    return {
        "evidence_recall": recall,
        "all_evidence_success": complete,
        "irrelevant_evidence_fraction": len(supplied & distractors) / len(supplied) if supplied and distractors is not None else None,
        "context_bytes": result["budget_used"],
        "selected_count": len(result["selected_ids"]),
    }


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(rows):
    report = {}
    for mode in sorted({r["mode"] for r in rows}):
        mode_rows = [r for r in rows if r["mode"] == mode]
        groups = {}
        for namespace in sorted({r["namespace_id"] for r in mode_rows}):
            group = [r for r in mode_rows if r["namespace_id"] == namespace]
            groups[namespace] = {key: mean(r["metrics"][key] for r in group)
                                 for key in group[0]["metrics"]}
        report[mode] = {
            "query_count": len(mode_rows),
            "scenario_count": len(groups),
            "by_scenario": groups,
            "macro": {key: mean(g[key] for g in groups.values()) for key in next(iter(groups.values()))},
        }
    return report
