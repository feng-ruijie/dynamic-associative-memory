import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import memconflict_official as protocol


class ExampleEncoder:
    def encode_many(self, texts):
        return np.ones((len(texts), 2))

    def encode(self, query):
        return np.ones(2)


def test_predecessor_returns_ranked_visible_notes():
    memory = protocol.PredecessorMemory(ExampleEncoder(), [1, 2, 2, 2, 2, 2])
    assert memory.search_agentic("query", 5) == []
    for text in ("old", "b", "c", "d", "e", "anchor"):
        memory.add_note(text)
    expected = ["anchor", "old", "e", "d", "c"]
    assert [item["content"] for item in memory.search_agentic("query", 5)] == expected
    assert [item["content"] for item in memory.search_agentic("query", 3)] == expected[:3]


@pytest.mark.skipif(not (protocol.DEFAULT_SOURCE / "eval_a_mem.py").exists(),
                    reason="Fetch pinned upstream sources to run the offline integration test")
@pytest.mark.parametrize("system", ["amem", "predecessor"])
def test_native_generation_and_scoring(tmp_path, monkeypatch, system):
    driver = protocol.upstream(protocol.DEFAULT_SOURCE, "eval_a_mem")
    scorer = protocol.upstream(protocol.DEFAULT_SOURCE, "eval_scoring")
    monkeypatch.setenv("A_MEM_NOTE_GRANULARITY", "user_turn")
    monkeypatch.setenv("OPENAI_MODEL", "offline-test-client")
    prompts = []

    def answer(system_prompt, user_prompt, **kwargs):
        assert system_prompt == driver.A_MEM_ANSWER_SYSTEM_PROMPT
        assert "SECRET_GOLD_LABEL" not in user_prompt
        prompts.append(user_prompt)
        return "test answer", {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}

    monkeypatch.setattr(driver, "llm_request", answer)
    monkeypatch.setattr(protocol, "project_encoder", lambda args: ExampleEncoder())
    monkeypatch.setattr(driver, "Setup_A_Mem_System", lambda: protocol.PredecessorMemory(
        ExampleEncoder(), [1, 1, 1, 1, 1, 1, 2]))
    sessions = []
    for sid, texts in [(1, list("abcdef")), (2, ["future-note"])]:
        dialogue = {f"dialogue_turn_{i}": [
            {"role": "user", "content": text}, {"role": "assistant", "content": "assistant-only"}
        ] for i, text in enumerate(texts)}
        sessions.append(dict(Session_ID=sid, Date="2026-01-01", Session_Dialogue=dialogue,
                             Session_Questions=[dict(question_id="Q_001", question="Which note?",
                                                     answer="SECRET_GOLD_LABEL", conflict_type="static_conflict")]))
    monkeypatch.setattr(protocol, "profiles", lambda *_: [(0, {"ID": "sample", "Full_Session_Chain": sessions})])
    args = SimpleNamespace(upstream=protocol.DEFAULT_SOURCE, cohort=None, data=None, system=system,
                           encoder=None, embedding_model=protocol.EMBEDDING_MODEL, out=tmp_path)
    assert protocol.generate(args, {})["answers"] == 2
    assert len(prompts) == 2 and "future-note" not in prompts[0] and "future-note" in prompts[1]
    assert all("assistant-only" not in p for p in prompts)

    predictions = tmp_path / "predictions.jsonl"
    result = json.loads(predictions.read_text(encoding="utf-8"))
    for session, prompt in zip(result["Full_Session_Chain"], prompts, strict=True):
        q = session["Session_Questions"][0]
        assert q["Actual_Top_K"] == 3 and len(q["Retrieved_Memories"]) == 5
        shown = driver.Build_Retrieved_Memory_Context(q["Retrieved_Memories"][:3], result.get(
            "Predecessor_User_ID", result.get("A_Mem_User_ID")))
        assert shown in prompt and q["Memory_System"] == system
    original, _ = scorer.Build_Evaluation_Result_For_Persona(result, ["Model_Answer"], False)
    output = tmp_path / "score"
    output.mkdir()
    summary = protocol.score(SimpleNamespace(upstream=args.upstream, predictions=predictions,
                                             rules_only=True, out=output), {})
    assert summary["ranked_questions"] == 2 and summary["judge_methods"] == {"rule_based": 2}
    assert summary["macro_AA"] is None and summary["human_verified"] is False
    rows = [json.loads(line) for line in (output / "judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    for row, session in zip(rows, original["Full_Session_Chain"], strict=True):
        expected = session["Session_Questions"][0]["Evaluation_Result"]
        assert row["black_box"]["static_answer_accuracy"] == expected["Metrics"]["static_answer_accuracy"]
        assert row["white_box_by_k"] == expected["White_Box_By_K"]
