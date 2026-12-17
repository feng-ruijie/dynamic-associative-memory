from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.live_lightmem_nonchange_trial import checked_facts, write_verified_session


def test_distinguish_empty_complete_and_truncated():
    assert checked_facts('{"data":[]}')[-1] == 0
    assert checked_facts('```json\n{"data":[{"fact":"a","source_id":1}]}\n```')[-1] == 1
    truncated = '{"data":[{"source_id":1,"fact":"a"},{"fact":"unfinished'
    with pytest.raises(ValueError):
        checked_facts(truncated)
    assert checked_facts(truncated, recover_truncated=True)[1:] == (True, 1)
    with pytest.raises(ValueError):
        checked_facts('{"data":[{"fact":"", "source_id":true}]}')


def test_conversion_and_index_are_checked():
    memory, upstream = Mock(), Mock()
    entry = SimpleNamespace(id="note", memory="a")
    upstream.convert_extraction_results_to_memory_entries.return_value = [entry]
    reply = dict(cleaned_result=[{"fact":"a","source_id":1}], input_prompt=["source"], output_prompt="reply")
    with pytest.raises(ValueError, match="outside"):
        write_verified_session(memory, upstream, [reply], dict(valid_source_ids=[{0}]))
    memory.offline_update.assert_not_called()
    memory.embedding_retriever.get.return_value = None
    with pytest.raises(ValueError, match="readback"):
        write_verified_session(memory, upstream, [reply], dict(valid_source_ids=[{1}]))
    memory.embedding_retriever.get.return_value = SimpleNamespace(payload={"memory":"a"})
    assert write_verified_session(memory, upstream, [reply], dict(valid_source_ids=[{1}])) == 1
