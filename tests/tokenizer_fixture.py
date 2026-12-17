"""Test token budgets offline without fetching any model files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from associative_memory import budget


def use_test_tokenizer(case):
    """Keep the local integration test when the experiment tokenizer is installed."""
    if budget.TOKENIZER_PATH.is_file():
        return
    directory = Path(case.enterContext(TemporaryDirectory()))
    path = directory / "tokenizer.json"
    tok = Tokenizer(WordLevel({"[UNK]": 0, "batch": 1, "2": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))
    case.enterContext(patch.object(budget, "TOKENIZER_PATH", path))
    case.addCleanup(budget._tokenizer.cache_clear)
