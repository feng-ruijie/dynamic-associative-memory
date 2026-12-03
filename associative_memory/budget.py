"""Exact text token counts using the pinned, locally stored Qwen tokenizer."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

TOKENIZER_PATH = Path(__file__).resolve().parents[1] / '.local/tokenizer/tokenizer.json'


def tokenizer_fingerprint():
    return sha256(TOKENIZER_PATH.read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def _tokenizer(expected_hash):
    from tokenizers import Tokenizer
    if not expected_hash or tokenizer_fingerprint() != expected_hash:
        raise ValueError('Local tokenizer differs from the run configuration')
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def count_tokens(text, expected_hash):
    return len(_tokenizer(expected_hash).encode(text, add_special_tokens=False).ids)
