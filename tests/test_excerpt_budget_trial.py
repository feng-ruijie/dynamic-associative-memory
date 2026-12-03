import re
from types import SimpleNamespace
import unittest

from associative_memory.excerpt_budget_trial import BODY_TOKENS, best_excerpt


class SpaceTokenizer:
    def encode(self, text, add_special_tokens=False):
        offsets = [match.span() for match in re.finditer(r'\S+',text)]
        return SimpleNamespace(offsets=offsets,ids=list(range(len(offsets))))


class ExcerptTests(unittest.TestCase):
    def test_long_sentence_fallback_keeps_relevant_verbatim_interval(self):
        text = ' '.join(['something']*67+['telescope']+['elsewhere']*71)
        tokenizer = SpaceTokenizer()
        start,end = best_excerpt(text,{'telescope':5},tokenizer)
        self.assertIn('telescope',text[start:end])
        self.assertLessEqual(len(tokenizer.encode(text[start:end]).ids),BODY_TOKENS)
        self.assertGreater(start,0)
        self.assertLess(end,len(text))
