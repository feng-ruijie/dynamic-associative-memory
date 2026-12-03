"""Deterministic offline lexical vectors, not a pretrained semantic model."""
from collections import Counter
import math
import re
import numpy as np


def features(text):
    text = text.casefold()
    parts = re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]", text)
    out = list(parts)
    for block in re.findall(r"[\u3400-\u9fff]+", text):
        out.extend(block[i:i + 2] for i in range(len(block) - 1))
    return out


def representation(node):
    return "\n".join([node["content"], node.get("context", ""),
                       " ".join(node.get("keywords", [])),
                       " ".join(node.get("entity_keys", []))])


class LexicalEncoder:
    model_id = "local-char-word-tfidf-v1"

    def __init__(self, texts):
        documents = [set(features(text)) for text in texts]
        frequencies = Counter(term for terms in documents for term in terms)
        self.vocabulary = {word: i for i, word in enumerate(sorted(frequencies))}
        self.idf = np.array([math.log((1 + len(documents)) / (1 + frequencies[word])) + 1
                             for word in self.vocabulary], dtype=np.float64)

    def encode(self, text):
        vector = np.zeros(len(self.vocabulary), dtype=np.float64)
        for word, count in Counter(features(text)).items():
            index = self.vocabulary.get(word)
            if index is not None:
                vector[index] = (1 + math.log(count)) * self.idf[index]
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encode_many(self, texts):
        vectors = [self.encode(text) for text in texts]
        return np.stack(vectors) if vectors else np.empty((0, len(self.vocabulary)))
