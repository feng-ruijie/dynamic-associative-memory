from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Config:
    direct_k: int = 20
    seed_k: int = 5
    semantic_degree_cap: int = 5
    usage_degree_cap: int = 5
    max_selected_nodes: int = 12
    semantic_threshold: float = 0.6
    beta_semantic: float = 0.25
    beta_usage: float = 0.25
    budget_bytes: int = 2000
    retention: float = 0.98
    learning_rate: float = 0.1
    max_weight: float = 1.0
    budget_tokens: int | None = None
    tokenizer_sha256: str = ''
    encoder_id: str = 'local-char-word-tfidf-v1'
    embedding_digest: str = ''
    evidence_layout: str = 'legacy'
    usage_ranking: str = 'edge'
    history_query_k: int = 0
    promotion_slots: int = 0

    def __post_init__(self):
        if self.usage_ranking not in ('edge', 'contextual', 'semantic'):
            raise ValueError('Unknown usage ranking')
        if self.evidence_layout not in ('legacy','compact'):
            raise ValueError('Unknown evidence layout')
        if self.budget_tokens is not None:
            if type(self.budget_tokens) is not int or self.budget_tokens < 1:
                raise ValueError('budget_tokens must be positive')
            if len(self.tokenizer_sha256) != 64 or any(c not in '0123456789abcdef' for c in self.tokenizer_sha256):
                raise ValueError('token budget requires a pinned tokenizer SHA256')
        for key in ("direct_k", "seed_k", "max_selected_nodes", "budget_bytes"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("semantic_degree_cap", "usage_degree_cap", "history_query_k", "promotion_slots"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("semantic_threshold", "beta_semantic", "beta_usage", "retention", "learning_rate", "max_weight"):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f"{key} must be finite")
        if not 0 <= self.semantic_threshold <= 1:
            raise ValueError("semantic_threshold must be in [0, 1]")
        if not 0 < self.retention <= 1 or self.learning_rate <= 0 or self.max_weight <= 0:
            raise ValueError("invalid usage update parameters")
        if min(self.beta_semantic, self.beta_usage) < 0:
            raise ValueError("ranking weights must be nonnegative")

    def to_dict(self):
        data = asdict(self)
        # Preserve persisted run identities created before contextual ranking.
        if self.usage_ranking == 'edge':
            data.pop('usage_ranking')
        for key in ('history_query_k', 'promotion_slots'):
            if data[key] == 0:
                data.pop(key)
        return data
