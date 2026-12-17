"""Local task-memory façade. No network provider or tool execution is configured."""
from ._core import core
from .boundary import guarded, model_classifier
from .scope import preference_fields, SYSTEM_PROMPT

Intent, Request, Proposal = core.Intent, core.Request, core.Proposal
Dense, Lexical, Settings = core.Dense, core.Lexical, core.Settings
normalized_plan = core.normalized_plan
VERSION = __version__ = core.VERSION


class AgentMemory(core.AgentMemory):
    """V1 plus an offline, conservative text entry point. Pass only trusted client metadata."""

    def compare(self, request, **kwargs):
        q = guarded(Request.from_input(request), self.classifier)
        return super().compare(q, **kwargs)

    def resolve_choice(self, request, *, task, materials=None):
        q = guarded(Request.from_input(request), self.classifier)
        return super().resolve_choice(q, task=task, materials=materials)


__all__ = ["AgentMemory", "Request", "Proposal", "Intent", "Dense", "Lexical",
           "Settings", "model_classifier", "preference_fields", "SYSTEM_PROMPT",
           "normalized_plan", "VERSION"]
