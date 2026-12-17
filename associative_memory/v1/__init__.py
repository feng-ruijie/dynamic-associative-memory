"""Stable V1 interface for an offline, non-executing agent memory."""

VERSION = "1.0.0"

from .engine import AgentMemory, normalized_plan
from .evidence import Dense, Lexical
from .intent import Intent, instruction, parse_model
from .ranking import POLICIES, Settings
from .request import Request, Proposal

__all__ = ('AgentMemory','Request','Proposal','Intent','Settings','Dense','Lexical',
           'instruction','parse_model','normalized_plan','POLICIES','VERSION')
