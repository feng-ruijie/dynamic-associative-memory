"""Use the same sources in the working tree and the self-contained wheel."""
from importlib.util import find_spec

if find_spec(__package__ + ".associative_memory"):
    from .associative_memory import v1 as core
    from .associative_memory.directive_ledger import edit_code
    from .associative_memory.v1.intent import normalized
    from .associative_memory.v1.request import recognize, overrides
else:
    from associative_memory import v1 as core
    from associative_memory.directive_ledger import edit_code
    from associative_memory.v1.intent import normalized
    from associative_memory.v1.request import recognize, overrides
