"""Explanations computed from the learner's own run: `al.explain.<fn>(...)`.

One module per notebook (nb01.py … nb07.py). Every function reads real results
(traces, tables, environments) and says what they show, so the explanation is
correct whatever the live model did.
"""
from .core import plural, say  # noqa: F401
from .nb01 import *  # noqa: F401,F403
from .nb02 import *  # noqa: F401,F403
from .nb03 import *  # noqa: F401,F403
from .nb04 import *  # noqa: F401,F403
from .nb05 import *  # noqa: F401,F403
from .nb06 import *  # noqa: F401,F403
from .nb07 import *  # noqa: F401,F403
