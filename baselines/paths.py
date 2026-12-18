"""Path remapping for checkpoints saved under a different project location.

Adapters record their base model as an absolute path (e.g. a fine-tuned model in
<old project root>/checkpoints/...). When the project is moved or renamed, that
path no longer exists. remap_path() maps such a path onto this project's
checkpoints/ directory when the original is missing. Extra old roots can be given
in the environment variable REMAP_OLD_ROOTS (os.pathsep-separated). Hub ids and
paths that exist are returned unchanged.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _as(p, s):
    return type(p)(s) if isinstance(p, Path) else s


def remap_path(p):
    if p is None:
        return p
    s = str(p)
    if os.path.exists(s):
        return p
    for old in filter(None, os.environ.get("REMAP_OLD_ROOTS", "").split(os.pathsep)):
        old = old.rstrip("/")
        if s == old or s.startswith(old + "/"):
            new = str(PROJECT_ROOT) + s[len(old):]
            if os.path.exists(new):
                return _as(p, new)
    i = s.rfind("/checkpoints/")
    if os.path.isabs(s) and i >= 0:
        new = str(PROJECT_ROOT) + s[i:]
        if os.path.exists(new):
            return _as(p, new)
    return p
