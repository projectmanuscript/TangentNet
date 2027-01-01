"""TangentNet."""

import sys as _sys


def _utf8_stdio():
    for s in (_sys.stdout, _sys.stderr):
        enc = (getattr(s, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


_utf8_stdio()
__version__ = "2.0.0"
