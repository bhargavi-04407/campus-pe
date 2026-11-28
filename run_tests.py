"""Cross-platform test runner (isolates stray global py.py if present on Windows)."""

from __future__ import annotations

import sys


def main() -> int:
    sys.path = [p for p in sys.path if not p.rstrip("\\/").endswith("Python313")]
    import pytest

    return pytest.main(["-v", "tests"])


if __name__ == "__main__":
    raise SystemExit(main())
