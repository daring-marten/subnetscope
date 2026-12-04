"""Run the SubnetScope test suite with the standard library only.

Usage: python3 run_tests.py   (exit code 0 = all passed)
The same tests also run under pytest if it is available:
    python3 -m pytest tests/ -q
"""

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tests import test_anomalies_chain_cli, test_yuma  # noqa: E402


def main() -> int:
    total = passed = 0
    for mod in (test_yuma, test_anomalies_chain_cli):
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            total += 1
            try:
                getattr(mod, name)()
            except Exception:
                print(f"FAIL {mod.__name__}::{name}")
                traceback.print_exc()
            else:
                passed += 1
                print(f"PASS {mod.__name__}::{name}")
    print(f"\n{passed}/{total} tests passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
