#!/usr/bin/env python3
"""Run every scientific self-check in this directory.

Usage from the repository root:

    python3 tests/run_checks.py

The same test functions are also discoverable by pytest (``pytest tests``),
but this runner needs no test framework. The checks import the project
modules directly, so install the per-module requirements first (see the
repository README).
"""

import importlib
import sys
import traceback
from pathlib import Path

TEST_MODULES = (
    "test_brownian_msd",
    "test_fj_contact",
    "test_kinetix_kinetics",
    "test_kinetix_motion",
)


def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    failures = []
    for module_name in TEST_MODULES:
        module = importlib.import_module(module_name)
        for test_name in sorted(vars(module)):
            test = getattr(module, test_name)
            if not test_name.startswith("test_") or not callable(test):
                continue
            label = f"{module_name}.{test_name}"
            try:
                test()
            except Exception:
                failures.append(label)
                print(f"FAIL  {label}")
                traceback.print_exc()
            else:
                print(f"PASS  {label}")
    print()
    if failures:
        print(f"{len(failures)} check(s) failed: " + ", ".join(failures))
        return 1
    print("All scientific self-checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
