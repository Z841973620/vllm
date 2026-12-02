# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parse runtime Python and validate stdlib imports without importing vLLM."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

if sys.version_info[:2] != (3, 10):
    raise SystemExit("Run this compatibility check with Python 3.10.")

root = Path(__file__).resolve().parents[2]
stdlib = {
    "typing",
    "enum",
    "datetime",
    "functools",
    "itertools",
    "contextlib",
    "asyncio",
    "pathlib",
}
count = 0
for path in (root / "vllm").rglob("*.py"):
    tree = ast.parse(path.read_text(), filename=str(path))
    count += 1
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module in stdlib
        ):
            module = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name != "*" and not hasattr(module, alias.name):
                    raise AssertionError(
                        f"{path}:{node.lineno}: unavailable {node.module}.{alias.name}"
                    )
subprocess.run(["git", "diff", "--check"], cwd=root, check=True)
subprocess.run(["git", "diff", "--cached", "--check"], cwd=root, check=True)
subprocess.run(["bash", "-n", "tools/build_pascal_cu122.sh"], cwd=root, check=True)
print(f"Python 3.10: parsed {count} runtime files; stdlib imports available")
print("git diff --check and bash -n passed; no native or Triton compilation")
