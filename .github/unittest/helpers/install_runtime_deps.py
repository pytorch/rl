# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Install TorchRL's direct runtime dependencies for library integration jobs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def runtime_dependencies(pyproject: Path) -> list[str]:
    """Keep the original specifiers and markers for pip to evaluate."""
    with pyproject.open("rb") as file:
        dependencies = tomllib.load(file)["project"]["dependencies"]
    return [
        dep
        for dep in dependencies
        if Requirement(dep).name.lower() not in {"torch", "tensordict"}
    ]


if __name__ == "__main__":
    deps = runtime_dependencies(Path("pyproject.toml"))
    # The jobs select torch and tensordict separately. Prevent transitive
    # requirements (e.g. hoptorch's torch dependency) from replacing them.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", *deps], check=True
    )
