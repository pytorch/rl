#!/usr/bin/env bash
# Assert that the installed PyTorch version matches the expected type.
#
# Usage:
#   bash assert_torch_version.sh nightly   # fails unless torch version contains "dev"
#   bash assert_torch_version.sh stable    # fails if torch version contains "dev"
#   bash assert_torch_version.sh stable cpu  # also checks the wheel build
set -e

expected="${1:?Usage: assert_torch_version.sh nightly|stable}"
expected_build="${2:-}"

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"

"$PYTHON" -c "
import torch
v = torch.__version__
is_nightly = 'dev' in v
expected_nightly = '${expected}' == 'nightly'
if is_nightly != expected_nightly:
    what = 'nightly' if expected_nightly else 'stable'
    raise RuntimeError(
        f'PyTorch version mismatch: expected {what} but got torch {v}'
    )
cuda = torch.version.cuda
build = 'cu' + cuda.replace('.', '') if cuda else 'cpu'
expected_build = '${expected_build}'
if expected_build and build != expected_build:
    raise RuntimeError(
        f'PyTorch build mismatch: expected {expected_build} but got {build} (torch {v})'
    )
print(f'PyTorch version check OK: torch {v} (expected ${expected})')
"
