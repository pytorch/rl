#!/usr/bin/env bash

set -euxo pipefail

source ./env/bin/activate

export PYTORCH_TEST_WITH_SLOW='1'
export LAZY_LEGACY_OP=False
python -m torch.utils.collect_env
git config --global --add safe.directory '*'

python -c "import torch_geometric"

python .github/unittest/helpers/coverage_run_parallel.py -m pytest test/libs/test_torch_geometric.py --instafail -v --durations 200 --capture no -k TestTorchGeometric --error-for-skips
coverage combine -q
coverage xml -i
