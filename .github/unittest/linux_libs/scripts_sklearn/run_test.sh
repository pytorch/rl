#!/usr/bin/env bash

set -e

source ./env/bin/activate

apt-get update && apt-get install -y git gcc cmake
ln -s /usr/bin/swig3.0 /usr/bin/swig

export PYTORCH_TEST_WITH_SLOW='1'
export LAZY_LEGACY_OP=False
python -m torch.utils.collect_env
git config --global --add safe.directory '*'

# this workflow only tests the libs
python -c "import sklearn, pandas"

python .github/unittest/helpers/coverage_run_parallel.py -m pytest test/libs --instafail -v --durations 200 --capture no -k TestOpenML --error-for-skips --runslow
coverage combine -q
coverage xml -i
