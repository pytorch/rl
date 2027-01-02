#!/usr/bin/env bash

set -e

source ./env/bin/activate

apt-get update && apt-get install -y git wget cmake

export PYTORCH_TEST_WITH_SLOW='1'
export LAZY_LEGACY_OP=False
python -m torch.utils.collect_env
# Avoid error: "fatal: unsafe repository"
git config --global --add safe.directory '*'

# this workflow only tests the libs
python -c "import pyspiel"

python .github/unittest/helpers/coverage_run_parallel.py -m pytest test/libs --instafail -v --durations 200 --capture no -k TestOpenSpiel --error-for-skips --runslow

coverage combine -q
coverage xml -i
