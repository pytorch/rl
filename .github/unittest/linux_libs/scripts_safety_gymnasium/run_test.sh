#!/usr/bin/env bash

set -e

# Activate the virtual environment
source ./env/bin/activate

apt-get update && apt-get install -y git wget cmake

export PYTORCH_TEST_WITH_SLOW='1'
export LAZY_LEGACY_OP=False
python -m torch.utils.collect_env
# Avoid error: "fatal: unsafe repository"
git config --global --add safe.directory '*'

root_dir="$(git rev-parse --show-toplevel)"
env_dir="${root_dir}/env"
lib_dir="${env_dir}/lib"

deactivate 2>/dev/null || true && source ./env/bin/activate

# this workflow only tests the libs
python -c "import safety_gymnasium"

python .github/unittest/helpers/coverage_run_parallel.py -m pytest test/libs --instafail -v --durations 200 --capture no -k TestSafetyGymnasium --error-for-skips --runslow

# The shared SOTA job installs gymnasium>=1.1, which safety-gymnasium 1.0 cannot import,
# so the PPO-Lagrangian example is smoke-tested here instead.
python sota-implementations/ppo_lagrangian/ppo_lagrangian.py \
  collector.total_frames=48 \
  collector.frames_per_batch=16 \
  loss.mini_batch_size=8 \
  loss.ppo_epochs=1 \
  logger.backend= \
  hydra.run.dir=/tmp/ppo_lagrangian_smoke

coverage combine -q
coverage xml -i
