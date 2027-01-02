#!/usr/bin/env bash

set -eo pipefail

apt-get update && apt-get upgrade -y && apt-get install -y git cmake
# Avoid error: "fatal: unsafe repository"
git config --global --add safe.directory '*'
apt-get install -y wget \
    gcc \
    g++ \
    unzip \
    curl \
    patchelf \
    libosmesa6-dev \
    libgl1-mesa-glx \
    libglfw3 \
    swig3.0 \
    libglew-dev \
    libglvnd0 \
    libgl1 \
    libglx0 \
    libegl1 \
    libgles2

# Upgrade specific package
apt-get upgrade -y libstdc++6

this_dir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
root_dir="$(git rev-parse --show-toplevel)"
env_dir="${root_dir}/env"

cd "${root_dir}"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

export UV_NO_CONFIG=1
uv venv --managed-python --clear --python "$PYTHON_VERSION" "$env_dir"
source "$env_dir/bin/activate"
uv pip install pip setuptools wheel setuptools_scm ninja

for attempt in 1 2 3; do
    if uv pip install -r "$this_dir/requirements.txt"; then
        break
    fi
    if [ "${attempt}" = "3" ]; then
        exit 1
    fi
    sleep $((attempt * 30))
done
