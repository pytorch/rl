#!/usr/bin/env bash

unset PYTORCH_VERSION
# For unittest, nightly PyTorch is used as the following section,
# so no need to set PYTORCH_VERSION.
# In fact, keeping PYTORCH_VERSION forces us to hardcode PyTorch version in config.

set -e

eval "$(./conda/bin/conda shell.bash hook)"
conda activate ./env

if [ "${CU_VERSION:-}" == cpu ] ; then
    version="cpu"
else
    if [[ ${#CU_VERSION} -eq 4 ]]; then
        CUDA_VERSION="${CU_VERSION:2:1}.${CU_VERSION:3:1}"
    elif [[ ${#CU_VERSION} -eq 5 ]]; then
        CUDA_VERSION="${CU_VERSION:2:2}.${CU_VERSION:4:1}"
    fi
    echo "Using CUDA $CUDA_VERSION as determined by CU_VERSION ($CU_VERSION)"
    version="$(python -c "print('.'.join(\"${CUDA_VERSION}\".split('.')[:2]))")"
fi


# submodules
git submodule sync && git submodule update --init --recursive

# We skip pytorch install due to vllm requirements
#printf "Installing PyTorch with cu128"
#if [[ "$TORCH_VERSION" == "nightly" ]]; then
#  if [ "${CU_VERSION:-}" == cpu ] ; then
#      pip install --pre torch "numpy<2.0.0" --index-url https://download.pytorch.org/whl/nightly/cpu -U
#  else
#      pip install --pre torch "numpy<2.0.0" --index-url https://download.pytorch.org/whl/nightly/cu128 -U
#  fi
#elif [[ "$TORCH_VERSION" == "stable" ]]; then
#    if [ "${CU_VERSION:-}" == cpu ] ; then
#      pip install torch "numpy<2.0.0" --index-url https://download.pytorch.org/whl/cpu
#  else
#      pip install torch "numpy<2.0.0" --index-url https://download.pytorch.org/whl/cu128
#  fi
#else
#  printf "Failed to install pytorch"
#  exit 1
#fi

# install tensordict
pip install cloudpickle packaging importlib_metadata numpy 'orjson; python_version < "3.13"' "pyvers>=0.2.3,<0.3.0"
if [[ "$RELEASE" == 0 ]]; then
  pip install "pybind11[global]" ninja
  pip install --no-deps git+https://github.com/pytorch/tensordict.git
else
  pip install --no-deps tensordict
fi

# smoke test
python -c "import tensordict"

printf "* Installing torchrl\n"
python -m pip install -e . --no-build-isolation --no-deps

# smoke test
python -c "import torchrl"

# Install MCP dependencies for tool execution tests
printf "* Installing MCP dependencies (uvx, Deno)\n"

# Install uv (provides uvx command)
pip install uv

# Install Deno (required by mcp-run-python)
curl -fsSL https://deno.land/install.sh | sh
export PATH="$HOME/.deno/bin:$PATH"

# Verify installations
uvx --version || echo "Warning: uvx not installed"
deno --version || echo "Warning: Deno not installed"

# Pre-download models for LLM tests to avoid timeout during test execution
printf "* Pre-downloading models for LLM tests\n"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B')"
python -c "import nltk; nltk.download('punkt_tab', quiet=True, raise_on_error=True)"

printf "* Installed LLM backend versions:\n"
python - <<'PY'
from importlib.metadata import PackageNotFoundError, version

for package in ("vllm", "transformers", "torch", "triton"):
    try:
        print(f"{package}: {version(package)}")
    except PackageNotFoundError:
        print(f"{package}: not installed")
PY

# Note: SGLang tests are run in a separate workflow (test-linux-llm-sglang.yml)
# due to Triton version conflicts between vLLM and SGLang.
