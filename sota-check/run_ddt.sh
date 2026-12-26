#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python sota-implementations/decision_transformer/ddt.py "$@"
