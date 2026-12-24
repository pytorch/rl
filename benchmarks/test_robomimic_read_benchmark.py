# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Benchmarks for robomimic HDF5 dataset reads.

Measures the lazy single-row read and the batched ``__getitems__`` gather
used by DataLoader workers. The fixture includes a uint16 modality so the
batched path exercises the NumPy gather (torch ``index_put`` is not
implemented for uint16/uint32/uint64).
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from torchrl.data.datasets import RobomimicDatasetAdapter

N_DEMOS = 10
N_STEPS = 50


@pytest.fixture(scope="module")
def robomimic_dataset(tmp_path_factory):
    """A synthetic robomimic file with image, float and uint16 modalities."""
    h5py = pytest.importorskip("h5py")
    path = tmp_path_factory.mktemp("robomimic") / "bench.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["total"] = N_DEMOS * N_STEPS
        data.attrs["env_args"] = json.dumps(
            {"env_name": "Lift", "type": 1, "env_kwargs": {}}
        )
        for demo in range(N_DEMOS):
            g = data.create_group(f"demo_{demo}")
            g.attrs["num_samples"] = N_STEPS
            g.create_dataset(
                "actions", data=rng.uniform(-1, 1, (N_STEPS, 7)).astype(np.float32)
            )
            g.create_dataset(
                "rewards", data=rng.normal(0, 1, N_STEPS).astype(np.float64)
            )
            dones = np.zeros(N_STEPS, dtype=np.float32)
            dones[-1] = 1.0
            g.create_dataset("dones", data=dones)
            g.create_dataset(
                "states", data=rng.normal(0, 1, (N_STEPS, 20)).astype(np.float32)
            )
            for name in ("obs", "next_obs"):
                grp = g.create_group(name)
                grp.create_dataset(
                    "robot0_eef_pos",
                    data=rng.normal(0, 1, (N_STEPS, 3)).astype(np.float32),
                )
                grp.create_dataset(
                    "agentview_image",
                    data=rng.integers(0, 255, (N_STEPS, 64, 64, 3), dtype=np.uint8),
                )
                grp.create_dataset(
                    "depth",
                    data=rng.integers(0, 65535, (N_STEPS, 4), dtype=np.uint16),
                )
    dataset = RobomimicDatasetAdapter().from_external(path)
    yield dataset
    dataset.close()


class TestRobomimicReadBenchmark:
    """Benchmarks for single-row and batched robomimic dataset reads."""

    def test_read_single_item(self, benchmark, robomimic_dataset):
        benchmark(robomimic_dataset.__getitem__, 123)

    @pytest.mark.parametrize("batch_size", [32, 256])
    def test_read_batch(self, benchmark, robomimic_dataset, batch_size):
        rng = np.random.default_rng(1)
        indices = rng.integers(0, len(robomimic_dataset), batch_size).tolist()
        benchmark(robomimic_dataset.__getitems__, indices)


if __name__ == "__main__":
    import argparse

    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "-v"] + unknown)
