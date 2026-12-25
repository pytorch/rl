# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import builtins
import doctest
import errno
import importlib.util
import json
import multiprocessing
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packaging.version import Version
from tensordict import (
    assert_allclose_td,
    MetaData,
    NonTensorData,
    NonTensorStack,
    TensorDict,
    TensorDictBase,
    UnbatchedTensor,
)
from torch.utils.data import DataLoader, Dataset, Subset
from torchrl._utils import logger as torchrl_logger
from torchrl.data import (
    LazyTensorStorage,
    ListStorage,
    ReplayBuffer,
    ReplayBufferEnsemble,
    SamplerWithoutReplacement,
    StorageDataset,
    tensordict_collate,
    TensorStorage,
    VideoClipRef,
)
from torchrl.data.datasets import (
    huggingface,
    HuggingFaceDatasetAdapter,
    lerobot_adapter,
    LeRobotDatasetAdapter,
    ReplayDatasetAdapter,
    robomimic as robomimic_adapter,
    RobomimicDatasetAdapter,
)
from torchrl.data.datasets.atari_dqn import AtariDQNExperienceReplay
from torchrl.data.datasets.d4rl import D4RLExperienceReplay
from torchrl.data.datasets.gen_dgrl import GenDGRLExperienceReplay
from torchrl.data.datasets.lerobot import (
    lerobot_columns_to_tensordict,
    LeRobotExperienceReplay,
)
from torchrl.data.datasets.minari_data import (
    _extract_nontensor_fields,
    _NAME_MATCH,
    _patch_nontensor_data_to_stack,
    _preallocate_nontensor_fields,
    MinariExperienceReplay,
)
from torchrl.data.datasets.openml import OpenMLExperienceReplay
from torchrl.data.datasets.openx import _openx_cache_lock, OpenXExperienceReplay
from torchrl.data.datasets.roboset import RobosetExperienceReplay
from torchrl.data.datasets.vd4rl import VD4RLExperienceReplay
from torchrl.data.utils import CloudpickleWrapper
from torchrl.data.video import _has_torchcodec
from torchrl.envs import (
    CatTensors,
    Compose,
    DoubleToFloat,
    GrayScale,
    RenameTransform,
    Resize,
    ToTensorImage,
    UnsqueezeTransform,
)
from torchrl.envs.libs.gym import GymWrapper, set_gym_backend
from torchrl.envs.libs.openml import OpenMLEnv
from torchrl.envs.utils import check_env_specs
from torchrl.testing import retry

_has_ale_py = importlib.util.find_spec("ale_py") is not None
_has_gymnasium_robotics = importlib.util.find_spec("gymnasium_robotics") is not None

_has_d4rl = importlib.util.find_spec("d4rl") is not None
_has_sklearn = importlib.util.find_spec("sklearn") is not None
_has_minari = importlib.util.find_spec("minari") is not None
_has_gymnasium = importlib.util.find_spec("gymnasium") is not None
_has_datasets = importlib.util.find_spec("datasets") is not None
_has_pyarrow = importlib.util.find_spec("pyarrow") is not None
_has_lerobot_dataset = (
    importlib.util.find_spec("lerobot") is not None
    and importlib.util.find_spec("av") is not None
    and _has_datasets
    and _has_pyarrow
    and Version(version("lerobot")) >= Version("0.6.1")
)

_has_h5py = importlib.util.find_spec("h5py") is not None
_has_robomimic = importlib.util.find_spec("robomimic") is not None

if _has_datasets and _has_pyarrow:
    import datasets
    import pyarrow as pa

if _has_h5py:
    import h5py


if _has_lerobot_dataset:
    from lerobot.datasets import dataset_metadata as lerobot_dataset_metadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset


class TestHuggingFaceDatasetAdapter:
    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_export_cache_identity_tracks_contents(self, tmp_path):
        data = TensorDict({"obs": torch.arange(5)}, [5])
        source = TensorStorage(data).as_dataset()
        adapter = HuggingFaceDatasetAdapter(batch_size=2)

        def increment(row):
            return {"obs": row["obs"] + 1}

        cache_names = []
        for index in range(3):
            if index == 2:
                data["obs"].add_(10)
            external = adapter.to_external(source)
            path = tmp_path / f"export-{index}"
            external.save_to_disk(path)
            processed = datasets.load_from_disk(path).map(increment)
            assert processed[:]["obs"] == (
                [11, 12, 13, 14, 15] if index == 2 else [1, 2, 3, 4, 5]
            )
            cache_names.append(Path(processed.cache_files[0]["filename"]).name)

        assert cache_names[0] == cache_names[1]
        assert cache_names[1] != cache_names[2]

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("batch_size", [1, 4, 32])
    def test_batched_columns_are_independent(self, batch_size):
        data = TensorDict(
            {
                "observation": torch.arange(120, dtype=torch.int16).reshape(10, 3, 4),
                ("next", "reward"): torch.arange(10, dtype=torch.float64),
                ("next", "value"): torch.arange(10, dtype=torch.bfloat16),
                ("metadata", "task"): [f"task_{index}" for index in range(10)],
                "done": torch.arange(10) % 2 == 0,
            },
            [10],
        )
        source = Subset(
            TensorStorage(data).as_dataset(), [9, 0, 7, 2, 5, 4, 3, 6, 1, 8]
        )
        adapter = HuggingFaceDatasetAdapter(batch_size=batch_size)
        rng_state = torch.random.get_rng_state()
        external = adapter.to_external(source)
        assert torch.equal(torch.random.get_rng_state(), rng_state)
        data.zero_()
        imported = adapter.from_external(external)
        for index, value in enumerate(source.indices):
            assert imported[index]["observation"].dtype is torch.int16
            assert (
                imported[index]["observation"].tolist()
                == torch.arange(value * 12, (value + 1) * 12).reshape(3, 4).tolist()
            )
            assert imported[index]["next", "reward"].dtype is torch.float64
            assert imported[index]["next", "reward"].item() == value
            assert imported[index]["next", "value"].dtype is torch.float32
            assert imported[index]["next", "value"].item() == value
            assert imported[index]["done"].item() == (value % 2 == 0)
            assert imported[index]["metadata", "task"] == f"task_{value}"

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_export_repeats_compact_non_tensor_data(self, batch_size):
        row_count = 3
        data = TensorDict(
            {
                "observation": torch.arange(row_count),
                # These values are one object shared by the whole TensorDict
                # batch, not sequences of one value per row.
                "same_length_text": NonTensorData("cat", batch_size=[row_count]),
                "different_length_text": NonTensorData("goal", batch_size=[row_count]),
                "none": NonTensorData(None, batch_size=[row_count]),
                "integer": NonTensorData(7, batch_size=[row_count]),
                "float": NonTensorData(1.5, batch_size=[row_count]),
                "boolean": NonTensorData(True, batch_size=[row_count]),
                "sequence": NonTensorData(["left", "right"], batch_size=[row_count]),
                "numpy_array": NonTensorData(
                    np.array([1, 2], dtype=np.int16), batch_size=[row_count]
                ),
                "tensor": NonTensorData(torch.tensor([3, 4]), batch_size=[row_count]),
                "mapping": NonTensorData({"kind": "expert"}, batch_size=[row_count]),
            },
            batch_size=[row_count],
        )
        source = TensorStorage(data).as_dataset()

        external = HuggingFaceDatasetAdapter(batch_size=batch_size).to_external(source)

        assert len(external) == row_count
        assert external[:]["same_length_text"] == ["cat"] * row_count
        assert external[:]["different_length_text"] == ["goal"] * row_count
        assert external[:]["none"] == [None] * row_count
        assert external[:]["integer"] == [7] * row_count
        assert external[:]["float"] == [1.5] * row_count
        assert external[:]["boolean"] == [True] * row_count
        assert external[:]["sequence"] == [["left", "right"]] * row_count
        assert external[:]["numpy_array"] == [[1, 2]] * row_count
        assert external[:]["tensor"] == [[3, 4]] * row_count
        assert [external[index]["mapping"] for index in range(row_count)] == [
            {"kind": "expert"}
        ] * row_count

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_export_non_tensor_stack_and_nested_non_tensor_data(self):
        row_count = 3
        data = TensorDict(
            {
                "observation": torch.arange(row_count),
                "task": ["pick", "pick", "drop"],
                "metadata": TensorDict(
                    {"source": NonTensorData("demonstration", batch_size=[row_count])},
                    batch_size=[row_count],
                ),
            },
            batch_size=[row_count],
        )
        assert isinstance(data.get("task"), NonTensorStack)

        external = HuggingFaceDatasetAdapter().to_external(
            TensorStorage(data).as_dataset()
        )

        assert external[:]["task"] == ["pick", "pick", "drop"]
        assert [external[index]["metadata"] for index in range(row_count)] == [
            {"source": "demonstration"}
        ] * row_count

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_export_repeats_metadata(self):
        row_count = 3
        config = {"dataset": "replay", "version": 2}
        data = TensorDict(
            {
                "observation": torch.arange(row_count),
                "metadata": MetaData(config, batch_size=[row_count]),
            },
            batch_size=[row_count],
        )

        external = HuggingFaceDatasetAdapter().to_external(
            TensorStorage(data).as_dataset()
        )

        assert [external[index]["metadata"] for index in range(row_count)] == [
            config
        ] * row_count

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("nested", [False, True])
    def test_export_rejects_unbatched_tensor(self, nested):
        key = ("next", "lookup") if nested else "lookup"
        data = TensorDict(
            {
                "observation": torch.arange(3),
                key: UnbatchedTensor(torch.tensor([10, 20])),
            },
            batch_size=[3],
        )

        with pytest.raises(ValueError, match="UnbatchedTensor at key") as exc:
            HuggingFaceDatasetAdapter().to_external(TensorStorage(data).as_dataset())
        assert repr(key) in str(exc.value)

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("nested", [False, True])
    def test_rejects_columns_changed_between_batches(self, nested):
        source = [
            TensorDict({"a": torch.tensor(0)}, []),
            TensorDict({"b": torch.tensor(1)}, []),
        ]
        if nested:
            source = [TensorDict({"row": item}, []) for item in source]
        adapter = HuggingFaceDatasetAdapter(batch_size=1)
        with pytest.raises(ValueError, match="row 1 has different column keys"):
            adapter.to_external(source)

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_variable_columns_across_batches(self):
        source = [TensorDict({"obs": torch.arange(index)}, []) for index in range(4)]
        external = HuggingFaceDatasetAdapter(batch_size=1).to_external(source)
        assert external[:]["obs"] == [[], [0], [0, 1], [0, 1, 2]]
        external = HuggingFaceDatasetAdapter(batch_size=1).to_external(
            [
                TensorDict({"value": NonTensorData(None)}, []),
                TensorDict({"value": NonTensorData("present")}, []),
            ]
        )
        assert external[:]["value"] == [None, "present"]

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("batch_size", [1, 3, 8])
    @pytest.mark.parametrize("inner_shape", [(2,), (2, 3), (0,)])
    @pytest.mark.parametrize("shared_config", [False, True])
    def test_nested_batch_metadata_fetch_paths(
        self, batch_size, inner_shape, shared_config
    ):
        shape = (4, *inner_shape)
        config = {"source": "replay"}
        configs = (
            MetaData(config, batch_size=shape)
            if shared_config
            else torch.stack(
                [
                    MetaData({"source": f"replay-{index}"}, batch_size=inner_shape)
                    for index in range(4)
                ]
            )
        )
        data = TensorDict(
            {
                "obs": torch.arange(4),
                "agents": TensorDict(
                    {
                        "value": torch.arange(np.prod(shape)).reshape(shape),
                        "task": NonTensorData("goal", batch_size=shape),
                        "config": configs,
                    },
                    shape,
                ),
            },
            [4],
        )
        storage_source = TensorStorage(data).as_dataset()
        adapter = HuggingFaceDatasetAdapter(batch_size=batch_size)
        expected_tasks = np.full(inner_shape, "goal").tolist()
        for source, order in (
            (storage_source, range(4)),
            (list(data.unbind(0)), range(4)),
            (Subset(storage_source, [3, 1, 0, 2]), [3, 1, 0, 2]),
        ):
            external = adapter.to_external(source)
            assert len(external) == 4
            for index, original_index in enumerate(order):
                assert external[index] == {
                    "obs": original_index,
                    "agents": {
                        "value": data[original_index]["agents", "value"].tolist(),
                        "task": expected_tasks,
                        "config": config
                        if shared_config
                        else {"source": f"replay-{original_index}"},
                    },
                }
            assert (
                adapter.to_external(adapter.from_external(external))[:] == external[:]
            )

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize(
        "dtypes",
        [
            (torch.int64, torch.float32),
            (torch.float32, torch.float64),
            (torch.bool, torch.int64),
        ],
    )
    def test_rejects_mixed_tensor_dtypes(self, batch_size, dtypes):
        key = ("next", "value")
        rows = [
            TensorDict({key: torch.tensor(16777217, dtype=dtypes[0])}, []),
            TensorDict({key: torch.tensor(0.5, dtype=dtypes[1])}, []),
        ]
        adapter = HuggingFaceDatasetAdapter(batch_size=batch_size)
        storage = ListStorage(2)
        storage.set(range(2), rows)
        for source in (rows, storage.as_dataset()):
            with pytest.raises(
                ValueError, match="consistent tensor dtype per key"
            ) as exc:
                adapter.to_external(source)
            assert repr(key) in str(exc.value)
        # A failed export must not retain dtype state for the next source.
        external = adapter.to_external(
            [TensorDict({key: torch.tensor(16777217, dtype=torch.int64)}, [])]
        )
        assert external[0]["next"]["value"] == 16777217

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("batch_size", [1, 2, 8])
    @pytest.mark.parametrize("observation", [False, True])
    def test_rejects_empty_nested_structures(self, batch_size, observation):
        rows = [
            TensorDict({("metadata", "empty"): TensorDict({}, [])}, [])
            for _ in range(3)
        ]
        if observation:
            for index, row in enumerate(rows):
                row["obs"] = torch.tensor(index)
        with pytest.raises(ValueError, match="empty nested TensorDicts") as exc:
            HuggingFaceDatasetAdapter(batch_size=batch_size).to_external(rows)
        assert repr(("metadata", "empty")) in str(exc.value)

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize(
        "shape", [(), (0,), (2, 0), (2, 3), (0, 3), (2, 0, 3), (0, 0)]
    )
    def test_empty_tensor_dimensions(self, shape, tmp_path):
        rows = [
            TensorDict({("next", "obs"): torch.zeros(shape, dtype=torch.float64)}, [])
            for _ in range(2)
        ]
        adapter = HuggingFaceDatasetAdapter()
        if 0 in shape[:-1]:
            with pytest.raises(ValueError, match="empty inner dimension") as exc:
                adapter.to_external(rows)
            assert repr(("next", "obs")) in str(exc.value)
            return
        external = adapter.to_external(rows)
        path = tmp_path / "empty.parquet"
        external.to_parquet(path)
        reloaded = datasets.load_dataset("parquet", data_files=str(path), split="train")
        for source in (external, reloaded):
            imported = adapter.from_external(source)
            assert len(imported) == 2
            assert_allclose_td(imported[0], rows[0])
            assert imported[0]["next", "obs"].shape == shape
            assert imported[0]["next", "obs"].dtype is torch.float64

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("dtype", ["bool", "float32", "int16"])
    @pytest.mark.parametrize("nested_lists", [False, True])
    def test_nullable_numeric_sequences(self, dtype, nested_lists, tmp_path):
        first, last = (True, False) if dtype == "bool" else (1, 3)
        missing, present = [first, None, last], [first, last, first]
        feature = datasets.Sequence(datasets.Value(dtype))
        if nested_lists:
            missing, present = [[first, None], None, [last, first]], [
                [first, last],
                [last, first],
            ]
            feature = datasets.Sequence(feature)
        values = [missing, present, None]
        external = datasets.Dataset.from_dict(
            {"next": [{"value": value} for value in values]},
            features=datasets.Features({"next": {"value": feature}}),
        )
        path = tmp_path / "nullable.parquet"
        external.to_parquet(path)
        reloaded = datasets.load_dataset("parquet", data_files=str(path), split="train")
        adapter = HuggingFaceDatasetAdapter(batch_size=1)
        for source in (external, reloaded):
            imported = adapter.from_external(source)
            assert isinstance(imported[0].get(("next", "value")), NonTensorData)
            assert imported[0]["next", "value"] == missing
            assert imported[1]["next", "value"].tolist() == present
            assert imported[1]["next", "value"].dtype == getattr(torch, dtype)
            assert imported[2]["next", "value"] is None
            assert adapter.to_external(imported)[:] == external[:]

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize(
        "dtype, values",
        [
            ("bool", [False, True]),
            ("uint8", [0, 255]),
            ("uint64", [0, 2**63 + 1, 2**64 - 1]),
            ("float32", [1.25, float("nan"), float("inf"), -0.0]),
            ("float64", [1.123456789012345, float("nan"), -float("inf"), -0.0]),
        ],
    )
    def test_import_numeric_arrays_with_and_without_nulls(self, dtype, values):
        dense = [[values, values], [values, values]]
        missing_leaf = [[values, values], [values, [*values[:-1], None]]]
        missing_container = [None, [values, values]]
        feature = datasets.Value(dtype)
        for _ in range(3):
            feature = datasets.Sequence(feature)
        external = datasets.Dataset(
            pa.Table.from_pydict(
                {"value": [dense, missing_leaf, missing_container]},
                schema=datasets.Features({"value": feature}).arrow_schema,
            )
        )

        imported = HuggingFaceDatasetAdapter().from_external(external)
        tensor = imported[0]["value"]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == getattr(torch, dtype)
        np.testing.assert_equal(tensor.numpy(), np.asarray(dense, dtype=dtype))
        for index, expected in enumerate((missing_leaf, missing_container), start=1):
            assert isinstance(imported[index].get("value"), NonTensorData)
            np.testing.assert_equal(imported[index]["value"], expected)

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_nullable_float_preserves_nan(self):
        external = datasets.Dataset.from_dict(
            {"value": [[None, float("nan"), 1.25]]},
            features=datasets.Features(
                {"value": datasets.Sequence(datasets.Value("float64"))}
            ),
        )
        adapter = HuggingFaceDatasetAdapter()
        for source in (external, adapter.to_external(adapter.from_external(external))):
            value = adapter.from_external(source)[0]["value"]
            assert value[0] is None
            assert np.isnan(value[1])
            assert value[2] == 1.25

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("in_sequence", [False, True])
    @pytest.mark.parametrize(
        "shape, value, expected_shape",
        [
            ((0, 2), [], (0, 2)),
            ((2, 0, 3), [[], []], (2, 0, 3)),
            ((None, 2), [], (0, 2)),
            ((None, 0, 3), [[], []], (2, 0, 3)),
            ((2, 2), [[1, 2], [3, 4]], (2, 2)),
        ],
    )
    def test_import_declared_array_shapes(
        self, shape, value, expected_shape, in_sequence, tmp_path
    ):
        feature = getattr(datasets, f"Array{len(shape)}D")(shape, "float64")
        if in_sequence:
            feature = datasets.Sequence(feature)
            value = [value]
            expected_shape = (1, *expected_shape)
        external = datasets.Dataset.from_dict(
            {"next": [{"value": value}]},
            features=datasets.Features({"next": {"value": feature}}),
        )
        external.save_to_disk(tmp_path / "arrays")
        for source in (external, datasets.load_from_disk(tmp_path / "arrays")):
            result = HuggingFaceDatasetAdapter().from_external(source)[0][
                "next", "value"
            ]
            assert result.shape == expected_shape
            assert result.dtype is torch.float64
            assert result.tolist() == value

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("dynamic", [False, True])
    def test_import_array_beneath_empty_sequence(self, dynamic):
        feature = datasets.Sequence(
            datasets.Array2D((None if dynamic else 2, 3), "int16")
        )
        external = datasets.Dataset.from_dict(
            {"value": [[]]}, features=datasets.Features({"value": feature})
        )
        imported = HuggingFaceDatasetAdapter().from_external(external)
        if dynamic:
            with pytest.raises(ValueError, match="dynamic.*empty sequence"):
                imported[0]
        else:
            assert imported[0]["value"].shape == (0, 2, 3)
            assert imported[0]["value"].dtype is torch.int16

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("length", [-1, 4])
    def test_import_array_beneath_empty_nested_sequence(self, length):
        feature = datasets.Sequence(
            datasets.Sequence(datasets.Array2D((2, 3), "int16"), length=length)
        )
        external = datasets.Dataset.from_dict(
            {"value": [[]]}, features=datasets.Features({"value": feature})
        )
        imported = HuggingFaceDatasetAdapter().from_external(external)
        if length < 0:
            with pytest.raises(ValueError, match="dynamic.*empty sequence"):
                imported[0]
        else:
            assert imported[0]["value"].shape == (0, 4, 2, 3)

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_nullable_array_features(self):
        value = [[1, None], [2, 3]]
        feature = datasets.Array2D((2, 2), "float32")
        adapter = HuggingFaceDatasetAdapter()
        external = datasets.Dataset.from_dict(
            {"value": [value]}, features=datasets.Features({"value": feature})
        )
        with pytest.raises(ValueError) as original_error:
            external[0]
        with pytest.raises(ValueError, match="nullable ArrayXD") as error:
            adapter.from_external(external)[0]
        assert str(original_error.value) in str(error.value)
        external = datasets.Dataset.from_dict(
            {"value": [[value]]},
            features=datasets.Features({"value": datasets.Sequence(feature)}),
        )
        assert adapter.from_external(external)[0]["value"] == [value]

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="requires float8")
    def test_float8_error_reports_nested_key(self):
        value = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
        with pytest.raises(TypeError, match="Cannot convert tensor") as exc:
            HuggingFaceDatasetAdapter().to_external(
                [TensorDict({("next", "obs"): value}, [])]
            )
        assert repr(("next", "obs")) in str(exc.value)
        assert str(value.dtype) in str(exc.value)

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("format_type", ["torch", "numpy", "custom", "columns"])
    def test_import_reads_unformatted_values(self, format_type):
        values = [1.123456789012345, 2.987654321098765]
        external = datasets.Dataset.from_dict(
            {"value": values, "count": [7, 8]},
            features=datasets.Features(
                {"value": datasets.Value("float64"), "count": datasets.Value("int16")}
            ),
        ).select([1, 0])
        if format_type == "custom":
            external.set_transform(
                lambda batch: {"value": [v + 0.5 for v in batch["value"]]}
            )
        elif format_type == "columns":
            external.set_format("torch", columns=["value"])
        else:
            external.set_format(format_type)
        original_format = external.format
        imported = HuggingFaceDatasetAdapter().from_external(external)
        for index, original_index in enumerate([1, 0]):
            assert imported[index]["value"].item() == values[original_index]
            assert imported[index]["value"].dtype is torch.float64
            assert imported[index]["count"].item() == 7 + original_index
            assert imported[index]["count"].dtype is torch.int16
        assert external.format == original_format
        if format_type == "custom":
            assert external[0]["value"] == values[1] + 0.5
        elif format_type == "columns":
            assert set(external[0]) == {"value"}

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("payload_kind", ["numpy", "tensor"])
    def test_non_tensor_payloads_are_snapshots(self, payload_kind):
        payload = np.arange(4, dtype=np.int16).reshape(2, 2)
        if payload_kind == "tensor":
            payload = torch.from_numpy(payload)
        data = TensorDict({"payload": NonTensorData(payload, batch_size=[3])}, [3])
        external = HuggingFaceDatasetAdapter().to_external(
            TensorStorage(data).as_dataset()
        )
        payload[...] = 99
        assert external[:]["payload"] == [[[0, 1], [2, 3]]] * 3

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("kind", ["complex", "sparse", "quantized"])
    def test_rejects_unsupported_tensors(self, kind):
        value = torch.tensor([1.0, 2.0])
        if kind == "complex":
            value = torch.tensor([1 + 2j])
        elif kind == "sparse":
            value = value.to_sparse()
        else:
            value = torch.quantize_per_tensor(value, 0.1, 0, torch.qint8)
        with pytest.raises(TypeError, match="tensor layout or dtype"):
            HuggingFaceDatasetAdapter().to_external([TensorDict({"obs": value}, [])])

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("batch_size", [1, 4, 32])
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_shuffled_noncontiguous_round_trip(self, batch_size, seed):
        dtype = (torch.float64, torch.int16, torch.bool, torch.bfloat16)[seed]
        values = torch.arange(19 * 6).reshape(19, 2, 3).transpose(1, 2).to(dtype)
        if dtype.is_floating_point:
            values.requires_grad_()
        expected = values.detach().clone()
        tasks = [None if index % 3 == 0 else f"task-{index % 2}" for index in range(19)]
        data = TensorDict(
            {
                ("next", "obs"): values,
                "task": tasks,
                "tags": NonTensorData([1, None, 3], batch_size=[19]),
            },
            [19],
        )
        indices = torch.randperm(
            19, generator=torch.Generator().manual_seed(seed)
        ).tolist()
        sources = [
            Subset(TensorStorage(data).as_dataset(), indices),
            [data[index] for index in indices],
        ]
        adapter = HuggingFaceDatasetAdapter(batch_size=batch_size)
        rng_state = torch.random.get_rng_state()
        exports = [adapter.to_external(source) for source in sources]
        assert torch.equal(torch.random.get_rng_state(), rng_state)
        with torch.no_grad():
            values.zero_()
        for external in exports:
            imported = adapter.from_external(external)
            assert len(imported) == 19
            for index, original_index in enumerate(indices):
                row = imported[index]
                assert row["next", "obs"].tolist() == expected[original_index].tolist()
                assert row["next", "obs"].dtype == (
                    torch.float32 if dtype is torch.bfloat16 else dtype
                )
                assert row["task"] == tasks[original_index]
                assert row["tags"] == [1, None, 3]

    @pytest.mark.parametrize("batch_size", [0, -1])
    def test_invalid_batch_size(self, batch_size):
        with pytest.raises(ValueError, match="positive"):
            HuggingFaceDatasetAdapter(batch_size=batch_size)

    @pytest.mark.parametrize("batch_size", [True, 1.5, "2", None])
    def test_invalid_batch_size_type(self, batch_size):
        with pytest.raises(TypeError, match="positive integer"):
            HuggingFaceDatasetAdapter(batch_size=batch_size)

    def test_missing_dependency(self, monkeypatch):
        monkeypatch.setattr(huggingface, "_has_datasets", False)
        with pytest.raises(ImportError, match="requires the `datasets` package"):
            huggingface.HuggingFaceDatasetAdapter()

        monkeypatch.setattr(huggingface, "_has_datasets", True)
        monkeypatch.setattr(huggingface, "_has_pyarrow", False)
        with pytest.raises(ImportError, match="requires the `pyarrow` package"):
            huggingface.HuggingFaceDatasetAdapter()

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_docstring_examples(self):
        runner = doctest.DocTestRunner()
        example = doctest.DocTestParser().get_doctest(
            HuggingFaceDatasetAdapter.__doc__, {}, "HuggingFaceDatasetAdapter", None, 0
        )
        assert runner.run(example).failed == 0

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_storage_parquet_round_trip(self, tmp_path):
        rows = [
            TensorDict(
                {
                    "observation": torch.tensor(
                        [index, index + 0.5], dtype=torch.float64
                    ),
                    "action": torch.tensor(index, dtype=torch.int16),
                    "done": torch.tensor(index == 1),
                    "next": TensorDict(
                        {"reward": torch.tensor(index / 2, dtype=torch.float32)},
                        batch_size=[],
                    ),
                    "task": NonTensorData("pick" if index == 0 else "place"),
                },
                batch_size=[],
            )
            for index in range(2)
        ]
        storage = ListStorage(2)
        storage.set(range(2), rows)
        adapter: ReplayDatasetAdapter[datasets.Dataset] = HuggingFaceDatasetAdapter()

        hf_dataset = adapter.to_external(storage.as_dataset())
        direct = adapter.from_external(hf_dataset)

        path = tmp_path / "replay.parquet"
        hf_dataset.to_parquet(path)
        reloaded = datasets.load_dataset("parquet", data_files=str(path), split="train")
        imported = adapter.from_external(reloaded)

        assert isinstance(hf_dataset, datasets.Dataset)
        assert len(imported) == len(rows)
        for index, expected in enumerate(rows):
            assert_allclose_td(direct[index], expected)
            assert_allclose_td(imported[index], expected)
            assert imported[index]["observation"].dtype is torch.float64
            assert imported[index]["action"].dtype is torch.int16
            assert imported[index]["next", "reward"].dtype is torch.float32
        batch = next(
            iter(
                DataLoader(
                    imported,
                    batch_size=2,
                    collate_fn=tensordict_collate,
                )
            )
        )
        assert batch.batch_size == torch.Size([2])
        assert list(batch["task"]) == ["pick", "place"]
        storage[0]["observation"].fill_(99)
        assert direct[0]["observation"].tolist() == [0, 0.5]

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_rejects_batched_items(self):
        storage = ListStorage(1)
        storage.set(0, TensorDict({"observation": torch.arange(6).reshape(2, 3)}, [2]))
        source = storage.as_dataset()
        with pytest.raises(ValueError, match="unbatched TensorDict"):
            HuggingFaceDatasetAdapter().to_external(source)

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("picklable", [False, True])
    def test_materializes_current_backing_data(self, tmp_path, picklable):
        class FileRows(Dataset[TensorDictBase]):
            def __init__(self, path, picklable):
                self.path, self.picklable = path, picklable

            def __len__(self):
                return 2

            def __getitem__(self, index):
                value = int(self.path.read_text().splitlines()[index])
                return TensorDict({"obs": torch.tensor(value)}, [])

            def __getstate__(self):
                if not self.picklable:
                    raise TypeError("Source does not support serialization.")
                return self.__dict__

        path = tmp_path / "rows.txt"
        path.write_text("1\n2\n")
        source = FileRows(path, picklable)
        adapter = HuggingFaceDatasetAdapter()

        first = adapter.to_external(source)
        path.write_text("1\n99\n")
        second = adapter.to_external(source)

        assert first[:]["obs"] == [1, 2]
        assert second[:]["obs"] == [1, 99]

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    @pytest.mark.parametrize("nested", [False, True])
    def test_rejects_inconsistent_columns(self, nested):
        rows = [
            TensorDict({"a": torch.tensor(0)}, []),
            TensorDict({"a": torch.tensor(1), "b": torch.tensor(7)}, []),
        ]
        if nested:
            rows = [TensorDict({"row": item}, []) for item in rows]
        storage = ListStorage(2)
        storage.set(range(2), rows)
        adapter = HuggingFaceDatasetAdapter()

        with pytest.raises(ValueError, match="same keys and tensor shapes"):
            adapter.to_external(storage.as_dataset())

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_empty_and_invalid_inputs(self):
        storage = ListStorage(1)
        adapter = HuggingFaceDatasetAdapter()
        empty = adapter.to_external(storage.as_dataset())
        assert len(empty) == len(adapter.from_external(empty)) == 0
        storage.set(0, TensorDict({"obs": torch.tensor(0)}, []))
        source = storage.as_dataset()

        with pytest.raises(TypeError, match="expects TensorDict items"):
            adapter.to_external([torch.tensor(0)])
        with pytest.raises(ValueError, match="nonempty TensorDict"):
            adapter.to_external([TensorDict({}, [])])

        external = adapter.to_external(source)
        with pytest.raises(TypeError, match="Select a split"):
            adapter.from_external(datasets.DatasetDict(train=external))

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets and pyarrow"
    )
    def test_non_numpy_feature(self):
        external = datasets.Dataset.from_dict(
            {"price": [Decimal("1.25")]},
            features=datasets.Features({"price": datasets.Value("decimal128(3, 2)")}),
        )

        imported = HuggingFaceDatasetAdapter().from_external(external)

        assert imported[0]["price"] == Decimal("1.25")

    @pytest.mark.skipif(
        not (_has_datasets and _has_pyarrow), reason="requires datasets"
    )
    @pytest.mark.parametrize("storage_type", [ListStorage, LazyTensorStorage])
    @pytest.mark.parametrize("shared", [False, True])
    def test_replay_buffer_episodic_export(self, storage_type, shared):
        rb = ReplayBuffer(storage=storage_type(4), shared=shared)
        rb.extend(
            TensorDict(
                {
                    "obs": torch.tensor([11, 1, 10, 0]),
                    ("collector", "traj_ids"): torch.tensor([1, 0, 1, 0]),
                    "step": torch.tensor([1, 1, 0, 0]),
                },
                [4],
            )
        )
        adapter = HuggingFaceDatasetAdapter()
        external = rb.export(
            adapter, trajectory_key=("collector", "traj_ids"), step_key="step"
        )
        rb.empty()
        rb.extend(
            TensorDict(
                {
                    "obs": torch.tensor([99]),
                    ("collector", "traj_ids"): torch.tensor([9]),
                    "step": torch.tensor([0]),
                },
                [1],
            )
        )
        imported = adapter.from_external(external)
        assert [imported[i]["obs"].item() for i in range(len(imported))] == [
            0,
            1,
            10,
            11,
        ]
        assert [
            imported[i]["collector", "traj_ids"].item() for i in range(len(imported))
        ] == [0, 0, 1, 1]


@pytest.mark.slow
class TestGenDGRL:
    @staticmethod
    @pytest.fixture
    def _patch_traj_len():
        # avoids processing the entire dataset
        _get_category_len = GenDGRLExperienceReplay._get_category_len

        def new_get_category_len(cls, category_name):
            return 100

        GenDGRLExperienceReplay._get_category_len = classmethod(new_get_category_len)

        yield
        GenDGRLExperienceReplay._get_category_len = _get_category_len

    @pytest.mark.parametrize("dataset_num", [4])
    def test_gen_dgrl_preproc(self, dataset_num, tmpdir, _patch_traj_len):
        dataset_id = GenDGRLExperienceReplay.available_datasets[dataset_num]
        tmpdir = Path(tmpdir)
        dataset = GenDGRLExperienceReplay(
            dataset_id, batch_size=32, root=tmpdir / "1", download="force"
        )
        t = Compose(
            Resize(32, in_keys=["observation", ("next", "observation")]),
            GrayScale(in_keys=["observation", ("next", "observation")]),
        )

        def fn(data):
            return t(data)

        new_storage = dataset.preprocess(
            fn,
            num_workers=2,
            num_chunks=1000,
            num_frames=100,
            dest=tmpdir / "2",
        )
        dataset = ReplayBuffer(storage=new_storage, batch_size=32)
        assert len(dataset) == 100
        sample = dataset.sample()
        assert sample["observation"].shape == torch.Size([32, 1, 32, 32])
        assert sample["next", "observation"].shape == torch.Size([32, 1, 32, 32])

    @pytest.mark.parametrize("dataset_num", [0, 4, 8])
    def test_gen_dgrl(self, dataset_num, tmpdir, _patch_traj_len):
        dataset_id = GenDGRLExperienceReplay.available_datasets[dataset_num]
        dataset = GenDGRLExperienceReplay(dataset_id, batch_size=32, root=tmpdir)
        for batch in dataset:  # noqa: B007
            break
        assert batch.get(("next", "observation")).shape[-3] == 3
        for key in (
            ("next", "done"),
            ("next", "truncated"),
            ("next", "terminated"),
            "observation",
            "action",
            ("next", "reward"),
        ):
            assert key in batch.keys(True, True)
        for key in (
            ("next", "done"),
            ("next", "truncated"),
            ("next", "terminated"),
            "terminated",
            "truncated",
            "done",
            ("next", "reward"),
        ):
            val = batch.get(key)
            assert val.shape[:-1] == batch.shape


@pytest.mark.skipif(not _has_d4rl, reason="D4RL not found")
@pytest.mark.slow
class TestD4RL:
    def test_d4rl_preproc(self, tmpdir):
        dataset_id = "walker2d-medium-replay-v2"
        tmpdir = Path(tmpdir)
        dataset = D4RLExperienceReplay(
            dataset_id,
            batch_size=32,
            root=tmpdir / "1",
            download="force",
            direct_download=True,
        )
        t = Compose(
            CatTensors(
                in_keys=["observation", ("info", "qpos"), ("info", "qvel")],
                out_key="data",
            ),
            CatTensors(
                in_keys=[
                    ("next", "observation"),
                    ("next", "info", "qpos"),
                    ("next", "info", "qvel"),
                ],
                out_key=("next", "data"),
            ),
        )

        def fn(data):
            return t(data)

        new_storage = dataset.preprocess(
            fn,
            num_workers=2,
            num_chunks=1000,
            mp_start_method="fork",
            dest=tmpdir / "2",
            num_frames=100,
        )
        dataset = ReplayBuffer(storage=new_storage, batch_size=32)
        assert len(dataset) == 100
        sample = dataset.sample()
        assert sample["data"].shape == torch.Size([32, 35])
        assert sample["next", "data"].shape == torch.Size([32, 35])

    @pytest.mark.parametrize("task", ["walker2d-medium-replay-v2"])
    @pytest.mark.parametrize("use_truncated_as_done", [True, False])
    @pytest.mark.parametrize("split_trajs", [True, False])
    def test_terminate_on_end(self, task, use_truncated_as_done, split_trajs, tmpdir):
        root1 = tmpdir / "1"
        root2 = tmpdir / "2"
        root3 = tmpdir / "3"

        with (
            pytest.warns(UserWarning, match="Using use_truncated_as_done=True")
            if use_truncated_as_done
            else nullcontext()
        ):
            data_true = D4RLExperienceReplay(
                task,
                split_trajs=split_trajs,
                from_env=False,
                terminate_on_end=True,
                batch_size=2,
                use_truncated_as_done=use_truncated_as_done,
                download="force",
                root=root1,
            )
        _ = D4RLExperienceReplay(
            task,
            split_trajs=split_trajs,
            from_env=False,
            terminate_on_end=False,
            batch_size=2,
            use_truncated_as_done=use_truncated_as_done,
            download="force",
            root=root2,
        )
        data_from_env = D4RLExperienceReplay(
            task,
            split_trajs=split_trajs,
            from_env=True,
            batch_size=2,
            use_truncated_as_done=use_truncated_as_done,
            download="force",
            root=root3,
        )
        if not use_truncated_as_done:
            keys = set(data_from_env[:].keys(True, True))
            keys = keys.intersection(data_true[:].keys(True, True))
            assert data_true[:].shape == data_from_env[:].shape
            # for some reason, qlearning_dataset overwrites the next obs that is contained in the buffer,
            # resulting in tiny changes in the value contained for that key. Over 99.99% of the values
            # match, but the test still fails because of this.
            # We exclude that entry from the comparison.
            keys.discard(("next", "observation"))
            assert_allclose_td(
                data_true[:].select(*keys),
                data_from_env[:].select(*keys),
            )
        else:
            leaf_names = data_from_env[:].keys(True)
            leaf_names = [
                name[-1] if isinstance(name, tuple) else name for name in leaf_names
            ]
            assert "truncated" in leaf_names
            leaf_names = data_true[:].keys(True)
            leaf_names = [
                name[-1] if isinstance(name, tuple) else name for name in leaf_names
            ]
            assert "truncated" not in leaf_names

    @pytest.mark.parametrize("task", ["walker2d-medium-replay-v2"])
    def test_direct_download(self, task, tmpdir):
        root1 = tmpdir / "1"
        root2 = tmpdir / "2"
        data_direct = D4RLExperienceReplay(
            task,
            split_trajs=False,
            from_env=False,
            batch_size=2,
            use_truncated_as_done=True,
            direct_download=True,
            download="force",
            root=root1,
        )
        data_d4rl = D4RLExperienceReplay(
            task,
            split_trajs=False,
            from_env=True,
            batch_size=2,
            use_truncated_as_done=True,
            direct_download=False,
            terminate_on_end=True,  # keep the last time step
            download="force",
            root=root2,
        )
        keys = set(data_direct[:].keys(True, True))
        keys = keys.intersection(data_d4rl[:].keys(True, True))
        assert len(keys)
        assert_allclose_td(
            data_direct[:].select(*keys).apply(lambda t: t.float()),
            data_d4rl[:].select(*keys).apply(lambda t: t.float()),
        )

    @pytest.mark.parametrize(
        "task",
        [
            # "antmaze-medium-play-v0",
            # "hammer-cloned-v1",
            # "maze2d-open-v0",
            # "maze2d-open-dense-v0",
            # "relocate-human-v1",
            "walker2d-medium-replay-v2",
            # "ant-medium-v2",
            # # "flow-merge-random-v0",
            # "kitchen-partial-v0",
            # # "carla-town-v0",
        ],
    )
    def test_d4rl_dummy(self, task):
        t0 = time.time()
        _ = D4RLExperienceReplay(task, split_trajs=True, from_env=True, batch_size=2)
        torchrl_logger.info(f"terminated test after {time.time() - t0}s")

    @pytest.mark.parametrize("task", ["walker2d-medium-replay-v2"])
    @pytest.mark.parametrize("split_trajs", [True, False])
    @pytest.mark.parametrize("from_env", [True, False])
    def test_dataset_build(self, task, split_trajs, from_env):
        import d4rl  # noqa: F401
        import gym

        t0 = time.time()
        data = D4RLExperienceReplay(
            task, split_trajs=split_trajs, from_env=from_env, batch_size=2
        )
        sample = data.sample()
        # D4RL environments are registered with gym, not gymnasium
        with set_gym_backend("gym"):
            env = GymWrapper(gym.make(task))
        rollout = env.rollout(2)
        for key in rollout.keys(True, True):
            if "truncated" in key:
                # truncated is missing from static datasets
                continue
            sim = rollout.get(key)
            offline = sample.get(key)
            # assert sim.dtype == offline.dtype, key
            assert sim.shape[-1] == offline.shape[-1], key
        torchrl_logger.info(f"terminated test after {time.time() - t0}s")

    @pytest.mark.parametrize("task", ["walker2d-medium-replay-v2"])
    @pytest.mark.parametrize("split_trajs", [True, False])
    def test_d4rl_iteration(self, task, split_trajs):
        t0 = time.time()
        batch_size = 3
        data = D4RLExperienceReplay(
            task,
            split_trajs=split_trajs,
            from_env=False,
            terminate_on_end=True,
            batch_size=batch_size,
            sampler=SamplerWithoutReplacement(drop_last=True),
        )
        i = 0
        for sample in data:  # noqa: B007
            i += 1
        assert len(data) // i == batch_size
        torchrl_logger.info(f"terminated test after {time.time() - t0}s")


_MINARI_DATASETS = []

MUJOCO_ENVIRONMENTS = [
    "Hopper-v5",
    "Pusher-v4",
    "Humanoid-v5",
    "InvertedDoublePendulum-v5",
    "HalfCheetah-v5",
    "Swimmer-v5",
    "Walker2d-v5",
    "ALE/Ant-v5",
    "Reacher-v5",
]

D4RL_ENVIRONMENTS = [
    "AntMaze_UMaze-v5",
    "AdroitHandPen-v1",
    "AntMaze_Medium-v4",
    "AntMaze_Large_Diverse_GR-v4",
    "AntMaze_Large-v4",
    "AntMaze_Medium_Diverse_GR-v4",
    "PointMaze_OpenDense-v3",
    "PointMaze_UMaze-v3",
    "PointMaze_LargeDense-v3",
    "PointMaze_Medium-v3",
    "PointMaze_UMazeDense-v3",
    "PointMaze_MediumDense-v3",
    "PointMaze_Large-v3",
    "PointMaze_Open-v3",
    "FrankaKitchen-v1",
    "AdroitHandDoor-v1",
    "AdroitHandHammer-v1",
    "AdroitHandRelocate-v1",
]

MUJOCO_ENVIRONMENTS = [
    "Hopper-v5",
    "Pusher-v5",
    "Humanoid-v5",
    "InvertedDoublePendulum-v5",
    "HalfCheetah-v5",
    "Swimmer-v5",
    "Walker2d-v5",
    "Ant-v5",
    "Reacher-v5",
]

D4RL_ENVIRONMENTS = [
    "AntMaze_UMaze-v5",
    "AdroitHandPen-v1",
    "AntMaze_Medium-v4",
    "AntMaze_Large_Diverse_GR-v4",
    "AntMaze_Large-v4",
    "AntMaze_Medium_Diverse_GR-v4",
    "PointMaze_OpenDense-v3",
    "PointMaze_UMaze-v3",
    "PointMaze_LargeDense-v3",
    "PointMaze_Medium-v3",
    "PointMaze_UMazeDense-v3",
    "PointMaze_MediumDense-v3",
    "PointMaze_Large-v3",
    "PointMaze_Open-v3",
    "FrankaKitchen-v1",
    "AdroitHandDoor-v1",
    "AdroitHandHammer-v1",
    "AdroitHandRelocate-v1",
]


def _minari_init() -> tuple[bool, Exception | None]:
    """Initialize Minari datasets list. Returns True if already initialized."""
    global _MINARI_DATASETS  # noqa: F824
    if _MINARI_DATASETS and not all(
        isinstance(x, str) and x.isdigit() for x in _MINARI_DATASETS
    ):
        return True, None  # Already initialized with real dataset names

    if not _has_minari or not _has_gymnasium:
        return False, ImportError("Minari or Gymnasium not found")

    try:
        import minari

        torch.manual_seed(0)

        total_keys = sorted(
            minari.list_remote_datasets(
                latest_version=True, compatible_minari_version=True
            )
        )
        indices = torch.randperm(len(total_keys))[:20]
        keys = [total_keys[idx] for idx in indices]

        assert len(keys) > 5, keys
        _MINARI_DATASETS[:] = keys  # Replace the placeholder values
        return True, None
    except Exception as err:
        return False, err


def get_random_minigrid_datasets():
    """
    Fetch 5 random Minigrid datasets from the Minari server.
    """
    import minari

    all_minigrid = [
        dataset
        for dataset in minari.list_remote_datasets(
            latest_version=True, compatible_minari_version=True
        ).keys()
        if dataset.startswith("minigrid/")
    ]

    # 3 random datasets
    indices = torch.randperm(len(all_minigrid))[:3]
    return [all_minigrid[idx] for idx in indices]


def get_random_atari_envs():
    """
    Fetch 3 random Atari environments using ale_py and torch.
    """
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)

    env_specs = gym.envs.registry.values()
    all_env_ids = [env_spec.id for env_spec in env_specs]
    atari_env_ids = [env_id for env_id in all_env_ids if env_id.startswith("ALE")]
    if len(atari_env_ids) < 3:
        raise RuntimeError("Not enough Atari environments found.")
    indices = torch.randperm(len(atari_env_ids))[:3]
    return [atari_env_ids[idx] for idx in indices]


def custom_minari_init(custom_envs, num_episodes=5):
    """
    Initialize custom Minari datasets for the given environments.
    """
    import gymnasium
    import gymnasium_robotics
    from minari import DataCollector

    gymnasium.register_envs(gymnasium_robotics)

    custom_dataset_ids = []
    for env_id in custom_envs:
        dataset_id = f"{env_id.lower()}/test-custom-local-v1"
        env = gymnasium.make(env_id)
        collector = DataCollector(env)

        for ep in range(num_episodes):
            collector.reset(seed=123 + ep)

            while True:
                action = collector.action_space.sample()
                _, _, terminated, truncated, _ = collector.step(action)
                if terminated or truncated:
                    break

        collector.create_dataset(
            dataset_id=dataset_id,
            algorithm_name="RandomPolicy",
            code_permalink="https://github.com/Farama-Foundation/Minari",
            author="Farama",
            author_email="contact@farama.org",
            eval_env=env_id,
        )
        custom_dataset_ids.append(dataset_id)

    return custom_dataset_ids


def _minari_like_episode(missions: list[bytes], n_actions: int) -> TensorDict:
    """Build one H5-style Minari episode with a NonTensorData mission array."""
    n_obs = n_actions + 1
    if len(missions) != n_obs:
        raise ValueError("missions must cover the reset observation plus each step")
    return TensorDict(
        {
            "actions": torch.zeros(n_actions, 1),
            "rewards": torch.zeros(n_actions),
            "terminations": torch.tensor(
                [False] * (n_actions - 1) + [True], dtype=torch.bool
            ),
            "truncations": torch.zeros(n_actions, dtype=torch.bool),
            "observations": TensorDict(
                {
                    "image": torch.zeros(n_obs, 2, 2, 3, dtype=torch.uint8),
                    "mission": NonTensorData(
                        np.array(missions, dtype=object),
                        batch_size=[n_obs],
                    ),
                },
                batch_size=[n_obs],
            ),
        }
    )


def test_patch_nontensor_data_to_stack_indexes_one_mission_per_step():
    """``NonTensorData`` of a mission array must become a per-step stack."""
    episode = _minari_like_episode(
        [b"pick up a blue box", b"pick up a green key"], n_actions=1
    )
    patched = _patch_nontensor_data_to_stack(episode.clone())
    missions = patched.get(("observations", "mission"))
    assert missions[0].data == b"pick up a blue box"
    assert missions[1].data == b"pick up a green key"


def test_preallocate_nontensor_fields_does_not_alias_next_mission():
    """Current and next mission stacks must be distinct objects (#3105).

    The download fill updates the TED current slice, then the next slice.
    A shared NonTensorStack makes next track current, so missions never shift.
    """
    missions = [b"pick up a blue box", b"pick up a green key", b"open the red door"]
    episode = _minari_like_episode(missions, n_actions=2)
    dest = TensorDict({}, batch_size=[2])
    _preallocate_nontensor_fields(dest, episode, total_steps=2, name_map=_NAME_MATCH)
    current = dest.get(("observation", "mission"))
    nxt = dest.get(("next", "observation", "mission"))
    assert current is not nxt

    patched = _patch_nontensor_data_to_stack(episode.clone())
    dest.get("observation").update_(
        _extract_nontensor_fields(patched.get("observations")[:-1].clone())
    )
    dest.get(("next", "observation")).update_(
        _extract_nontensor_fields(patched.get("observations")[1:].clone())
    )
    assert dest[0]["observation", "mission"] == b"pick up a blue box"
    assert dest[0]["next", "observation", "mission"] == b"pick up a green key"
    assert dest[1]["observation", "mission"] == b"pick up a green key"
    assert dest[1]["next", "observation", "mission"] == b"open the red door"


@pytest.mark.filterwarnings(
    "error:TensorDict.load_memmap is loading a pickled:FutureWarning"
)
@pytest.mark.parametrize("split_trajs", [False, True])
def test_minari_prepared_bytes_missions_load(tmp_path, split_trajs):
    """A prepared Minari dataset whose missions are bytes loads with allow_pickle=True.

    The bytes missions are pickled into the memmap. By default tensordict
    warns about loading them, and refuses to from 0.16 on.
    """
    missions = [b"pick up a blue box", b"pick up a green key", b"open the red door"]
    episode = _minari_like_episode(missions, n_actions=2)
    data = TensorDict({}, batch_size=[2])
    _preallocate_nontensor_fields(data, episode, total_steps=2, name_map=_NAME_MATCH)
    patched = _patch_nontensor_data_to_stack(episode.clone())
    data.get("observation").update_(
        _extract_nontensor_fields(patched.get("observations")[:-1].clone())
    )
    data.get(("next", "observation")).update_(
        _extract_nontensor_fields(patched.get("observations")[1:].clone())
    )
    data["action"] = torch.zeros(2, 1)
    data["next", "done"] = torch.tensor([[False], [True]])
    path = tmp_path / "bytes-missions-v0"
    data.memmap(path)
    assert (path / "observation" / "mission" / "pickle.pkl").exists()
    with open(path / "env_metadata.json", "w") as file:
        json.dump({"observation_space": None, "action_space": None}, file)

    # The default keeps tensordict's: a warning, or a refusal from 0.16 on
    with pytest.raises((FutureWarning, RuntimeError), match="pickle"):
        MinariExperienceReplay(
            "bytes-missions-v0",
            batch_size=2,
            root=tmp_path,
            download=False,
            split_trajs=split_trajs,
        )
    # A cache that the user does not trust is refused
    with pytest.raises(RuntimeError, match="allow_pickle=True"):
        MinariExperienceReplay(
            "bytes-missions-v0",
            batch_size=2,
            root=tmp_path,
            download=False,
            split_trajs=split_trajs,
            allow_pickle=False,
        )
    dataset = MinariExperienceReplay(
        "bytes-missions-v0",
        batch_size=2,
        root=tmp_path,
        download=False,
        split_trajs=split_trajs,
        allow_pickle=True,
    )
    first = dataset[0][0] if split_trajs else dataset[0]
    assert first["observation", "mission"] == b"pick up a blue box"
    assert first["next", "observation", "mission"] == b"pick up a green key"


@pytest.mark.skipif(not _has_minari or not _has_gymnasium, reason="Minari not found")
@pytest.mark.slow
class TestMinari:
    @pytest.mark.parametrize("split", [False, True])
    @pytest.mark.parametrize(
        "dataset_idx",
        # Only use a static upper bound; do not call any function that imports minari globally.
        range(4),
    )
    def test_load(self, dataset_idx, split):
        """
        Test loading from custom datasets for Mujoco and D4RL,
        Minari remote datasets for Minigrid, and random Atari environments.
        """
        import minari

        num_custom_to_select = 4
        custom_envs = MUJOCO_ENVIRONMENTS + D4RL_ENVIRONMENTS

        # Randomly select a subset of custom environments
        indices = torch.randperm(len(custom_envs))[:num_custom_to_select]
        custom_envs_subset = [custom_envs[i] for i in indices]

        num_custom = len(custom_envs_subset)
        try:
            minigrid_datasets = get_random_minigrid_datasets()
        except Exception:
            minigrid_datasets = []
        num_minigrid = len(minigrid_datasets)
        try:
            atari_envs = get_random_atari_envs()
        except Exception:
            atari_envs = []
        num_atari = len(atari_envs)
        total_datasets = num_custom + num_minigrid + num_atari

        if dataset_idx >= total_datasets:
            pytest.skip("Index out of range for available datasets")

        if dataset_idx < num_custom:
            # Custom dataset for Mujoco/D4RL
            custom_dataset_ids = custom_minari_init(
                [custom_envs_subset[dataset_idx]], num_episodes=5
            )
            dataset_id = custom_dataset_ids[0]
            data = MinariExperienceReplay(
                dataset_id=dataset_id,
                split_trajs=split,
                batch_size=32,
                load_from_local_minari=True,
            )
            cleanup_needed = True

        elif dataset_idx < num_custom + num_minigrid:
            # Minigrid datasets from Minari server
            minigrid_idx = dataset_idx - num_custom
            dataset_id = minigrid_datasets[minigrid_idx]
            data = MinariExperienceReplay(
                dataset_id=dataset_id,
                batch_size=32,
                split_trajs=split,
                download="force",
            )
            cleanup_needed = False

        else:
            # Atari environment datasets
            atari_idx = dataset_idx - num_custom - num_minigrid
            env_id = atari_envs[atari_idx]
            custom_dataset_ids = custom_minari_init([env_id], num_episodes=5)
            dataset_id = custom_dataset_ids[0]
            data = MinariExperienceReplay(
                dataset_id=dataset_id,
                split_trajs=split,
                batch_size=32,
                load_from_local_minari=True,
            )
            cleanup_needed = True

        t0 = time.time()
        for i, sample in enumerate(data):
            t1 = time.time()
            torchrl_logger.info(f"sampling time {1000 * (t1 - t0): 4.4f}ms")
            assert data.metadata["action_space"].is_in(sample["action"])
            assert data.metadata["observation_space"].is_in(sample["observation"])
            t0 = time.time()
            if i == 10:
                break

        # Clean up custom datasets after running local dataset tests
        if cleanup_needed:
            minari.delete_dataset(dataset_id=dataset_id)

    @retry(Exception, tries=3, delay=1)
    def test_minari_preproc(self, tmpdir):
        dataset = MinariExperienceReplay(
            "D4RL/pointmaze/large-v2",
            batch_size=32,
            split_trajs=False,
            download="force",
        )

        t = Compose(
            CatTensors(
                in_keys=[
                    ("observation", "observation"),
                    ("info", "qpos"),
                    ("info", "qvel"),
                ],
                out_key="data",
            ),
            CatTensors(
                in_keys=[
                    ("next", "observation", "observation"),
                    ("next", "info", "qpos"),
                    ("next", "info", "qvel"),
                ],
                out_key=("next", "data"),
            ),
        )

        def fn(data):
            return t(data)

        new_storage = dataset.preprocess(
            fn,
            num_workers=2,
            num_chunks=1000,
            mp_start_method="fork",
            num_frames=100,
            dest=tmpdir,
        )
        dataset = ReplayBuffer(storage=new_storage, batch_size=32)
        sample = dataset.sample()
        assert len(dataset) == 100
        assert sample["data"].shape == torch.Size([32, 8])
        assert sample["next", "data"].shape == torch.Size([32, 8])

    @pytest.mark.skipif(
        not _has_minari or not _has_gymnasium, reason="Minari or Gym not available"
    )
    def test_local_minari_dataset_loading(self, tmpdir):
        MINARI_DATASETS_PATH = os.environ.get("MINARI_DATASETS_PATH")
        os.environ["MINARI_DATASETS_PATH"] = str(tmpdir)
        try:
            import gymnasium
            import minari
            from minari import DataCollector

            success, err = _minari_init()
            if not success:
                pytest.skip(f"Failed to initialize Minari datasets: {err}")

            dataset_id = "cartpole/test-local-v1"

            # Create dataset using Gym + DataCollector
            env = gymnasium.make("CartPole-v1")
            env = DataCollector(env, record_infos=True)
            for _ in range(50):
                env.reset(seed=123)
                while True:
                    action = env.action_space.sample()
                    obs, rew, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break

            env.create_dataset(
                dataset_id=dataset_id,
                algorithm_name="RandomPolicy",
                code_permalink="https://github.com/Farama-Foundation/Minari",
                author="Farama",
                author_email="contact@farama.org",
                eval_env="CartPole-v1",
            )

            # Load from local cache
            data = MinariExperienceReplay(
                dataset_id=dataset_id,
                split_trajs=False,
                batch_size=32,
                download=False,
                sampler=SamplerWithoutReplacement(drop_last=True),
                prefetch=2,
                load_from_local_minari=True,
            )

            t0 = time.time()
            for i, sample in enumerate(data):
                t1 = time.time()
                torchrl_logger.info(
                    f"[Local Minari] Sampling time {1000 * (t1 - t0):4.4f} ms"
                )
                assert data.metadata["action_space"].is_in(
                    sample["action"]
                ), "Invalid action sample"
                assert data.metadata["observation_space"].is_in(
                    sample["observation"]
                ), "Invalid observation sample"
                t0 = time.time()
                if i == 10:
                    break

            minari.delete_dataset(dataset_id="cartpole/test-local-v1")
        finally:
            if MINARI_DATASETS_PATH:
                os.environ["MINARI_DATASETS_PATH"] = MINARI_DATASETS_PATH

    @pytest.mark.skipif(
        not _has_minari or not _has_gymnasium, reason="Minari or Gym not available"
    )
    def test_download_load_dataset_path(self, tmp_path, monkeypatch):
        """Regression test for the ``MINARI_DATASETS_PATH`` handling on download.

        ``_download_and_preproc`` downloads the dataset into a temporary directory
        and then calls ``minari.load_dataset`` to read its metadata. Minari
        resolves dataset locations through ``MINARI_DATASETS_PATH``; if that
        variable is restored to a pre-existing value before the ``load_dataset``
        call, Minari looks in the wrong directory and raises ``FileNotFoundError``.

        Here we simulate a remote download by copying a locally-built dataset into
        whatever directory torchrl points Minari at, while ``MINARI_DATASETS_PATH``
        is set to an unrelated, empty cache. This used to fail before the fix.
        """
        import gymnasium
        import minari
        from minari import DataCollector

        dataset_id = "cartpole/test-download-load-v1"

        source_dir = tmp_path / "source"
        monkeypatch.setenv("MINARI_DATASETS_PATH", str(source_dir))
        env = DataCollector(gymnasium.make("CartPole-v1"), record_infos=True)
        for _ in range(5):
            env.reset(seed=123)
            while True:
                _, _, terminated, truncated, _ = env.step(env.action_space.sample())
                if terminated or truncated:
                    break
        env.create_dataset(
            dataset_id=dataset_id,
            algorithm_name="RandomPolicy",
            code_permalink="https://github.com/Farama-Foundation/Minari",
            author="Farama",
            author_email="contact@farama.org",
            eval_env="CartPole-v1",
        )

        empty_cache = tmp_path / "empty_cache"
        empty_cache.mkdir()
        monkeypatch.setenv("MINARI_DATASETS_PATH", str(empty_cache))

        def fake_download_dataset(dataset_id, *args, **kwargs):
            dest = os.environ["MINARI_DATASETS_PATH"]
            shutil.copytree(source_dir, dest, dirs_exist_ok=True)

        monkeypatch.setattr(minari, "download_dataset", fake_download_dataset)

        data = MinariExperienceReplay(
            dataset_id=dataset_id,
            batch_size=32,
            root=str(tmp_path / "torchrl_root"),
            download=True,
        )
        sample = data.sample()
        assert sample.shape[0] == 32

    @pytest.mark.parametrize("split_trajs", [False, True])
    def test_values_match_minari(self, tmp_path, monkeypatch, split_trajs):
        """The buffer holds the values of the Minari dataset (#4899).

        The values are checked when the dataset is prepared, and again when the
        prepared files are read back from disk.
        """
        import gymnasium
        import minari
        from minari import DataCollector

        dataset_id = "cartpole/test-values-v1"
        monkeypatch.setenv("MINARI_DATASETS_PATH", str(tmp_path / "minari"))
        env = DataCollector(gymnasium.make("CartPole-v1"))
        for seed in range(3):
            env.reset(seed=seed)
            terminated = truncated = False
            while not (terminated or truncated):
                # Constant non-zero action: the episodes are short and deterministic
                _, _, terminated, truncated, _ = env.step(1)
        env.create_dataset(dataset_id=dataset_id, eval_env="CartPole-v1")
        episodes = list(minari.load_dataset(dataset_id).iterate_episodes())
        terminated = np.concatenate([ep.terminations for ep in episodes])
        truncated = np.concatenate([ep.truncations for ep in episodes])
        expected = {
            "episode": np.concatenate([[ep.id] * len(ep.actions) for ep in episodes]),
            "observation": np.concatenate([ep.observations[:-1] for ep in episodes]),
            "action": np.concatenate([ep.actions for ep in episodes]),
            ("next", "observation"): np.concatenate(
                [ep.observations[1:] for ep in episodes]
            ),
            ("next", "reward"): np.concatenate([ep.rewards for ep in episodes])[
                :, None
            ],
            ("next", "terminated"): terminated[:, None],
            ("next", "truncated"): truncated[:, None],
            ("next", "done"): (terminated | truncated)[:, None],
        }

        for from_minari in (True, False):
            data = MinariExperienceReplay(
                dataset_id=dataset_id,
                batch_size=32,
                root=tmp_path / "torchrl_root",
                split_trajs=split_trajs,
                download=False,
                load_from_local_minari=from_minari,
            )[:]
            if split_trajs:
                data = data[data["mask"]]
            for key, value in expected.items():
                np.testing.assert_array_equal(
                    data[key].numpy(), value, err_msg=str(key)
                )


@pytest.mark.slow
class TestRoboset:
    def test_load(self):
        selected_dataset = RobosetExperienceReplay.available_datasets[0]
        data = RobosetExperienceReplay(
            selected_dataset,
            batch_size=32,
        )
        t0 = time.time()
        for i, _ in enumerate(data):
            t1 = time.time()
            torchrl_logger.info(f"sampling time {1000 * (t1 - t0): 4.4f}ms")
            t0 = time.time()
            if i == 10:
                break

    def test_roboset_preproc(self, tmpdir):
        dataset = RobosetExperienceReplay(
            "FK1-v4(expert)/FK1_MicroOpenRandom_v2d-v4", batch_size=32, download="force"
        )

        def func(data):
            return data.set("obs_norm", data.get("observation").norm(dim=-1))

        new_storage = dataset.preprocess(
            func,
            num_workers=2,
            num_chunks=1000,
            mp_start_method="fork",
            dest=tmpdir,
            num_frames=100,
        )
        dataset = ReplayBuffer(storage=new_storage, batch_size=32)
        assert len(dataset) == 100
        sample = dataset.sample()
        assert "obs_norm" in sample.keys()


@pytest.mark.slow
class TestVD4RL:
    @pytest.mark.parametrize("image_size", [None, (37, 33)])
    def test_load(self, image_size):
        torch.manual_seed(0)
        datasets = VD4RLExperienceReplay.available_datasets
        for idx in torch.randperm(len(datasets)).tolist()[:4]:
            selected_dataset = datasets[idx]
            data = VD4RLExperienceReplay(
                selected_dataset,
                batch_size=32,
                image_size=image_size,
            )
            t0 = time.time()
            for i, batch in enumerate(data):
                if image_size:
                    assert batch.get("pixels").shape == (32, 3, *image_size)
                    assert batch.get(("next", "pixels")).shape == (32, 3, *image_size)
                else:
                    assert batch.get("pixels").shape[:2] == (32, 3)
                    assert batch.get(("next", "pixels")).shape[:2] == (32, 3)

                assert batch.get("pixels").dtype is torch.float32
                assert batch.get(("next", "pixels")).dtype is torch.float32
                assert (batch.get("pixels") != 0).any()
                assert (batch.get(("next", "pixels")) != 0).any()
                t1 = time.time()
                torchrl_logger.info(f"sampling time {1000 * (t1 - t0): 4.4f}ms")
                t0 = time.time()
                if i == 10:
                    break

    def test_vd4rl_preproc(self, tmpdir):
        torch.manual_seed(0)
        datasets = VD4RLExperienceReplay.available_datasets
        dataset_id = list(datasets)[4]
        dataset = VD4RLExperienceReplay(dataset_id, batch_size=32, download="force")
        func = Compose(
            ToTensorImage(in_keys=["pixels", ("next", "pixels")]),
            GrayScale(in_keys=["pixels", ("next", "pixels")]),
        )
        new_storage = dataset.preprocess(
            func,
            num_workers=2,
            num_chunks=1000,
            mp_start_method="fork",
            dest=tmpdir,
            num_frames=100,
        )
        dataset = ReplayBuffer(storage=new_storage, batch_size=32)
        assert len(dataset) == 100
        sample = dataset.sample()
        assert sample["next", "pixels"].shape == torch.Size([32, 1, 64, 64])


@pytest.mark.slow
class TestAtariDQN:
    @pytest.fixture(scope="class")
    def limit_max_runs(self):
        prev_val = AtariDQNExperienceReplay._max_runs
        AtariDQNExperienceReplay._max_runs = 3
        yield
        AtariDQNExperienceReplay._max_runs = prev_val

    @pytest.mark.parametrize("dataset_id", ["Asterix/1", "Pong/4"])
    @pytest.mark.parametrize(
        "num_slices,slice_len", [[None, None], [None, 8], [2, None]]
    )
    def test_single_dataset(self, dataset_id, slice_len, num_slices, limit_max_runs):
        dataset = AtariDQNExperienceReplay(
            dataset_id, slice_len=slice_len, num_slices=num_slices
        )
        sample = dataset.sample(64)
        for key in (
            ("next", "observation"),
            ("next", "truncated"),
            ("next", "terminated"),
            ("next", "done"),
            ("next", "reward"),
            "observation",
            "action",
            "done",
            "truncated",
            "terminated",
        ):
            assert key in sample.keys(True)
        assert sample.shape == (64,)
        assert sample.get_non_tensor("metadata")["dataset_id"] == dataset_id

    @pytest.mark.parametrize(
        "num_slices,slice_len", [[None, None], [None, 8], [2, None]]
    )
    def test_double_dataset(self, slice_len, num_slices, limit_max_runs):
        dataset_pong = AtariDQNExperienceReplay(
            "Pong/4", slice_len=slice_len, num_slices=num_slices
        )
        dataset_asterix = AtariDQNExperienceReplay(
            "Asterix/1", slice_len=slice_len, num_slices=num_slices
        )
        dataset = ReplayBufferEnsemble(
            dataset_pong, dataset_asterix, sample_from_all=True, batch_size=128
        )
        sample = dataset.sample()
        assert sample.shape == (2, 64)
        assert sample[0].get_non_tensor("metadata")["dataset_id"] == "Pong/4"
        assert sample[1].get_non_tensor("metadata")["dataset_id"] == "Asterix/1"

    @pytest.mark.parametrize("dataset_id", ["Pong/4"])
    def test_atari_preproc(self, dataset_id, tmpdir):
        dataset = AtariDQNExperienceReplay(
            dataset_id,
            slice_len=None,
            num_slices=8,
            batch_size=64,
            num_procs=0,
        )

        t = Compose(
            UnsqueezeTransform(
                dim=-3, in_keys=["observation", ("next", "observation")]
            ),
            Resize(32, in_keys=["observation", ("next", "observation")]),
            RenameTransform(in_keys=["action"], out_keys=["other_action"]),
        )

        def preproc(data):
            return t(data)

        new_storage = dataset.preprocess(
            preproc,
            num_workers=2,
            num_chunks=1000,
            # mp_start_method="fork",
            pbar=True,
            dest=tmpdir,
            num_frames=100,
        )

        dataset = ReplayBuffer(storage=new_storage, batch_size=32)
        assert len(dataset) == 100


@pytest.fixture(scope="class")
def openx_cache_root(tmp_path_factory):
    datasets = pytest.importorskip("datasets")
    source = datasets.load_dataset(
        "jxu124/OpenX-Embodiment", "cmu_stretch", split="train", trust_remote_code=True
    )

    # Reuse the local Arrow data, but give each stream its own iterator and shuffle.
    def load_openx(path, name, *, streaming, split, **kwargs):
        assert (path, name, split) == (
            "jxu124/OpenX-Embodiment",
            "cmu_stretch",
            "train",
        )
        return source.to_iterable_dataset() if streaming else source

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(datasets, "load_dataset", load_openx)
        yield tmp_path_factory.mktemp("openx")


@pytest.mark.parametrize(
    "streaming,shuffle,message",
    [
        (True, True, "replacement=True is not available with streamed datasets"),
        (False, False, "shuffle=False can only be used when replacement=False"),
    ],
)
def test_openx_invalid_replacement(tmp_path, streaming, shuffle, message):
    if not streaming:
        TensorDict({"state": torch.tensor([7])}, [1]).memmap(tmp_path / "fixture")
    with pytest.raises(RuntimeError, match=message):
        OpenXExperienceReplay(
            "fixture",
            root=tmp_path,
            download=False,
            streaming=streaming,
            shuffle=shuffle,
            replacement=True,
            num_slices=1,
        )


@pytest.mark.slow
class TestOpenX:
    @pytest.mark.parametrize(
        "download,padding,shuffle,replacement",
        [
            (True, None, True, True),
            (True, None, True, False),
            (True, None, False, False),
        ]
        + [
            (False, padding, shuffle, False)
            for padding in (None, 0, True, False)
            for shuffle in (True, False)
        ],
    )
    @pytest.mark.parametrize(
        "batch_size,num_slices,slice_len",
        [
            [3000, 2, None],
            [32, 32, None],
            [32, None, 1],
            [3000, None, 1500],
            [None, None, 32],
            [None, None, 1500],
        ],
    )
    def test_openx(
        self,
        openx_cache_root,
        download,
        shuffle,
        replacement,
        padding,
        batch_size,
        num_slices,
        slice_len,
    ):
        torch.manual_seed(0)
        np.random.seed(0)

        streaming = not download
        dataset = OpenXExperienceReplay(
            "cmu_stretch",
            download=download,
            root=openx_cache_root,
            allow_pickle=True,
            streaming=streaming,
            batch_size=batch_size,
            shuffle=shuffle,
            num_slices=num_slices,
            slice_len=slice_len,
            pad=padding,
            replacement=replacement,
        )
        # iterating
        if padding is None and (
            (batch_size is not None and batch_size > 1000)
            or (slice_len is not None and slice_len > 1000)
        ):
            raises_cm = pytest.raises(
                RuntimeError,
                match="The trajectory length (.*) is shorter than the slice length|"
                #       "Some stored trajectories have a length shorter than the slice that was asked for|"
                "Did not find a single trajectory with sufficient length",
            )
            with raises_cm:
                for data in dataset:  # noqa: B007
                    break
            if batch_size is None and slice_len is not None:
                with raises_cm:
                    dataset.sample(2 * slice_len)
                return

        else:
            for data in dataset:  # noqa: B007
                break
            # check data shape
            if batch_size is not None:
                assert data.shape[0] == batch_size
            elif slice_len is not None:
                assert data.shape[0] == slice_len
            if batch_size is not None:
                if num_slices is not None:
                    assert data.get(("next", "done")).sum(-2) == num_slices
                elif streaming:
                    assert (
                        data.get(("next", "done")).sum(-2)
                        == data.get("episode").unique().numel()
                    )

        # sampling
        if batch_size is None:
            if slice_len is not None:
                batch_size = 2 * slice_len
            elif num_slices is not None:
                batch_size = num_slices * 32
            sample = dataset.sample(batch_size)
        else:
            if padding is None and (batch_size > 1000):
                with pytest.raises(
                    RuntimeError,
                    match="Did not find a single trajectory with sufficient length"
                    if not streaming
                    else "The trajectory length (.*) is shorter than the slice length",
                ):
                    sample = dataset.sample()
                return
            else:
                sample = dataset.sample()
                assert sample.shape == (batch_size,)
        if slice_len is not None:
            assert sample.get(("next", "done")).sum() == int(
                batch_size // slice_len
            ), sample.get(("next", "done"))
        elif num_slices is not None:
            assert sample.get(("next", "done")).sum() == num_slices

    def test_openx_preproc(self, tmpdir, openx_cache_root):
        dataset = OpenXExperienceReplay(
            "cmu_stretch",
            download=True,
            root=openx_cache_root,
            allow_pickle=True,
            streaming=False,
            batch_size=64,
            shuffle=True,
            num_slices=8,
            slice_len=None,
        )
        t = Compose(
            Resize(
                64,
                64,
                in_keys=[("observation", "image"), ("next", "observation", "image")],
            ),
            RenameTransform(
                in_keys=[
                    ("observation", "image"),
                    ("next", "observation", "image"),
                    ("observation", "state"),
                    ("next", "observation", "state"),
                ],
                out_keys=["pixels", ("next", "pixels"), "state", ("next", "state")],
            ),
        )

        def fn(data: TensorDict):
            data.unlock_()
            data = data.select(
                "action",
                "done",
                "episode",
                ("next", "done"),
                ("next", "observation"),
                ("next", "reward"),
                ("next", "terminated"),
                ("next", "truncated"),
                "observation",
                "terminated",
                "truncated",
            )
            data = t(data)
            data = data.select(*data.keys(True, True))
            return data

        new_storage = dataset.preprocess(
            CloudpickleWrapper(fn),
            num_workers=2,
            num_chunks=500,
            # mp_start_method="fork",
            dest=tmpdir,
        )
        dataset = ReplayBuffer(storage=new_storage)
        sample = dataset.sample(32)
        assert "observation" not in sample.keys()
        assert "pixels" in sample.keys()
        assert ("next", "pixels") in sample.keys(True)
        assert "state" in sample.keys()
        assert ("next", "state") in sample.keys(True)
        assert sample["pixels"].shape == torch.Size([32, 3, 64, 64])


@pytest.mark.slow
class TestOpenXRemote:
    def test_streaming_slice(self, monkeypatch):
        """Exercise the Hub loader outside the shared local dataset fixture."""
        datasets = pytest.importorskip("datasets")
        # Allow the same OpenX loading script as the fixture on a cold cache.
        monkeypatch.setattr(datasets.config, "HF_DATASETS_TRUST_REMOTE_CODE", True)
        replay = OpenXExperienceReplay(
            "cmu_stretch",
            streaming=True,
            download=False,
            shuffle=False,
            batch_size=4,
            slice_len=4,
        )
        assert isinstance(replay.storage.dataset, datasets.IterableDataset)
        sample = replay.sample()
        assert sample["is_init"].tolist() == [True, False, False, False]
        assert sample["next", "done"].squeeze(-1).tolist() == [
            False,
            False,
            False,
            True,
        ]
        torch.testing.assert_close(
            sample["next", "observation", "state"][:-1],
            sample["observation", "state"][1:],
        )


def _openx_episode(values):
    return {
        "data.pickle": {
            "steps": [
                {
                    "observation": {"state": [value]},
                    "action": [0],
                    "reward": -value,
                    "is_first": i == 0,
                    "is_last": i == len(values) - 1,
                    "is_terminal": i == len(values) - 1,
                }
                for i, value in enumerate(values)
            ]
        }
    }


@pytest.mark.parametrize(
    "download,failure",
    [
        (True, "short_read"),
        ("force", "exception"),
        ("force", "pickle"),
        ("force", "reopen"),
    ],
)
def test_openx_retry_incomplete_download(tmp_path, monkeypatch, download, failure):
    episodes = [_openx_episode([7, 8]), _openx_episode([21, 22])]

    class InterruptedDownload:
        def __init__(self):
            self.passes = 0

        def __iter__(self):
            self.passes += 1
            yield episodes[0]
            if self.passes == 2:
                if failure == "exception":
                    raise OSError("interrupted download")
                return
            yield episodes[1]

    if failure == "pickle":
        for data in episodes:
            for step in data["data.pickle"]["steps"]:
                step["language_instruction"] = b"reach"
    sources = [
        InterruptedDownload() if failure in ("short_read", "exception") else episodes,
        episodes,
    ]
    if download == "force":
        sources.insert(0, [_openx_episode([3, 4])])
    sources = iter(sources)
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda *a, **kw: next(sources)),
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)

    def open_dataset(download, *, allow_pickle=None):
        return OpenXExperienceReplay(
            "test",
            root=tmp_path,
            streaming=False,
            download=download,
            allow_pickle=allow_pickle,
        )

    if download == "force":
        open_dataset(True)
    if failure == "exception":
        with pytest.raises(OSError, match="interrupted download"):
            open_dataset(download)
    elif failure == "reopen":
        load_memmap = TensorDict.load_memmap

        def fail_at_published_path(path, **kwargs):
            if path == tmp_path / "test":
                raise OSError("cannot reopen replacement")
            return load_memmap(path, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(
                TensorDict, "load_memmap", staticmethod(fail_at_published_path)
            )
            with pytest.raises(OSError, match="cannot reopen replacement"):
                open_dataset(download)
    elif failure == "pickle":
        with pytest.raises(RuntimeError, match="Refusing to load pickled"):
            open_dataset(download, allow_pickle=False)
    else:
        with pytest.raises(RuntimeError, match="Expected 4 frames.*wrote 2"):
            open_dataset(download)

    if download == "force":
        old = open_dataset(False)[:]["observation", "state"].flatten().tolist()
        assert old == [3, 4]
    expected = torch.tensor([7, 8, 21, 22])
    for mode in (download, False):
        data = open_dataset(mode, allow_pickle=True)[:]
        torch.testing.assert_close(data["observation", "state"].squeeze(-1), expected)
        torch.testing.assert_close(data["next", "reward"].squeeze(-1), -expected)


@pytest.mark.parametrize("phase", ["backup", "unverified", "published"])
def test_openx_offline_reopen_interrupted_refresh(tmp_path, monkeypatch, phase):
    staging = tmp_path / ".fixture.incomplete"
    previous = staging / "previous"
    observations = torch.tensor([[7], [8]])
    instructions = [b"reach", b"grasp"]
    for path, states, labels in (
        (previous, observations, instructions),
        (staging / "prepared", -observations, instructions[::-1]),
    ):
        TensorDict(
            {
                "observation": {"state": states},
                "instruction": NonTensorStack.from_list(labels),
            },
            [2],
        ).memmap(path)
    (staging / ".torchrl-openx").touch()
    target = tmp_path / "fixture"
    if phase != "backup":
        (staging / "prepared").rename(target)
    if phase == "unverified":
        (staging / "publishing").touch()

    def open_cache(allow_pickle=True):
        return OpenXExperienceReplay(
            "fixture",
            root=tmp_path,
            streaming=False,
            download=False,
            allow_pickle=allow_pickle,
        )

    def readonly_lock(path, *, shared):
        if shared and path.is_file():
            return _openx_cache_lock(path, shared=True)
        raise OSError(errno.EROFS, "read-only filesystem")

    if phase == "unverified":
        (tmp_path / ".fixture.lock").touch()
    expected = -observations if phase == "published" else observations
    labels = instructions[::-1] if phase == "published" else instructions

    def check_data(dataset):
        data = dataset[:]
        torch.testing.assert_close(data["observation", "state"], expected)
        assert [row["instruction"] for row in data] == labels

    with monkeypatch.context() as patch:
        patch.setattr("torchrl.data.datasets.openx._openx_cache_lock", readonly_lock)
        if phase == "unverified":
            with pytest.raises(RuntimeError, match="Refusing to load pickled"):
                open_cache(allow_pickle=False)
        dataset = open_cache()
        check_data(dataset)
        assert previous.is_dir() and target.exists() == (phase != "backup")
        if phase == "unverified":
            saved = pickle.dumps(dataset)

    if phase == "unverified":
        # A writable reader restores the backup before a worker receives it.
        with pytest.raises(RuntimeError, match="Refusing to load pickled"):
            open_cache(allow_pickle=False)
        check_data(pickle.loads(saved))
    check_data(open_cache())
    assert target.is_dir() and not staging.exists()


def test_openx_readonly_open_during_rolled_back_refresh(tmp_path, monkeypatch):
    target = tmp_path / "fixture"
    previous = tmp_path / "previous"
    prepared = tmp_path / "prepared"
    TensorDict({"state": torch.tensor([1])}, [1]).memmap(target)
    TensorDict({"state": torch.tensor([2])}, [1]).memmap(prepared)
    load_memmap = TensorDict.load_memmap

    def deny_lock(*args, **kwargs):
        raise PermissionError(errno.EACCES, "cannot create the cache lock")

    def read_during_refresh(path, **kwargs):
        # The writer publishes and rolls back while the lockless reader is
        # opening the memmap. Both of the reader's directory stats see target.
        with _openx_cache_lock(tmp_path / ".fixture.lock", shared=False):
            target.rename(previous)
            prepared.rename(target)
            try:
                return load_memmap(path, **kwargs)
            finally:
                target.rename(prepared)
                previous.rename(target)

    with monkeypatch.context() as patch:
        patch.setattr("torchrl.data.datasets.openx._openx_cache_lock", deny_lock)
        patch.setattr(TensorDict, "load_memmap", staticmethod(read_during_refresh))
        with pytest.raises(RuntimeError, match="lock appeared"):
            OpenXExperienceReplay(
                "fixture", root=tmp_path, streaming=False, download=False
            )
    replay = OpenXExperienceReplay(
        "fixture", root=tmp_path, streaming=False, download=False
    )
    assert replay[:]["state"].tolist() == [1]


def _openx_exit_during_download(root):
    def download(*args, cache_dir, **kwargs):
        shard = Path(cache_dir) / "interrupted-shard"
        shard.write_bytes(b"partial download")
        (root / "shard-path").write_text(str(shard))
        os._exit(23)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("torchrl.data.datasets.openx._has_datasets", True)
        patch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=download))
        OpenXExperienceReplay("fixture", root=root, download="force")


def test_openx_recovers_interrupted_source_download(tmp_path):
    TensorDict({"state": torch.tensor([7])}, [1]).memmap(tmp_path / "fixture")
    worker = multiprocessing.get_context("spawn").Process(
        target=_openx_exit_during_download, args=(tmp_path,)
    )
    worker.start()
    try:
        worker.join(timeout=60)
        assert worker.exitcode == 23
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
    shard = Path((tmp_path / "shard-path").read_text())
    assert shard.is_file()
    replay = OpenXExperienceReplay(
        "fixture", root=tmp_path, streaming=False, download=False
    )
    assert replay[:]["state"].tolist() == [7]
    assert not shard.parent.exists()


def test_openx_concurrent_readers_and_refresh(tmp_path, monkeypatch):
    target = tmp_path / "fixture"
    TensorDict({"observation": {"state": torch.tensor([7, 8])}}, [2]).memmap(target)
    entered, release, writer_started = Event(), Event(), Event()
    load_memmap = TensorDict.load_memmap

    def read(path, **kwargs):
        if path == target and not entered.is_set():
            entered.set()
            assert release.wait(10)
        return load_memmap(path, **kwargs)

    monkeypatch.setattr(TensorDict, "load_memmap", staticmethod(read))
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda *args, **kwargs: [_openx_episode([1, 2])]),
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)

    @contextmanager
    def observe_lock(path, *, shared):
        if not shared:
            writer_started.set()
        with _openx_cache_lock(path, shared=shared):
            yield

    monkeypatch.setattr("torchrl.data.datasets.openx._openx_cache_lock", observe_lock)

    def observations(download=False):
        replay = OpenXExperienceReplay(
            "fixture", root=tmp_path, streaming=False, download=download
        )
        return replay[:]["observation", "state"].flatten().tolist()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(observations)
        try:
            assert entered.wait(5)
            assert pool.submit(observations).result(timeout=5) == [7, 8]
            writer = pool.submit(observations, "force")
            assert writer_started.wait(5)
            with pytest.raises(FutureTimeout):
                writer.result(timeout=0.2)
        finally:
            release.set()
        assert first.result(timeout=5) == [7, 8]
        assert writer.result(timeout=5) == [1, 2]
    assert observations() == [1, 2]


def _openx_download_on_cache_miss(root, both_missed):
    @contextmanager
    def synchronize_misses(path, *, shared):
        with _openx_cache_lock(path, shared=shared):
            yield
            if shared:
                # Both callers have observed the miss before either can publish.
                both_missed.wait()

    def download(*args, **kwargs):
        (root / "download-started").touch(exist_ok=False)
        return [_openx_episode([7, 8])]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "torchrl.data.datasets.openx._openx_cache_lock", synchronize_misses
        )
        patch.setattr("torchrl.data.datasets.openx._has_datasets", True)
        patch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=download))
        data = OpenXExperienceReplay("fixture", root=root, download=True)[:]
        assert data["observation", "state"].flatten().tolist() == [7, 8]


def test_openx_concurrent_cache_miss_downloads_once(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    both_missed = ctx.Barrier(2, timeout=60)
    other = ctx.Process(
        target=_openx_download_on_cache_miss, args=(tmp_path, both_missed)
    )
    other.start()
    try:
        _openx_download_on_cache_miss(tmp_path, both_missed)
        other.join(timeout=60)
        assert other.exitcode == 0
    finally:
        if other.is_alive():
            other.kill()
        other.join()


def test_openx_force_preserves_symlinked_cache(tmp_path):
    cache = tmp_path / "shared"
    TensorDict({"state": torch.tensor([7])}, [1]).memmap(cache)
    link = tmp_path / "fixture"
    try:
        link.symlink_to(cache.name, target_is_directory=True)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege required")
        raise

    with pytest.raises(FileExistsError, match="symlink"):
        OpenXExperienceReplay("fixture", root=tmp_path, download="force")

    assert link.readlink() == Path(cache.name)
    replay = OpenXExperienceReplay(
        "fixture", root=tmp_path, streaming=False, download=False
    )
    assert replay[:]["state"].tolist() == [7]


def test_openx_preserves_unowned_staging_directory(tmp_path):
    target = tmp_path / "fixture"
    observations = torch.tensor([[1], [2]])
    TensorDict({"observation": {"state": observations}}, [2]).memmap(target)
    staging = tmp_path / ".fixture.incomplete"
    staging.mkdir()
    unrelated = staging / "another-job.txt"
    unrelated.write_text("keep me")

    for mode in (False, True):
        data = OpenXExperienceReplay(
            "fixture", root=tmp_path, streaming=False, download=mode
        )
        torch.testing.assert_close(data[:]["observation", "state"], observations)
        assert unrelated.read_text() == "keep me"

    with pytest.raises(FileExistsError, match="staging directory"):
        OpenXExperienceReplay(
            "fixture", root=tmp_path, streaming=False, download="force"
        )
    assert unrelated.read_text() == "keep me"


def test_openx_streaming_restore_state_dict(monkeypatch):
    def load_dataset(repo, dataset_id, **kwargs):
        return [_openx_episode([7, 8] if dataset_id == "source" else [1, 2])]

    monkeypatch.setitem(
        sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset)
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)
    source = OpenXExperienceReplay("source", streaming=True, shuffle=False)
    restored = OpenXExperienceReplay("other", streaming=True, shuffle=False)
    restored.load_state_dict(source.state_dict())

    assert next(iter(restored))["observation", "state"].flatten().tolist() == [7, 8]


@pytest.mark.parametrize("slice_len,expected_starts", [[3, {0, 1, 2}], [5, {0}]])
def test_openx_streaming_samples_every_window(monkeypatch, slice_len, expected_starts):
    steps = [
        {
            "observation": {"state": [float(i)]},
            "action": [0.0],
            "reward": 0.0,
            "is_first": i == 0,
            "is_last": i == 4,
            "is_terminal": False,
        }
        for i in range(5)
    ]
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(
            load_dataset=lambda *args, **kwargs: [{"data.pickle": {"steps": steps}}]
        ),
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)
    dataset = OpenXExperienceReplay(
        "fake_id", streaming=True, shuffle=False, slice_len=slice_len
    )
    torch.manual_seed(0)
    starts = {
        int(next(iter(dataset))["observation", "state"][0, 0]) for _ in range(100)
    }
    assert starts == expected_starts


def test_openx_streaming_sample_requires_slices(monkeypatch):
    steps = [
        {
            "observation": {"state": [float(i)]},
            "action": [0.0],
            "reward": 0.0,
            "is_first": i == 0,
            "is_last": i == 4,
            "is_terminal": False,
        }
        for i in range(5)
    ]
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(
            load_dataset=lambda *args, **kwargs: [{"data.pickle": {"steps": steps}}]
        ),
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)
    with pytest.raises(ValueError, match="requires num_slices or slice_len"):
        OpenXExperienceReplay("fake_id", streaming=True, shuffle=False, batch_size=4)
    dataset = OpenXExperienceReplay("fake_id", streaming=True, shuffle=False)
    with pytest.raises(ValueError, match="requires num_slices or slice_len"):
        dataset.sample(4)
    # iterating over whole trajectories still works without slices
    assert next(iter(dataset)).shape == torch.Size([5])


@pytest.mark.parametrize("mode", ["iterate", "sample"])
def test_openx_streaming_pad_value_fills_only_data(monkeypatch, mode):
    steps = [
        {
            "observation": {"state": [float(i + 1)]},
            "action": [float(i + 1)],
            "reward": float(i == 2),
            "discount": 1.0,
            "is_first": i == 0,
            "is_last": i == 2,
            "is_terminal": i == 2,
        }
        for i in range(3)
    ]
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(
            load_dataset=lambda *args, **kwargs: [{"data.pickle": {"steps": steps}}]
        ),
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)
    if mode == "iterate":
        dataset = OpenXExperienceReplay(
            "fake_id", streaming=True, shuffle=False, slice_len=5, pad=-1.0
        )
        data = next(iter(dataset))
    else:
        dataset = OpenXExperienceReplay(
            "fake_id",
            streaming=True,
            shuffle=False,
            batch_size=5,
            slice_len=5,
            pad=-1.0,
        )
        data = dataset.sample()
    assert data["observation", "state"].squeeze(-1).tolist() == [1, 2, 3, -1, -1]
    assert data["action"].squeeze(-1).tolist() == [1, 2, 3, -1, -1]
    # the padding steps are not episode starts, terminal steps or rewards
    assert data["is_init"].tolist() == [True, False, False, False, False]
    for key in ("done", "terminated"):
        flags = data["next", key].squeeze(-1).tolist()
        assert flags == [False, False, True, False, False]
    assert not data["next", "truncated"].any()
    assert data["next", "reward"].squeeze(-1).tolist() == [0, 0, 1, 0, 0]
    assert data["discount"].tolist() == [1, 1, 1, 0, 0]


@pytest.mark.parametrize("mode", ["iterate", "sample", "download"])
def test_openx_keeps_one_final_step(monkeypatch, tmp_path, mode):
    # berkeley_autolab_ur5 / taco_play style: the last step repeats the one
    # before it and both are flagged is_last, with the reward on the first
    repeated_end = [
        {
            "observation": {"state": [float(min(i, 2))]},
            "action": [float(min(i, 2))],
            "reward": float(i == 2),
            "is_first": i == 0,
            "is_last": i >= 2,
            "is_terminal": i >= 2,
        }
        for i in range(4)
    ]
    # cmu_stretch style: the reward is on the only is_last step
    single_end = [
        {
            "observation": {"state": [float(i)]},
            "action": [float(i)],
            "reward": float(i == 2),
            "is_first": i == 0,
            "is_last": i == 2,
            "is_terminal": i == 2,
        }
        for i in range(3)
    ]
    # ucsd_pick_and_place style: is_last is set once, before the end
    early_last = [
        {
            "observation": {"state": [float(i)]},
            "action": [float(i)],
            "reward": 0.0,
            "is_first": i == 0,
            "is_last": i == 1,
            "is_terminal": i == 1,
        }
        for i in range(3)
    ]
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(
            load_dataset=lambda *args, **kwargs: [
                {"data.pickle": {"steps": steps}}
                for steps in (repeated_end, single_end, early_last)
            ]
        ),
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)
    if mode == "iterate":
        dataset = OpenXExperienceReplay("fake_id", streaming=True, shuffle=False)
        samples = [torch.cat(list(iter(dataset)))]
    elif mode == "sample":
        dataset = OpenXExperienceReplay(
            "fake_id", streaming=True, shuffle=False, batch_size=9, slice_len=3
        )
        torch.manual_seed(0)
        samples = [dataset.sample() for _ in range(20)]
    else:
        dataset = OpenXExperienceReplay("fake_id", download=True, root=tmp_path)
        samples = [dataset[:]]
    terminated = [False, False, True] * 2 + [False, True, False]
    for data in samples:
        assert data["observation", "state"].squeeze(-1).tolist() == [0, 1, 2] * 3
        # the kept final step takes its next observation from the dropped copy
        next_state = data["next", "observation", "state"].squeeze(-1).tolist()
        assert next_state == [1, 2, 2] + [1, 2, 0] * 2
        assert data["next", "terminated"].squeeze(-1).tolist() == terminated
        if mode != "sample":
            # sampled slices are also marked done (truncated) at their end
            assert data["next", "done"].squeeze(-1).tolist() == terminated
        assert data["next", "reward"].squeeze(-1).tolist() == [0, 0, 1] * 2 + [0] * 3


@pytest.mark.parametrize("mode", ["iterate", "sample"])
def test_openx_streaming_slices_start_with_is_init(monkeypatch, mode):
    episode = _openx_episode(list(range(10)))
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda *args, **kwargs: [episode]),
    )
    monkeypatch.setattr("torchrl.data.datasets.openx._has_datasets", True)
    dataset = OpenXExperienceReplay(
        "fake_id",
        streaming=True,
        shuffle=False,
        slice_len=4,
        batch_size=4 if mode == "sample" else None,
    )
    torch.manual_seed(0)
    window = dataset.sample() if mode == "sample" else next(iter(dataset))
    # the window starts mid-episode
    assert window["observation", "state"][0, 0] > 0
    assert window["is_init"].tolist() == [True, False, False, False]


@pytest.mark.skipif(not _has_sklearn, reason="Scikit-learn not found")
@pytest.mark.parametrize(
    "dataset",
    [
        # "adult_num", # 1226: Expensive to test
        # "adult_onehot", # 1226: Expensive to test
        "mushroom_num",
        "mushroom_onehot",
        # "covertype",  # 1226: Expensive to test
        "shuttle",
        "magic",
    ],
)
@pytest.mark.slow
class TestOpenML:
    @pytest.fixture(autouse=True)
    def _patch_openml_data(self, monkeypatch, tmp_path):
        """Use deterministic local data instead of querying OpenML in CI tests."""

        def _get_data(cls, dataset_name):
            dataset_seed = sum(map(ord, dataset_name))
            generator = torch.Generator().manual_seed(dataset_seed)
            num_rows = 5000
            num_features = 8
            num_classes = 3
            x = torch.randn(
                num_rows, num_features, dtype=torch.float64, generator=generator
            )
            y = torch.randint(num_classes, (num_rows,), generator=generator)
            return TensorDict({"X": x, "y": y}, [num_rows])

        monkeypatch.setattr(OpenMLExperienceReplay, "_get_data", classmethod(_get_data))
        monkeypatch.setattr(
            "torchrl.data.datasets.openml._get_root_dir",
            lambda name: tmp_path / name,
        )

    @pytest.mark.parametrize("batch_size", [(), (2,), (2, 3)])
    def test_env(self, dataset, batch_size):
        env = OpenMLEnv(dataset, batch_size=batch_size)
        td = env.reset()
        assert td.shape == torch.Size(batch_size)
        td = env.rand_step(td)
        assert td.shape == torch.Size(batch_size)
        assert "index" not in td.keys()
        check_env_specs(env)

    def test_data(self, dataset):
        data = OpenMLExperienceReplay(
            dataset,
            batch_size=2048,
            transform=Compose(
                RenameTransform(["X"], ["observation"]),
                DoubleToFloat(["observation"]),
            ),
        )
        # check that dataset eventually runs out
        for i, _ in enumerate(data):  # noqa: B007
            continue
        assert len(data) // 2048 in (i, i - 1)


class TestLeRobotExperienceReplay:
    @staticmethod
    def _columns(n_ep=2, ep_len=4, state_dim=7, action_dim=7):
        n = n_ep * ep_len
        return {
            "observation.state": torch.randn(n, state_dim),
            "observation.images.top": torch.randint(
                0, 255, (n, 3, 8, 8), dtype=torch.uint8
            ),
            "action": torch.randn(n, action_dim),
            "episode_index": torch.arange(n_ep).repeat_interleave(ep_len),
            "frame_index": torch.arange(n) % ep_len,
            "task": ["pick the cube"] * (n // 2) + ["place the cube"] * (n - n // 2),
            "next.reward": torch.zeros(n, 1),
        }

    def test_columns_to_tensordict(self):
        td = lerobot_columns_to_tensordict(self._columns())
        assert td["observation", "state"].shape == torch.Size([8, 7])
        assert td["observation", "image", "top"].shape == torch.Size([8, 3, 8, 8])
        assert td["action"].shape == torch.Size([8, 7])
        assert td["episode"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
        assert td["next", "reward"].shape == torch.Size([8, 1])
        assert td.get("language_instruction").tolist()[0] == "pick the cube"

    def test_multi_camera_mapping(self):
        cols = {
            "observation.images.top": torch.zeros(2, 3, 4, 4),
            "observation.images.wrist": torch.zeros(2, 3, 4, 4),
            "action": torch.zeros(2, 7),
            "episode_index": torch.zeros(2, dtype=torch.long),
        }
        td = lerobot_columns_to_tensordict(cols)
        keys = set(td.keys(include_nested=True, leaves_only=True))
        assert ("observation", "image", "top") in keys
        assert ("observation", "image", "wrist") in keys

    def test_custom_key_map(self):
        cols = {
            "act": torch.zeros(3, 2),
            "episode_index": torch.zeros(3, dtype=torch.long),
        }
        td = lerobot_columns_to_tensordict(cols, key_map={"act": "action"})
        assert td["action"].shape == torch.Size([3, 2])

    def test_from_columns_sample_windows(self):
        rb = LeRobotExperienceReplay.from_columns(
            self._columns(n_ep=2, ep_len=4), slice_len=4, batch_size=8
        )
        sample = rb.sample()
        assert sample.numel() == 8
        windows = sample.reshape(2, 4)
        # slices never cross trajectory boundaries
        for i in range(2):
            ep = windows["episode"][i]
            assert (ep == ep[0]).all()
        assert sample.get("language_instruction") is not None

    def test_download_requires_hf_packages(self, tmp_path, monkeypatch):
        import torchrl.data.datasets.lerobot as lerobot_module

        monkeypatch.setattr(lerobot_module, "_has_datasets", False)
        with pytest.raises(ImportError, match="datasets"):
            LeRobotExperienceReplay("fake/repo", root=str(tmp_path), download=True)

    def test_next_keys_get_trailing_singleton(self):
        # TED convention: per-step signals under "next" carry a trailing
        # singleton dim (SliceSampler combines them with its own [batch, 1]
        # truncated flag), while index-like columns stay 1-D.
        td = lerobot_columns_to_tensordict(
            {
                "next.done": torch.zeros(4, dtype=torch.bool),
                "next.reward": torch.zeros(4),
                "episode_index": torch.zeros(4, dtype=torch.long),
            }
        )
        assert td["next", "done"].shape == torch.Size([4, 1])
        assert td["next", "reward"].shape == torch.Size([4, 1])
        assert td["episode"].shape == torch.Size([4])

    @staticmethod
    def _snapshot(major_version, info, episodes):
        from torchrl.data.datasets.lerobot import _LeRobotSnapshot

        snap = _LeRobotSnapshot.__new__(_LeRobotSnapshot)
        snap.root = Path("/data")
        snap.info = info
        snap.fps = float(info.get("fps", 10))
        snap.major_version = major_version
        snap.episodes = episodes
        return snap

    def test_video_segments_v3_grouping(self):
        # v3: episodes are concatenated back-to-back inside shared files; the
        # segments group consecutive episodes per file and sum their lengths
        snap = self._snapshot(
            3,
            {
                "fps": 10,
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            },
            [
                {
                    "episode_index": ep,
                    "length": length,
                    "videos/cam/chunk_index": 0,
                    "videos/cam/file_index": file,
                    "videos/cam/from_timestamp": start,
                }
                for ep, (length, file, start) in enumerate(
                    [(10, 0, 0.0), (20, 0, 1.0), (5, 1, 0.0)]
                )
            ],
        )
        paths, counts = snap.video_segments("cam")
        assert counts == [30, 5]
        assert paths == [
            str(Path("/data/videos/cam/chunk-000/file-000.mp4")),
            str(Path("/data/videos/cam/chunk-000/file-001.mp4")),
        ]

    def test_rehydrate_next_obs(self):
        columns = {
            "observation.state": torch.arange(8, dtype=torch.float32).view(8, 1),
            "action": torch.zeros(8, 2),
            "episode_index": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
            "frame_index": torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]),
            "task": ["t"] * 8,
        }
        rb = LeRobotExperienceReplay.from_columns(
            columns, slice_len=4, batch_size=8, rehydrate=True
        )
        # the invariant must hold on every draw, whichever episodes the
        # sampler picks: a position mirrors its successor iff the successor is
        # the true next step (same episode AND consecutive frame counter)
        for _ in range(20):
            sample = rb.sample()
            state = sample["observation", "state"].squeeze(-1)
            next_state = sample["next", "observation", "state"].squeeze(-1)
            episode = sample["episode"]
            frame = sample["frame"]
            consecutive = (episode[1:] == episode[:-1]) & (frame[1:] == frame[:-1] + 1)
            assert (next_state[:-1][consecutive] == state[1:][consecutive]).all()
            assert next_state[:-1][~consecutive].isnan().all()
            assert next_state[-1].isnan()

    def test_rehydrate_splice_is_filled(self):
        # a single episode guarantees back-to-back slices of the same episode:
        # the splice position must be filled (frame counter check), not given
        # the first row of the following slice
        columns = {
            "observation.state": torch.arange(8, dtype=torch.float32).view(8, 1),
            "episode_index": torch.zeros(8, dtype=torch.long),
            "frame_index": torch.arange(8),
            "task": ["t"] * 8,
        }
        rb = LeRobotExperienceReplay.from_columns(
            columns, slice_len=4, batch_size=8, rehydrate=True
        )
        for _ in range(20):
            sample = rb.sample()
            state = sample["observation", "state"].squeeze(-1)
            next_state = sample["next", "observation", "state"].squeeze(-1)
            frame = sample["frame"]
            splice = frame[4] != frame[3] + 1
            if splice:
                assert next_state[3].isnan()
            else:
                assert next_state[3] == state[4]
            assert next_state[7].isnan()

    def test_rehydrate_requires_episode(self):
        columns = {
            "observation.state": torch.zeros(4, 1),
            "task": ["t"] * 4,
        }
        with pytest.raises(ValueError, match="episode"):
            LeRobotExperienceReplay.from_columns(columns, batch_size=4, rehydrate=True)

    def test_rehydrate_integer_fill(self):
        # integer leaves (e.g. uint8 frames) cannot hold NaN: they are
        # zero-filled at slice boundaries instead
        columns = {
            "observation.state": torch.zeros(8, 1),
            "observation.images.cam": torch.arange(1, 9, dtype=torch.uint8)
            .view(8, 1, 1, 1)
            .expand(8, 3, 2, 2)
            .clone(),
            "episode_index": torch.zeros(8, dtype=torch.long),
            "frame_index": torch.arange(8),
            "task": ["t"] * 8,
        }
        rb = LeRobotExperienceReplay.from_columns(
            columns, slice_len=8, batch_size=8, rehydrate=True
        )
        sample = rb.sample()
        img = sample["observation", "image", "cam"]
        next_img = sample["next", "observation", "image", "cam"]
        assert next_img.dtype == torch.uint8
        assert (next_img[:-1] == img[1:]).all()
        assert (next_img[-1] == 0).all()
        assert sample["next", "observation", "state"][-1].isnan().all()

    def test_rehydrate_skips_undecoded_refs(self):
        # an undecoded video reference cannot be shifted: it is skipped (with
        # a warning) while the tensor observations are still re-hydrated
        ref = VideoClipRef.from_files(["/tmp/fake.mp4"], num_frames_per_file=[8])
        columns = {
            "observation.state": torch.arange(8, dtype=torch.float32).view(8, 1),
            "observation.images.cam": ref,
            "episode_index": torch.zeros(8, dtype=torch.long),
            "frame_index": torch.arange(8),
            "task": ["t"] * 8,
        }
        rb = LeRobotExperienceReplay.from_columns(
            columns, slice_len=8, batch_size=8, rehydrate=True, decode_video=False
        )
        sample = rb.sample()
        assert ("next", "observation", "state") in sample.keys(True, True)
        assert sample.get(("next", "observation", "image"), None) is None

    def test_video_segments_v2_per_episode(self):
        # v2.x: one video file per episode, chunked by episode index
        snap = self._snapshot(
            2,
            {
                "fps": 10,
                "chunks_size": 2,
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            },
            [
                {"episode_index": 0, "length": 3},
                {"episode_index": 1, "length": 4},
                {"episode_index": 2, "length": 5},
            ],
        )
        paths, counts = snap.video_segments("cam")
        assert counts == [3, 4, 5]
        assert paths[0] == str(Path("/data/videos/chunk-000/cam/episode_000000.mp4"))
        assert paths[2] == str(Path("/data/videos/chunk-001/cam/episode_000002.mp4"))

    def test_load_missing_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="not found"):
            LeRobotExperienceReplay("fake/repo", root=str(tmp_path), download=False)

    def test_mixed_list_column_raises(self):
        with pytest.raises(ValueError, match="mixes strings"):
            lerobot_columns_to_tensordict(
                {"x": ["a", 1, "c"], "episode_index": [0, 0, 0]}
            )

    def test_from_columns_is_disk_free(self, tmp_path):
        target = tmp_path / "should_not_be_created"
        LeRobotExperienceReplay.from_columns(
            self._columns(), slice_len=4, batch_size=8, root=str(target)
        )
        assert not target.exists()

    def test_video_clip_ref_column_passthrough(self):
        # A VideoClipRef column flows through to the canonical image key and, with
        # decode_video=False, is sampled lazily (no decoding, no torchcodec needed).
        n = 8
        cols = {
            "observation.images.top": VideoClipRef(
                "dummy.mp4", frame_index=torch.arange(n)
            ),
            "action": torch.randn(n, 7),
            "episode_index": torch.zeros(n, dtype=torch.long),
        }
        td = lerobot_columns_to_tensordict(cols)
        assert isinstance(td.get(("observation", "image", "top")), VideoClipRef)
        rb = LeRobotExperienceReplay.from_columns(
            cols, slice_len=4, batch_size=8, decode_video=False
        )
        sample = rb.sample()
        ref = sample.get(("observation", "image", "top"))
        assert isinstance(ref, VideoClipRef)
        assert ref.shape == torch.Size([8])

    @pytest.mark.skipif(not _has_torchcodec, reason="requires torchcodec")
    def test_video_decode_on_sample(self, tmp_path):
        # End-to-end: a synthetic MP4 is referenced lazily, and decode_video=True
        # (default) decodes the sampled frames on rb.sample().
        from torchcodec.encoders import VideoEncoder

        n, h, w = 8, 16, 16
        frames = torch.arange(n, dtype=torch.uint8).reshape(n, 1, 1, 1)
        frames = frames.expand(n, 3, h, w).contiguous()
        path = str(tmp_path / "clip.mp4")
        VideoEncoder(frames=frames, frame_rate=10).to_file(path)
        cols = {
            "observation.images.top": VideoClipRef.from_file(path),
            "action": torch.randn(n, 7),
            "episode_index": torch.zeros(n, dtype=torch.long),
        }
        rb = LeRobotExperienceReplay.from_columns(cols, slice_len=4, batch_size=8)
        sample = rb.sample()
        decoded = sample.get(("observation", "image", "top"))
        assert torch.is_tensor(decoded)
        assert decoded.shape == torch.Size([8, 3, h, w])
        assert decoded.dtype == torch.uint8


@pytest.mark.skipif(not _has_lerobot_dataset, reason="requires torchrl[lerobot]")
class TestLeRobotDatasetAdapter:
    @staticmethod
    def _source():
        return TensorDict(
            {
                ("robot", "state"): torch.arange(18, dtype=torch.float32).reshape(6, 3),
                "action": torch.arange(12, dtype=torch.float32).reshape(6, 2),
                ("next", "reward"): (
                    torch.arange(6, dtype=torch.float64) + 0.123456789
                )[:, None],
                ("next", "done"): torch.tensor([False, False, True] * 2)[:, None],
                "joint_ids": torch.arange(12, dtype=torch.int16).reshape(6, 2),
                ("collector", "episode"): torch.tensor([0, 0, 0, 1, 1, 1]),
                ("collector", "step"): torch.tensor([0, 1, 2, 0, 1, 2]),
            },
            [6],
        )

    @staticmethod
    def _adapter(root, **kwargs):
        return LeRobotDatasetAdapter(
            repo_id="local/test",
            root=root,
            fps=10,
            features={
                "observation.state": {"dtype": "float32", "shape": (3,)},
                "action": {"dtype": "float32", "shape": (2,)},
                "next.reward": {"dtype": "float64", "shape": (1,)},
                "next.done": {"dtype": "bool", "shape": (1,)},
                "joint_ids": {"dtype": "int16", "shape": (2,)},
            },
            key_map={
                "observation.state": ("robot", "state"),
                "episode_index": ("collector", "episode"),
                "frame_index": ("collector", "step"),
            },
            task="Perform the task.",
            batch_size=2,
            **kwargs,
        )

    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    @pytest.mark.parametrize("camera", [False, True])
    def test_mixed_dtypes_rejected_before_collation(self, tmp_path, batch_size, camera):
        rows = []
        for index in range(3):
            dtype = (
                (torch.uint8 if index % 2 == 0 else torch.float32)
                if camera
                else (torch.float64 if index % 2 == 0 else torch.int64)
            )
            value = (
                torch.ones(3, 4, 4, dtype=dtype)
                if camera
                else torch.tensor(
                    [2**53 + 1 if dtype == torch.int64 else 0.5], dtype=dtype
                )
            )
            rows.append(
                TensorDict(
                    {
                        ("sensor", "value"): value,
                        "episode": torch.tensor(0),
                        "frame": torch.tensor(index),
                    },
                    [],
                )
            )
        adapter = LeRobotDatasetAdapter(
            repo_id="local/mixed",
            root=tmp_path / "dataset",
            fps=10,
            features={
                "value": {
                    "dtype": "image" if camera else "float64",
                    "shape": (3, 4, 4) if camera else (1,),
                }
            },
            key_map={"value": ("sensor", "value")},
            task="Inspect the sensor.",
            batch_size=batch_size,
        )
        with pytest.raises(ValueError, match="dtype"):
            adapter.to_external(rows)

    @pytest.mark.parametrize("episode_length", [2, 4])
    def test_reused_batched_buffer_is_snapshotted(self, tmp_path, episode_length):
        class ReusedRows(Dataset):
            def __init__(self):
                self.buffer = torch.empty(2, 1)

            def __len__(self):
                return 4

            def __getitem__(self, index):
                return TensorDict(
                    {
                        "action": torch.tensor([float(index)]),
                        "episode": torch.tensor(index // episode_length),
                        "frame": torch.tensor(index % episode_length),
                        "instruction": "go",
                    },
                    [],
                )

            def __getitems__(self, indices):
                self.buffer[:, 0] = torch.tensor(indices)
                index = torch.tensor(indices)
                return TensorDict(
                    {
                        "action": self.buffer,
                        "episode": index // episode_length,
                        "frame": index % episode_length,
                        "instruction": MetaData("go"),
                    },
                    [2],
                )

        adapter = LeRobotDatasetAdapter(
            repo_id="local/reused",
            root=tmp_path / "dataset",
            fps=10,
            features={"action": {"dtype": "float32", "shape": (1,)}},
            task_key="instruction",
            batch_size=2,
        )
        native = adapter.to_external(ReusedRows())
        assert native.hf_dataset.with_format(None)[:]["action"] == [0.0, 1.0, 2.0, 3.0]
        assert [native[i]["task"] for i in range(4)] == ["go"] * 4

    def test_unexported_fields_do_not_affect_collation(self, tmp_path):
        rows = [
            TensorDict(
                {
                    "action": torch.tensor([float(i)]),
                    "episode": torch.tensor(0),
                    "frame": torch.tensor(i),
                    f"unused_{i}": torch.zeros(i + 1),
                },
                [],
            )
            for i in range(3)
        ]
        adapter = LeRobotDatasetAdapter(
            repo_id="local/selected",
            root=tmp_path / "dataset",
            fps=10,
            features={"action": {"dtype": "float32", "shape": (1,)}},
            task="Move the object.",
            batch_size=3,
        )
        imported = adapter.from_external(adapter.to_external(rows))
        assert [imported[i]["action"].item() for i in range(3)] == [0, 1, 2]
        assert all(
            not any(key.startswith("unused_") for key in imported[i].keys())
            for i in range(3)
        )

    @pytest.mark.parametrize(
        "dtype",
        [
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float16",
            "float32",
            "float64",
        ],
    )
    def test_numeric_dtypes(self, tmp_path, dtype):
        numpy_dtype = np.dtype(dtype)
        if dtype == "uint64":
            values = [0, 2**32 + 1]
        elif numpy_dtype.kind in "iu":
            limits = np.iinfo(numpy_dtype)
            values = [limits.min, limits.max]
        elif dtype == "bool":
            values = [False, True]
        else:
            values = [0.0, 1.123456789012345]
        source = TensorDict(
            {
                "action": torch.tensor(values, dtype=getattr(torch, dtype)).reshape(
                    2, 1
                ),
                "episode": torch.zeros(2, dtype=torch.int64),
                "frame": torch.arange(2),
            },
            [2],
        )
        adapter = LeRobotDatasetAdapter(
            repo_id="local/dtypes",
            root=tmp_path / "dataset",
            fps=10,
            features={"motor-position": {"dtype": dtype, "shape": (1,)}},
            key_map={"motor-position": "action"},
            task="Move the object.",
        )
        native = adapter.to_external(TensorStorage(source).as_dataset())
        assert native.features["motor-position"]["dtype"] == dtype
        np.testing.assert_equal(
            np.asarray(
                native.hf_dataset.with_format(None)[:]["motor-position"],
                dtype=numpy_dtype,
            ),
            source["action"].numpy().squeeze(-1),
        )
        imported = adapter.from_external(native)
        for i in range(2):
            torch.testing.assert_close(
                imported[i]["action"], native[i]["motor-position"], rtol=0, atol=0
            )

    @pytest.mark.parametrize(
        "shape", [(2,), (2, 2), (2, 1, 2), (1, 2, 1, 2), (1, 1, 2, 1, 2)]
    )
    def test_numeric_shapes(self, tmp_path, shape):
        values = torch.arange(2 * int(np.prod(shape)), dtype=torch.float64).reshape(
            2, *shape
        )
        source = TensorDict(
            {
                "action": values,
                "episode": torch.zeros(2, dtype=torch.int64),
                "frame": torch.arange(2),
            },
            [2],
        )
        adapter = LeRobotDatasetAdapter(
            repo_id="local/shapes",
            root=tmp_path / "dataset",
            fps=10,
            features={"action": {"dtype": "float64", "shape": shape}},
            task="Move the object.",
        )
        native = adapter.to_external(TensorStorage(source).as_dataset())
        np.testing.assert_equal(
            np.asarray(
                native.hf_dataset.with_format(None)[:]["action"], dtype=np.float64
            ),
            values.numpy(),
        )
        imported = adapter.from_external(native)
        for i in range(2):
            torch.testing.assert_close(
                imported[i]["action"], native[i]["action"], rtol=0, atol=0
            )

    @pytest.mark.parametrize(
        "kind",
        [
            "bfloat16",
            "sparse",
            "quantized",
            "unbatched",
            "unbatched-batched",
            pytest.param(
                "float8",
                marks=pytest.mark.skipif(
                    not hasattr(torch, "float8_e4m3fn"), reason="requires float8"
                ),
            ),
        ],
    )
    def test_unsupported_tensor_errors_name_feature(self, tmp_path, kind):
        if kind == "bfloat16":
            value = torch.ones(1, dtype=torch.bfloat16)
        elif kind == "sparse":
            value = torch.ones(1).to_sparse()
        elif kind == "quantized":
            value = torch.quantize_per_tensor(torch.ones(1), 0.1, 0, torch.quint8)
        elif kind.startswith("unbatched"):
            value = UnbatchedTensor(torch.ones(1))
        else:
            value = torch.ones(1).to(torch.float8_e4m3fn)
        source = TensorDict(
            {
                ("motor", "value"): value,
                "episode": torch.tensor(0),
                "frame": torch.tensor(0),
            },
            [],
        )
        adapter = LeRobotDatasetAdapter(
            repo_id="local/unsupported",
            root=tmp_path / "dataset",
            fps=10,
            features={"action": {"dtype": "float32", "shape": (1,)}},
            key_map={"action": ("motor", "value")},
            task="Move the motor.",
        )
        dataset = (
            StorageDataset(TensorStorage(source.unsqueeze(0)), share_memory=False)
            if kind == "unbatched-batched"
            else [source]
        )
        with pytest.raises(TypeError, match="action"):
            adapter.to_external(dataset)

    @pytest.mark.parametrize(
        "dtype,values",
        [("float64", [float("nan"), 1.000000000001]), ("uint64", [1, 2**32 + 1])],
    )
    def test_import_native_numeric_features(self, tmp_path, dtype, values):
        native = LeRobotDataset.create(
            repo_id="local/native",
            root=tmp_path / "dataset",
            fps=10,
            features={"action": {"dtype": dtype, "shape": (1,)}},
            video_backend="pyav",
        )
        for value in values:
            native.add_frame({"action": np.array([value], dtype=dtype), "task": "go"})
        native.save_episode()
        native.finalize()
        imported = LeRobotDatasetAdapter().from_external(native)
        for i in range(len(native)):
            torch.testing.assert_close(
                imported[i]["action"],
                native[i]["action"],
                rtol=0,
                atol=0,
                equal_nan=True,
            )

    @pytest.mark.parametrize("storage_cls", [LazyTensorStorage, ListStorage])
    def test_ordered_export_roundtrip_and_independence(self, tmp_path, storage_cls):
        source = self._source()
        replay = ReplayBuffer(storage=storage_cls(6))
        replay.extend(source[torch.tensor([5, 2, 4, 0, 1, 3])])
        adapter: ReplayDatasetAdapter = self._adapter(tmp_path / "dataset")
        native = replay.export(
            adapter,
            trajectory_key=("collector", "episode"),
            step_key=("collector", "step"),
        )
        replay.extend(source.clone().zero_())
        # Reopen from disk to verify parquet footers and episode metadata.
        loaded = type(native)(
            repo_id="local/test", root=native.root, video_backend="pyav"
        )
        assert loaded.num_episodes == 2
        assert loaded.meta.total_frames == 6
        imported = adapter.from_external(loaded)
        batch = next(
            iter(DataLoader(imported, batch_size=6, collate_fn=tensordict_collate))
        )
        raw = loaded.hf_dataset.with_format(None)[:]
        for name, key in {
            "observation.state": ("robot", "state"),
            "action": "action",
            "next.reward": ("next", "reward"),
            "next.done": ("next", "done"),
            "joint_ids": "joint_ids",
        }.items():
            np.testing.assert_equal(
                np.asarray(raw[name]).reshape(source[key].shape), source[key].numpy()
            )
            expected = torch.stack([loaded[i][name] for i in range(6)])
            if isinstance(key, tuple) and key[0] == "next" and expected.ndim == 1:
                expected = expected.unsqueeze(-1)
            torch.testing.assert_close(batch[key], expected, rtol=0, atol=0)
        assert batch["collector", "episode"].tolist() == [0, 0, 0, 1, 1, 1]
        assert batch["collector", "step"].tolist() == [0, 1, 2, 0, 1, 2]
        assert batch.get("language_instruction").tolist() == ["Perform the task."] * 6
        torch.testing.assert_close(
            batch["timestamp"], torch.tensor([0.0, 0.1, 0.2] * 2)
        )

    @pytest.mark.parametrize(
        "kind,layout",
        [
            ("image", "chw"),
            ("image", "hwc-float"),
            ("video", "chw"),
            ("video", "hwc-float"),
        ],
    )
    def test_camera_compression(self, tmp_path, kind, layout):
        pixels = (
            torch.arange(4)[:, None, None, None] * 20
            + torch.tensor([30, 80, 130])[None, :, None, None]
            + torch.arange(16)[None, None, :, None]
            + torch.arange(24)[None, None, None, :]
        ).to(torch.uint8)
        camera = pixels if layout == "chw" else pixels.permute(0, 2, 3, 1).float() / 255
        source = TensorDict(
            {
                "pixels": camera,
                ("camera", "wrist"): camera.flip(0),
                "action": torch.arange(8, dtype=torch.float32).reshape(4, 2),
                "episode": torch.tensor([0, 0, 1, 1]),
                "frame": torch.tensor([0, 1, 0, 1]),
                "instruction": NonTensorStack.from_list(
                    ["stand", "stand", "walk", "walk"]
                ),
            },
            [4],
        )
        adapter = LeRobotDatasetAdapter(
            repo_id="local/cameras",
            root=tmp_path / "dataset",
            fps=10,
            features={
                "observation.images.front": {"dtype": kind, "shape": (3, 16, 24)},
                "observation.images.wrist": {"dtype": kind, "shape": (3, 16, 24)},
                "action": {"dtype": "float32", "shape": (2,)},
            },
            key_map={
                "observation.images.front": "pixels",
                "observation.images.wrist": ("camera", "wrist"),
            },
            task_key="instruction",
            batch_size=3,
        )
        native = adapter.to_external(TensorStorage(source).as_dataset())
        loaded = type(native)(
            repo_id="local/cameras", root=native.root, video_backend="pyav"
        )
        imported = LeRobotDatasetAdapter(key_map=adapter.key_map).from_external(loaded)
        decoded = torch.stack([imported[i]["pixels"] for i in range(4)])
        # Float input is quantized to uint8; H.264 additionally uses lossy yuv420p.
        tolerance = (
            10 / 255
            if kind == "video"
            else (1 / 255 + 1e-7 if layout == "hwc-float" else 0)
        )
        torch.testing.assert_close(
            decoded,
            pixels.float() / 255,
            atol=tolerance,
            rtol=0,
        )
        torch.testing.assert_close(
            torch.stack([imported[i]["camera", "wrist"] for i in range(4)]),
            pixels.flip(0).float() / 255,
            atol=tolerance,
            rtol=0,
        )
        assert [imported[i]["language_instruction"] for i in range(4)] == [
            "stand",
            "stand",
            "walk",
            "walk",
        ]
        torch.testing.assert_close(
            torch.stack([imported[i]["action"] for i in range(4)]), source["action"]
        )
        if kind == "video":
            paths = list(native.root.rglob("*.mp4"))
            assert paths and all(path.stat().st_size > 0 for path in paths)
            assert not list(native.root.rglob("*.png"))
        np.testing.assert_allclose(
            loaded.meta.stats["observation.images.front"]["mean"],
            np.array([79, 129, 179]).reshape(3, 1, 1) / 255,
            atol=1 / 255 + 1e-7,
            rtol=0,
        )

    @pytest.mark.parametrize(
        "field,values,match",
        [
            (("collector", "episode"), [0, 1, 0, 1, 1, 1], "increasing ID"),
            (("collector", "step"), [0, 1, 3, 0, 1, 2], "consecutive"),
            (("collector", "step"), [-1, 0, 1, 0, 1, 2], "non-negative"),
        ],
    )
    def test_invalid_order(self, tmp_path, field, values, match):
        source = self._source()
        source[field] = torch.tensor(values)
        with pytest.raises(ValueError, match=match):
            self._adapter(tmp_path / "dataset").to_external(
                TensorStorage(source).as_dataset()
            )

    def test_partial_episode_rebased(self, tmp_path):
        source = self._source()[:3].clone()
        source["collector", "step"] += 7
        native = self._adapter(tmp_path / "dataset").to_external(
            TensorStorage(source).as_dataset()
        )
        assert [native[i]["frame_index"].item() for i in range(3)] == [0, 1, 2]
        assert native.num_episodes == 1

    @pytest.mark.parametrize(
        "root", ["relative/dataset", "~torchrl-no-such-user/dataset", None]
    )
    def test_native_destination(self, tmp_path, monkeypatch, root):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            lerobot_dataset_metadata, "HF_LEROBOT_HOME", tmp_path / "default"
        )
        source = TensorDict(
            {"episode": torch.zeros(2, dtype=torch.int64), "frame": torch.arange(2)},
            [2],
        )
        adapter = LeRobotDatasetAdapter(
            repo_id="local/destination", root=root, fps=10, features={}, task="Go."
        )
        native = adapter.to_external(TensorStorage(source).as_dataset())
        expected = (
            Path(root) if root is not None else tmp_path / "default/local/destination"
        )
        assert native.root == expected
        assert expected.is_dir()
        assert native.num_frames == 2
        assert native[1]["task"] == "Go."
        with pytest.raises(FileExistsError):
            adapter.to_external(TensorStorage(source).as_dataset())

    @pytest.mark.parametrize("kind", ["image", "video"])
    def test_export_imported_camera_with_hwc_schema(self, tmp_path, kind):
        pixels = (
            torch.tensor([30, 80, 130])[:, None, None]
            + torch.arange(16)[None, :, None]
            + torch.arange(24)[None, None, :]
        ).to(torch.uint8)
        source = TensorDict(
            {
                "pixels": pixels.unsqueeze(0),
                "episode": torch.zeros(1, dtype=torch.long),
                "frame": torch.zeros(1, dtype=torch.long),
            },
            [1],
        )
        features = {
            "observation.images.front": {
                "dtype": kind,
                "shape": (16, 24, 3),
                "names": ["height", "width", "channels"],
            }
        }
        adapter = LeRobotDatasetAdapter(
            repo_id="local/hwc",
            root=tmp_path / "hwc",
            fps=10,
            features=features,
            key_map={"observation.images.front": "pixels"},
            task="Go.",
        )
        native = adapter.to_external(TensorStorage(source).as_dataset())
        imported = adapter.from_external(native)[0]["pixels"]
        tolerance = 10 / 255 if kind == "video" else 0
        torch.testing.assert_close(
            imported, pixels.float() / 255, atol=tolerance, rtol=0
        )
        second = LeRobotDatasetAdapter(
            repo_id="local/roundtrip",
            root=tmp_path / "roundtrip",
            fps=10,
            features=features,
            key_map={"observation.images.front": "pixels"},
            task="Go.",
        )
        roundtrip = second.from_external(
            second.to_external(adapter.from_external(native))
        )[0]["pixels"]
        torch.testing.assert_close(
            roundtrip, imported, atol=10 / 255 if kind == "video" else 1 / 255, rtol=0
        )

    def test_native_image_and_string_features(self, tmp_path):
        depth = (
            torch.tensor([1000, 2000], dtype=torch.uint16)[:, None, None, None]
            .expand(2, 1, 4, 6)
            .clone()
        )
        source = TensorDict(
            {
                "depth": depth,
                "annotation": NonTensorStack.from_list(["first", "second"]),
                "operator": MetaData("Alice"),
                "episode": torch.zeros(2, dtype=torch.int64),
                "frame": torch.arange(2),
            },
            [2],
        )
        adapter = LeRobotDatasetAdapter(
            repo_id="local/native-features",
            root=tmp_path / "dataset",
            fps=10,
            features={
                "observation.images.depth": {
                    "dtype": "image",
                    "shape": (1, 4, 6),
                    "info": {"is_depth_map": True, "depth_unit": "mm"},
                },
                "annotation": {"dtype": "string", "shape": (1,)},
                "operator": {"dtype": "string", "shape": (1,)},
            },
            key_map={"observation.images.depth": "depth"},
            task="Inspect.",
        )
        native = adapter.to_external(TensorStorage(source).as_dataset())
        imported = adapter.from_external(native)
        torch.testing.assert_close(
            torch.stack([imported[i]["depth"] for i in range(2)]), depth.float()
        )
        assert [imported[i]["annotation"] for i in range(2)] == ["first", "second"]
        assert [imported[i]["operator"] for i in range(2)] == ["Alice", "Alice"]

    def test_validation(self, tmp_path):
        with pytest.raises(ValueError, match="overlapping"):
            LeRobotDatasetAdapter(
                key_map={"episode_index": "same", "frame_index": ("same",)}
            )
        with pytest.raises(ValueError, match="empty"):
            self._adapter(tmp_path / "empty").to_external([])
        source = self._source()
        source["action"] = source["action"].double()
        with pytest.raises(ValueError, match="action.*dtype"):
            self._adapter(tmp_path / "dtype").to_external(
                TensorStorage(source).as_dataset()
            )
        with pytest.raises(TypeError, match="native LeRobotDataset"):
            self._adapter(tmp_path / "type").from_external(source)

    def test_export_requires_task_or_task_key(self, tmp_path):
        root = tmp_path / "missing_task"
        adapter = LeRobotDatasetAdapter(
            repo_id="local/missing-task",
            root=root,
            fps=10,
            features={"action": {"dtype": "float32", "shape": (1,)}},
        )
        with pytest.raises(ValueError, match="task or task_key"):
            adapter.to_external(TensorStorage(self._source()).as_dataset())

    def test_import_validation_and_failed_destination(self, tmp_path):
        adapter = self._adapter(tmp_path / "dataset")
        native = adapter.to_external(TensorStorage(self._source()).as_dataset())
        native.delta_timestamps = {"action": [0.0, 0.1]}
        with pytest.raises(ValueError, match="delta_timestamps"):
            LeRobotDatasetAdapter().from_external(native)
        native.delta_timestamps = None
        with pytest.raises(ValueError, match="overlapping"):
            LeRobotDatasetAdapter(
                key_map={"observation.state": "action"}
            ).from_external(native)
        source = self._source()
        source["collector", "step"][-1] = 4
        failed = self._adapter(tmp_path / "failed")
        with pytest.raises(ValueError, match="consecutive"):
            failed.to_external(TensorStorage(source).as_dataset())
        assert not failed.root.exists()
        recovered = failed.to_external(TensorStorage(self._source()).as_dataset())
        assert recovered.num_frames == 6
        with pytest.raises(ValueError, match="Export requires"):
            LeRobotDatasetAdapter().to_external(
                TensorStorage(self._source()).as_dataset()
            )

    def test_docstring(self):
        parser = doctest.DocTestParser()
        test = parser.get_doctest(
            LeRobotDatasetAdapter.__doc__, {}, "LeRobotDatasetAdapter", None, 0
        )
        assert doctest.DocTestRunner().run(test).failed == 0


def test_lerobot_adapter_optional_dependency(monkeypatch, tmp_path):
    monkeypatch.setattr(lerobot_adapter, "_has_lerobot", False)
    with pytest.raises(ImportError, match=r"torchrl\[lerobot\]"):
        LeRobotDatasetAdapter(
            repo_id="local/test",
            root=tmp_path,
            fps=10,
            features={"action": {"dtype": "float32", "shape": (2,)}},
        )


def test_lerobot_adapter_partial_install(monkeypatch):
    monkeypatch.setattr(lerobot_adapter, "_has_lerobot", True)
    real_import = builtins.__import__

    def missing_dataset_dependencies(name, *args, **kwargs):
        if name == "lerobot.configs":
            raise ModuleNotFoundError("No module named 'datasets'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_dataset_dependencies)
    with pytest.raises(ImportError, match=r"torchrl\[lerobot\]"):
        LeRobotDatasetAdapter()


@pytest.mark.skipif(not _has_h5py, reason="requires h5py")
class TestRobomimicDatasetAdapter:
    ENV_ARGS = {
        "env_name": "Lift",
        "type": 1,
        "env_kwargs": {"robots": "Panda"},
    }

    @staticmethod
    def _demo(n, seed):
        rng = np.random.default_rng(seed)
        return {
            "actions": rng.uniform(-1, 1, (n, 7)).astype(np.float32),
            "rewards": rng.normal(0, 1, (n,)).astype(np.float64),
            "dones": np.array([0.0] * (n - 1) + [1.0], dtype=np.float32),
            "states": rng.normal(0, 1, (n, 20)).astype(np.float32),
            "obs": {
                "robot0_eef_pos": rng.normal(0, 1, (n, 3)).astype(np.float32),
                "agentview_image": rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8),
            },
            "next_obs": {
                "robot0_eef_pos": rng.normal(0, 1, (n, 3)).astype(np.float32),
                "agentview_image": rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8),
            },
        }

    @classmethod
    def _fixture(
        cls, path, demos=None, masks=None, mask_location="mask", next_obs=True
    ):
        """Write a robomimic file with an independent raw-h5py writer."""
        if demos is None:
            demos = {0: cls._demo(3, 0), 5: cls._demo(1, 1), 9: cls._demo(4, 2)}
        if masks is None:
            masks = {"train": [0, 9], "valid": [5]}
        with h5py.File(path, "w") as f:
            data = f.create_group("data")
            data.attrs["total"] = sum(d["actions"].shape[0] for d in demos.values())
            data.attrs["env_args"] = json.dumps(cls.ENV_ARGS)
            for demo_id, d in demos.items():
                g = data.create_group(f"demo_{demo_id}")
                g.attrs["num_samples"] = d["actions"].shape[0]
                for field in ("actions", "rewards", "dones", "states"):
                    if field in d:
                        g.create_dataset(field, data=d[field])
                for group_name in ("obs", "next_obs") if next_obs else ("obs",):
                    grp = g.create_group(group_name)
                    for name, value in d[group_name].items():
                        grp.create_dataset(name, data=value)
            if masks:
                parent = f if mask_location == "mask" else data
                mask_group = parent.create_group("mask")
                for name, ids in masks.items():
                    mask_group.create_dataset(
                        name, data=np.array([f"demo_{i}" for i in ids], dtype="S")
                    )
        return path

    @staticmethod
    def _frames(dataset):
        keys = dataset[0].keys(include_nested=True, leaves_only=True)
        return TensorDict(
            {
                key: torch.stack([dataset[i][key] for i in range(len(dataset))])
                for key in keys
            },
            [len(dataset)],
        )

    def _exported(self, tmp_path, **kwargs):
        demos = {0: self._demo(3, 0), 5: self._demo(1, 1), 9: self._demo(4, 2)}
        ds = RobomimicDatasetAdapter().from_external(
            self._fixture(tmp_path / "fixture.hdf5", demos)
        )
        frames = self._frames(ds)
        rb = ReplayBuffer(storage=LazyTensorStorage(len(frames)))
        rb.extend(frames)
        out = tmp_path / "exported.hdf5"
        adapter = RobomimicDatasetAdapter(root=out, env_args=self.ENV_ARGS, **kwargs)
        rb.export(adapter, trajectory_key="episode", step_key="step")
        return out, demos, frames

    def test_import_roundtrip(self, tmp_path):
        demos = {0: self._demo(3, 0), 5: self._demo(1, 1), 9: self._demo(4, 2)}
        path = self._fixture(tmp_path / "fixture.hdf5", demos)
        ds = RobomimicDatasetAdapter().from_external(path)
        assert len(ds) == 8
        assert ds.demo_ids == (0, 5, 9)
        assert ds.env_args == self.ENV_ARGS
        assert ds.filter_keys == {"train": (0, 9), "valid": (5,)}
        offset = 0
        for demo_id, d in demos.items():
            for t in range(d["actions"].shape[0]):
                item = ds[offset + t]
                assert item["episode"].item() == demo_id
                assert item["step"].item() == t
                np.testing.assert_array_equal(item["action"].numpy(), d["actions"][t])
                reward = item["next", "reward"]
                assert reward.dtype == torch.float64
                assert reward.shape == torch.Size([])
                np.testing.assert_array_equal(reward.numpy(), d["rewards"][t])
                done = item["next", "done"]
                assert done.dtype == torch.bool
                assert done.shape == torch.Size([])
                assert done.item() == bool(d["dones"][t])
                np.testing.assert_array_equal(
                    item["robot0_eef_pos"].numpy(), d["obs"]["robot0_eef_pos"][t]
                )
                image = item["next", "agentview_image"]
                assert image.dtype == torch.uint8
                np.testing.assert_array_equal(
                    image.numpy(), d["next_obs"]["agentview_image"][t]
                )
                np.testing.assert_array_equal(item["states"].numpy(), d["states"][t])
            offset += d["actions"].shape[0]
        # The last frame keeps its own stored next_obs, not the next demo's first.
        np.testing.assert_array_equal(
            ds[2]["next", "robot0_eef_pos"].numpy(),
            demos[0]["next_obs"]["robot0_eef_pos"][2],
        )
        assert ds[3]["episode"].item() == 5
        ds.close()

    def test_selection(self, tmp_path):
        path = self._fixture(tmp_path / "fixture.hdf5")
        valid = RobomimicDatasetAdapter(filter_key="valid").from_external(path)
        assert len(valid) == 1
        assert valid[0]["episode"].item() == 5
        sub = RobomimicDatasetAdapter(demo_ids=[9, 0]).from_external(path)
        assert sub.demo_ids == (0, 9)
        assert len(sub) == 7
        lowdim = RobomimicDatasetAdapter(obs_keys=["robot0_eef_pos"]).from_external(
            path
        )
        assert "agentview_image" not in lowdim[0].keys()
        with pytest.raises(ValueError, match="Unknown filter key"):
            RobomimicDatasetAdapter(filter_key="test").from_external(path)
        with pytest.raises(ValueError, match="Unknown demonstration"):
            RobomimicDatasetAdapter(demo_ids=[4]).from_external(path)

    def test_load_next_obs_false(self, tmp_path):
        path = self._fixture(tmp_path / "no_next.hdf5", next_obs=False)
        ds = RobomimicDatasetAdapter(load_next_obs=False).from_external(path)
        keys = ds[0].keys(include_nested=True)
        assert ("next", "robot0_eef_pos") not in keys
        assert ("next", "done") in keys
        with pytest.raises(ValueError, match="next_obs"):
            RobomimicDatasetAdapter().from_external(path)

    def test_random_access_close_and_pickle(self, tmp_path):
        path = self._fixture(tmp_path / "fixture.hdf5")
        ds = RobomimicDatasetAdapter().from_external(path)
        assert ds[-1]["episode"].item() == 9
        assert ds[-1]["step"].item() == 3
        with pytest.raises(IndexError):
            ds[8]
        with pytest.raises(TypeError):
            ds["0"]
        ds.close()
        assert ds[0]["episode"].item() == 0
        revived = pickle.loads(pickle.dumps(ds))
        assert revived[3]["episode"].item() == 5
        torch.testing.assert_close(revived[3]["action"], ds[3]["action"])

    def test_getitems_duplicates_independent(self, tmp_path):
        path = self._fixture(tmp_path / "fixture.hdf5")
        ds = RobomimicDatasetAdapter().from_external(path)
        indices = [7, 0, 3, 3, 5]
        batch = ds.__getitems__(indices)
        assert batch.shape == torch.Size([5])
        for i, index in enumerate(indices):
            assert_allclose_td(batch[i], ds[index])
        batch["action"][2] = 999.0
        assert batch["action"][3, 0].item() != 999.0
        assert ds.__getitems__([]).shape == torch.Size([0])

    @pytest.mark.parametrize("start_method", ["fork", "spawn"])
    def test_dataloader_workers(self, tmp_path, start_method):
        path = self._fixture(tmp_path / "fixture.hdf5")
        ds = RobomimicDatasetAdapter().from_external(path)
        expected = self._frames(ds)
        loader = DataLoader(
            ds,
            batch_size=3,
            collate_fn=tensordict_collate,
            num_workers=2,
            multiprocessing_context=multiprocessing.get_context(start_method),
        )
        batches = list(loader)
        assert sum(len(b) for b in batches) == 8
        assert_allclose_td(torch.cat(batches), expected)

    def test_export_roundtrip(self, tmp_path):
        out, demos, frames = self._exported(
            tmp_path, mask={"train": [0, 9], "valid": [5]}
        )
        with h5py.File(out, "r") as f:
            assert f["data"].attrs["total"] == 8
            assert json.loads(f["data"].attrs["env_args"]) == self.ENV_ARGS
            assert sorted(f["data"].keys()) == ["demo_0", "demo_5", "demo_9"]
            for demo_id, d in demos.items():
                g = f[f"data/demo_{demo_id}"]
                assert g.attrs["num_samples"] == d["actions"].shape[0]
                np.testing.assert_array_equal(g["actions"][()], d["actions"])
                np.testing.assert_array_equal(g["rewards"][()], d["rewards"])
                np.testing.assert_array_equal(
                    g["dones"][()], d["dones"].astype(np.uint8)
                )
                np.testing.assert_array_equal(g["states"][()], d["states"])
                np.testing.assert_array_equal(
                    g["obs/agentview_image"][()], d["obs"]["agentview_image"]
                )
                np.testing.assert_array_equal(
                    g["next_obs/robot0_eef_pos"][()], d["next_obs"]["robot0_eef_pos"]
                )
            assert [x.decode() for x in f["mask/train"][()]] == ["demo_0", "demo_9"]
            assert [x.decode() for x in f["mask/valid"][()]] == ["demo_5"]
        reimported = self._frames(RobomimicDatasetAdapter().from_external(out))
        assert_allclose_td(reimported, frames)

    @pytest.mark.skipif(not _has_robomimic, reason="requires robomimic")
    def test_export_readable_by_native_robomimic(self, tmp_path):
        import robomimic.utils.obs_utils as ObsUtils
        from robomimic.utils.dataset import SequenceDataset
        from robomimic.utils.env_utils import get_env_type

        out, demos, _ = self._exported(tmp_path, mask={"valid": [5]})
        with h5py.File(out, "r") as f:
            env_meta = json.loads(f["data"].attrs["env_args"])
        assert get_env_type(env_meta=env_meta) == 1
        ObsUtils.initialize_obs_utils_with_obs_specs(
            {"obs": {"low_dim": ["robot0_eef_pos"], "rgb": ["agentview_image"]}}
        )
        common = {
            "hdf5_path": str(out),
            "obs_keys": ["robot0_eef_pos", "agentview_image"],
            "dataset_keys": ["actions", "rewards", "dones"],
            "seq_length": 1,
            "frame_stack": 1,
            "load_next_obs": True,
            "hdf5_cache_mode": None,
        }
        seq = SequenceDataset(**common)
        assert len(seq) == 8
        np.testing.assert_allclose(
            seq[2]["actions"][0], demos[0]["actions"][2], rtol=1e-6
        )
        np.testing.assert_array_equal(
            seq[2]["obs"]["agentview_image"][0], demos[0]["obs"]["agentview_image"][2]
        )
        valid = SequenceDataset(filter_by_attribute="valid", **common)
        assert len(valid) == 1
        np.testing.assert_allclose(
            valid[0]["actions"][0], demos[5]["actions"][0], rtol=1e-6
        )

    def test_export_protection_and_cleanup(self, tmp_path):
        out, _, frames = self._exported(tmp_path)
        original = out.read_bytes()
        source = TensorStorage(frames).as_dataset()
        with pytest.raises(FileExistsError):
            RobomimicDatasetAdapter(root=out, env_args=self.ENV_ARGS).to_external(
                source
            )
        assert out.read_bytes() == original
        bad = frames.clone()
        bad["step"][7] = 99
        failed = tmp_path / "failed.hdf5"
        with pytest.raises(ValueError, match="consecutive"):
            RobomimicDatasetAdapter(root=failed, env_args=self.ENV_ARGS).to_external(
                TensorStorage(bad).as_dataset()
            )
        assert not failed.exists()
        assert not list(tmp_path.glob(".robomimic-*"))
        with pytest.raises(ValueError, match="not exported"):
            RobomimicDatasetAdapter(
                root=tmp_path / "mask.hdf5",
                env_args=self.ENV_ARGS,
                mask={"train": [99]},
            ).to_external(source)
        RobomimicDatasetAdapter(
            root=out, env_args=self.ENV_ARGS, overwrite=True
        ).to_external(source)
        assert out.exists()

    @pytest.mark.parametrize(
        "case,match",
        [
            ("no_data", "missing root 'data'"),
            ("missing_actions", "missing the 'actions'"),
            ("bad_length", "expected first dimension"),
            ("obs_mismatch", "next_obs keys different"),
            ("unexpected_entry", "Unexpected entry"),
            ("string_obs", "non-numeric dtype"),
            ("states_partial", "'states' must be present"),
            ("filter_duplicate", "more than once"),
            ("filter_unknown", "unknown demonstration"),
            ("filter_both_locations", "appears both"),
            ("bad_total", "attribute is 999"),
            ("non_canonical_demo", "demo_02"),
        ],
    )
    def test_import_invalid_files(self, tmp_path, case, match):
        path = self._fixture(tmp_path / "fixture.hdf5")
        with h5py.File(path, "r+") as f:
            if case == "no_data":
                del f["data"]
            elif case == "missing_actions":
                del f["data/demo_0/actions"]
            elif case == "bad_length":
                f["data/demo_0"].attrs["num_samples"] = 2
            elif case == "obs_mismatch":
                del f["data/demo_5/next_obs/agentview_image"]
            elif case == "unexpected_entry":
                f["data"].create_group("meta")
            elif case == "string_obs":
                del f["data/demo_0/obs/robot0_eef_pos"]
                f["data/demo_0/obs"].create_dataset(
                    "robot0_eef_pos", data=np.array(["a", "b", "c"], dtype="S")
                )
            elif case == "states_partial":
                del f["data/demo_5/states"]
            elif case == "filter_duplicate":
                del f["mask/train"]
                f["mask"].create_dataset(
                    "train", data=np.array([b"demo_0", b"demo_0"], dtype="S")
                )
            elif case == "filter_unknown":
                del f["mask/train"]
                f["mask"].create_dataset(
                    "train", data=np.array([b"demo_0", b"demo_7"], dtype="S")
                )
            elif case == "filter_both_locations":
                f["data"].create_group("mask").create_dataset(
                    "train", data=np.array([b"demo_0"], dtype="S")
                )
            elif case == "bad_total":
                f["data"].attrs["total"] = 999
            elif case == "non_canonical_demo":
                f.copy("data/demo_0", "data/demo_02")
        with pytest.raises(ValueError, match=match):
            RobomimicDatasetAdapter().from_external(path)

    def test_non_binary_dones_rejected(self, tmp_path):
        path = self._fixture(tmp_path / "fixture.hdf5")
        with h5py.File(path, "r+") as f:
            f["data/demo_0/dones"][1] = 2.0
        ds = RobomimicDatasetAdapter().from_external(path)
        with pytest.raises(ValueError, match="Non-binary done"):
            ds[1]

    @pytest.mark.parametrize(
        "case,match",
        [
            ("unordered_episodes", "increasing number"),
            ("gap_steps", "consecutive"),
            ("missing_next_obs", "missing next observations"),
            ("nested_obs", "Nested observation key"),
            ("no_actions", "requires an 'actions'"),
            ("non_tensor", "non-tensor"),
            ("bad_done", "Non-binary done"),
            ("negative_episode", "Demonstration numbers must be in"),
        ],
    )
    def test_export_validation(self, tmp_path, case, match):
        _, _, frames = self._exported(tmp_path)
        bad = frames.clone()
        if case == "unordered_episodes":
            bad["episode"] = torch.tensor([9, 9, 9, 5, 0, 0, 0, 0])
        elif case == "gap_steps":
            bad["step"][1] = 5
        elif case == "negative_episode":
            bad["episode"][0] = -1
        elif case == "missing_next_obs":
            bad = bad.exclude(("next", "robot0_eef_pos"), ("next", "agentview_image"))
        elif case == "nested_obs":
            bad["camera", "image"] = torch.zeros(8, 8, 8, 3, dtype=torch.uint8)
        elif case == "no_actions":
            bad = bad.exclude("action")
        elif case == "non_tensor":
            bad["note"] = NonTensorData("x", batch_size=[8])
        elif case == "bad_done":
            bad["next", "done"] = torch.full((8,), 2, dtype=torch.long)
        error = TypeError if case == "non_tensor" else ValueError
        source = (
            bad.unbind(0) if case == "non_tensor" else TensorStorage(bad).as_dataset()
        )
        with pytest.raises(error, match=match):
            RobomimicDatasetAdapter(
                root=tmp_path / "bad.hdf5", env_args=self.ENV_ARGS
            ).to_external(source)
        assert not (tmp_path / "bad.hdf5").exists()
        assert not list(tmp_path.glob(".robomimic-*"))

    def test_export_requirements(self, tmp_path):
        _, _, frames = self._exported(tmp_path)
        source = TensorStorage(frames).as_dataset()
        with pytest.raises(ValueError, match="requires root"):
            RobomimicDatasetAdapter(env_args=self.ENV_ARGS).to_external(source)
        with pytest.raises(ValueError, match="requires env_args"):
            RobomimicDatasetAdapter(root=tmp_path / "x.hdf5").to_external(source)
        with pytest.raises(ValueError, match="empty"):
            RobomimicDatasetAdapter(
                root=tmp_path / "x.hdf5", env_args=self.ENV_ARGS
            ).to_external(TensorDict({}, [0]))

    def test_nested_key_map_roundtrip(self, tmp_path):
        key_map = {
            "actions": ("control", "action"),
            "robot0_eef_pos": ("robot", "eef_pos"),
        }
        keys = {
            "key_map": key_map,
            "episode_key": ("meta", "episode"),
            "step_key": ("meta", "step"),
        }
        path = self._fixture(tmp_path / "fixture.hdf5")
        ds = RobomimicDatasetAdapter(**keys).from_external(path)
        item_keys = ds[0].keys(include_nested=True)
        assert ("control", "action") in item_keys
        assert ("robot", "eef_pos") in item_keys
        assert ("next", "robot", "eef_pos") in item_keys
        assert ("meta", "episode") in item_keys
        frames = self._frames(ds)
        rb = ReplayBuffer(storage=LazyTensorStorage(len(frames)))
        rb.extend(frames)
        out = tmp_path / "nested.hdf5"
        exporter = RobomimicDatasetAdapter(root=out, env_args=self.ENV_ARGS, **keys)
        rb.export(
            exporter, trajectory_key=("meta", "episode"), step_key=("meta", "step")
        )
        with h5py.File(out, "r") as f:
            assert "robot0_eef_pos" in f["data/demo_0/obs"]
            assert "agentview_image" in f["data/demo_0/obs"]
            assert "robot0_eef_pos" in f["data/demo_0/next_obs"]
        reimported = self._frames(exporter.from_external(out))
        assert_allclose_td(reimported, frames)

    def test_exclude_keys(self, tmp_path):
        path = self._fixture(tmp_path / "fixture.hdf5")
        frames = self._frames(RobomimicDatasetAdapter().from_external(path))
        frames["debug"] = torch.zeros(8)
        frames["next", "debug"] = torch.zeros(8)
        out = tmp_path / "excluded.hdf5"
        RobomimicDatasetAdapter(
            root=out, env_args=self.ENV_ARGS, exclude_keys=["debug"]
        ).to_external(TensorStorage(frames).as_dataset())
        with h5py.File(out, "r") as f:
            assert "debug" not in f["data/demo_0/obs"]
            assert "debug" not in f["data/demo_0/next_obs"]

    def test_mask_under_data_group(self, tmp_path):
        path = self._fixture(tmp_path / "fixture.hdf5", mask_location="data/mask")
        ds = RobomimicDatasetAdapter(filter_key="valid").from_external(path)
        assert len(ds) == 1
        both = self._fixture(tmp_path / "both.hdf5")
        with h5py.File(both, "r+") as f:
            f["data"].create_group("mask").create_dataset(
                "train", data=np.array([b"demo_0"], dtype="S")
            )
        with pytest.raises(ValueError, match="appears both"):
            RobomimicDatasetAdapter().from_external(both)

    def test_invalid_arguments(self):
        with pytest.raises(ValueError, match="not both"):
            RobomimicDatasetAdapter(filter_key="train", demo_ids=[0])
        with pytest.raises(ValueError, match="duplicate"):
            RobomimicDatasetAdapter(demo_ids=[0, 0])
        with pytest.raises(ValueError, match="under 'next'"):
            RobomimicDatasetAdapter(key_map={"robot0_eef_pos": ("next", "pos")})
        with pytest.raises(ValueError, match="overlapping"):
            RobomimicDatasetAdapter(key_map={"actions": "states"})
        with pytest.raises(ValueError, match="overlapping"):
            RobomimicDatasetAdapter(exclude_keys=["action"])
        with pytest.raises(ValueError, match="Invalid filter key name"):
            RobomimicDatasetAdapter(mask={"a/b": [0]})
        with pytest.raises(ValueError, match="Invalid filter key name"):
            RobomimicDatasetAdapter(mask={"a\x00b": [0]})
        with pytest.raises(ValueError, match="more than once"):
            RobomimicDatasetAdapter(mask={"train": [0, 0]})
        with pytest.raises(ValueError, match="missing required keys"):
            RobomimicDatasetAdapter(env_args={"env_name": "Lift"})
        with pytest.raises(ValueError, match="missing required keys"):
            RobomimicDatasetAdapter(
                env_args={"env_name": "Lift", "env_type": "robosuite", "env_kwargs": {}}
            )
        with pytest.raises(ValueError, match="integer robomimic EnvType"):
            RobomimicDatasetAdapter(
                env_args={"env_name": "Lift", "type": "robosuite", "env_kwargs": {}}
            )
        with pytest.raises(ValueError, match="integer robomimic EnvType"):
            RobomimicDatasetAdapter(
                env_args={"env_name": "Lift", "type": True, "env_kwargs": {}}
            )
        with pytest.raises(ValueError, match=r"must be in \[0"):
            RobomimicDatasetAdapter(demo_ids=[2**63])
        with pytest.raises(ValueError, match=r"must be in \[0"):
            RobomimicDatasetAdapter(mask={"train": [2**63]})
        with pytest.raises(ValueError, match="Invalid key_map observation name"):
            RobomimicDatasetAdapter(key_map={"a/b": "pos"})
        with pytest.raises(ValueError, match="positive"):
            RobomimicDatasetAdapter(batch_size=0)

    def test_env_args_extra_keys_and_json_string(self, tmp_path):
        _, _, frames = self._exported(tmp_path)
        extra = {**self.ENV_ARGS, "seed": 7}
        out = tmp_path / "extra.hdf5"
        RobomimicDatasetAdapter(root=out, env_args=json.dumps(extra)).to_external(
            TensorStorage(frames).as_dataset()
        )
        with h5py.File(out, "r") as f:
            assert json.loads(f["data"].attrs["env_args"]) == extra

    def test_canonical_demo_names_and_splits(self, tmp_path):
        demos = {2: self._demo(1, 2), 10: self._demo(3, 10)}
        path = self._fixture(
            tmp_path / "splits.hdf5", demos, masks={"train": [2], "valid": [10]}
        )
        train = RobomimicDatasetAdapter(filter_key="train").from_external(path)
        assert train.demo_ids == (2,)
        assert len(train) == 1
        np.testing.assert_array_equal(
            train[0]["action"].numpy(), demos[2]["actions"][0]
        )
        train.close()
        valid = RobomimicDatasetAdapter(filter_key="valid").from_external(path)
        assert valid.demo_ids == (10,)
        np.testing.assert_array_equal(
            valid[0]["action"].numpy(), demos[10]["actions"][0]
        )
        valid.close()
        # A leading-zero alias must not silently replace or merge with demo_2.
        with h5py.File(path, "r+") as f:
            f.copy("data/demo_2", "data/demo_02")
            f["data/demo_02/actions"][0] = 0.0
            f["mask"].create_dataset("alias", data=np.array([b"demo_02"], dtype="S"))
        with pytest.raises(ValueError, match="demo_02"):
            RobomimicDatasetAdapter().from_external(path)
        # A filter naming a non-canonical alias of an existing demo is unknown.
        phantom = self._fixture(
            tmp_path / "phantom.hdf5", {2: demos[2]}, masks={"train": [2]}
        )
        with h5py.File(phantom, "r+") as f:
            f["mask"].create_dataset("alias", data=np.array([b"demo_02"], dtype="S"))
        with pytest.raises(ValueError, match="unknown demonstration"):
            RobomimicDatasetAdapter().from_external(phantom)

    def test_concurrent_publish_protection(self, tmp_path):
        _, _, frames = self._exported(tmp_path)
        rows = frames.unbind(0)
        out = tmp_path / "race.hdf5"

        class Late(list):
            def __getitem__(self, index):
                if index == 0:
                    out.write_bytes(b"concurrent writer")
                return super().__getitem__(index)

        with pytest.raises(FileExistsError):
            RobomimicDatasetAdapter(root=out, env_args=self.ENV_ARGS).to_external(
                Late(rows)
            )
        assert out.read_bytes() == b"concurrent writer"
        assert not list(tmp_path.glob(".robomimic-*"))

    def test_short_and_over_batches_rejected(self, tmp_path):
        _, _, frames = self._exported(tmp_path)
        rows = frames.unbind(0)

        class Short(list):
            def __getitems__(self, indices):
                return [self[i] for i in indices[:-1]]

        class Over(list):
            def __getitems__(self, indices):
                return [self[i] for i in indices] + [self[0]]

        for source in (Short(rows), Over(rows)):
            out = tmp_path / "bad.hdf5"
            with pytest.raises(ValueError, match="rows at offset"):
                RobomimicDatasetAdapter(
                    root=out, env_args=self.ENV_ARGS, batch_size=4
                ).to_external(source)
            assert not out.exists()
            assert not list(tmp_path.glob(".robomimic-*"))

    @pytest.mark.parametrize("batch_size", [1, 3, 4, 8])
    def test_export_batch_sizes_roundtrip(self, tmp_path, batch_size):
        out, demos, frames = self._exported(tmp_path, batch_size=batch_size)
        with h5py.File(out, "r") as f:
            assert f["data"].attrs["total"] == 8
            for demo_id, d in demos.items():
                assert (
                    f[f"data/demo_{demo_id}"].attrs["num_samples"]
                    == d["actions"].shape[0]
                )
        reimported = self._frames(RobomimicDatasetAdapter().from_external(out))
        assert_allclose_td(reimported, frames)

    @pytest.mark.parametrize("name", ["a/b", "actions", "a\x00b"])
    def test_export_rejects_bad_obs_names(self, tmp_path, name):
        _, _, frames = self._exported(tmp_path)
        bad = frames.clone()
        bad[name] = bad["robot0_eef_pos"].clone()
        bad["next", name] = bad["next", "robot0_eef_pos"].clone()
        out = tmp_path / "bad.hdf5"
        with pytest.raises(ValueError, match="Invalid observation name|reserved"):
            RobomimicDatasetAdapter(root=out, env_args=self.ENV_ARGS).to_external(
                TensorStorage(bad).as_dataset()
            )
        assert not out.exists()
        assert not list(tmp_path.glob(".robomimic-*"))

    @pytest.mark.parametrize("dtype", ["u2", "u4", "u8", ">f4"])
    def test_batched_dtype_parity(self, tmp_path, dtype):
        demos = {0: self._demo(3, 0), 5: self._demo(1, 1), 9: self._demo(4, 2)}
        path = self._fixture(tmp_path / "types.hdf5", demos)
        raw = {}
        with h5py.File(path, "r+") as f:
            for demo_id, d in demos.items():
                n = d["actions"].shape[0]
                values = np.arange(n * 2, dtype=dtype).reshape(n, 2)
                raw[demo_id] = values
                for group in ("obs", "next_obs"):
                    f[f"data/demo_{demo_id}/{group}/depth"] = values
        ds = RobomimicDatasetAdapter().from_external(path)
        starts = {0: 0, 5: 3, 9: 4}
        indices = [7, 0, 3, 3, 5, 1]
        batch = ds.__getitems__(indices)
        assert batch["depth"].dtype == ds[0]["depth"].dtype
        for i, index in enumerate(indices):
            demo_id = max(d for d in starts if starts[d] <= index)
            expected = raw[demo_id][index - starts[demo_id]]
            np.testing.assert_array_equal(batch["depth"][i].numpy(), expected)
            np.testing.assert_array_equal(ds[index]["depth"].numpy(), expected)
        # Repeated indices must stay independent storage-wise.
        array = batch["depth"].numpy()
        before = array[3].copy()
        array[2] = 0
        np.testing.assert_array_equal(array[3], before)
        ds.close()

    @pytest.mark.parametrize("dtype", ["u8", ">u8"])
    def test_scalar_uint64_read_parity(self, tmp_path, dtype):
        demos = {0: self._demo(3, 0), 5: self._demo(1, 1), 9: self._demo(4, 2)}
        path = self._fixture(tmp_path / "scalar.hdf5", demos)
        extremes = np.array(
            [0, 1, 2**53 + 1, 2**63, 2**64 - 1, 0, 1, 2**53 + 1],
            dtype=np.uint64,
        )
        raw = {}
        with h5py.File(path, "r+") as f:
            offset = 0
            for demo_id, d in demos.items():
                n = d["actions"].shape[0]
                values = extremes[offset : offset + n].astype(dtype)
                offset += n
                raw[demo_id] = values
                for group in ("obs", "next_obs"):
                    f[f"data/demo_{demo_id}/{group}/stamp"] = values
                    f[f"data/demo_{demo_id}/{group}/vec"] = values.reshape(n, 1)
                    f[f"data/demo_{demo_id}/{group}/count"] = np.arange(
                        n, dtype=np.uint32
                    )
                    f[f"data/demo_{demo_id}/{group}/signed"] = (
                        np.arange(n, dtype=np.int64) - 1
                    )
                    f[f"data/demo_{demo_id}/{group}/real"] = (
                        np.arange(n, dtype=np.float64) / 4
                    )
        ds = RobomimicDatasetAdapter().from_external(path)
        starts = {0: 0, 5: 3, 9: 4}
        indices = [7, 0, 3, 3, 5, 1]
        batch = ds.__getitems__(indices)
        assert batch["stamp"].dtype == torch.uint64
        with h5py.File(path, "r") as f:
            for i, index in enumerate(indices):
                demo_id = max(d for d in starts if starts[d] <= index)
                row = index - starts[demo_id]
                expected = int(raw[demo_id][row])
                single = ds[index]["stamp"]
                assert single.shape == torch.Size([])
                assert single.dtype == torch.uint64
                assert single.item() == expected
                assert batch["stamp"][i].item() == expected
                assert ds[index]["next", "stamp"].item() == expected
                assert batch["next", "stamp"][i].item() == expected
                assert int(f[f"data/demo_{demo_id}/obs/stamp"][row]) == expected
                vec = ds[index]["vec"]
                assert vec.shape == torch.Size([1])
                assert vec.dtype == torch.uint64
                assert vec.item() == expected
                assert batch["vec"][i].shape == torch.Size([1])
                assert batch["vec"][i].item() == expected
                assert ds[index]["count"].dtype == torch.uint32
                assert ds[index]["count"].item() == row
                assert ds[index]["signed"].dtype == torch.int64
                assert ds[index]["signed"].item() == row - 1
                assert ds[index]["real"].dtype == torch.float64
                assert ds[index]["real"].item() == row / 4
        # Repeated indices must stay independent storage-wise.
        array = batch["stamp"].numpy()
        before = array[3].copy()
        array[2] = 0
        assert array[3] == before
        ds.close()

    def test_uint64_scalar_export_roundtrip(self, tmp_path):
        _, _, frames = self._exported(tmp_path)
        frames["stamp"] = torch.ones(8, dtype=torch.uint64)
        frames["next", "stamp"] = torch.full((8,), 2**64 - 1, dtype=torch.uint64)
        out = tmp_path / "stamp.hdf5"
        RobomimicDatasetAdapter(root=out, env_args=self.ENV_ARGS).to_external(
            TensorStorage(frames).as_dataset()
        )
        with h5py.File(out, "r") as f:
            for demo_id, n in ((0, 3), (5, 1), (9, 4)):
                grp = f[f"data/demo_{demo_id}"]
                assert grp["obs/stamp"].dtype == np.dtype("u8")
                np.testing.assert_array_equal(
                    grp["obs/stamp"][:], np.ones(n, dtype=np.uint64)
                )
                np.testing.assert_array_equal(
                    grp["next_obs/stamp"][:], np.full(n, 2**64 - 1, dtype=np.uint64)
                )
        ds = RobomimicDatasetAdapter().from_external(out)
        indices = [7, 0, 3, 3]
        batch = ds.__getitems__(indices)
        for i, index in enumerate(indices):
            single = ds[index]["stamp"]
            assert single.shape == torch.Size([])
            assert single.dtype == torch.uint64
            assert single.item() == 1
            assert batch["stamp"][i].item() == 1
            assert ds[index]["next", "stamp"].item() == 2**64 - 1
            assert batch["next", "stamp"][i].item() == 2**64 - 1
        ds.close()

    def test_custom_fields_ignored_with_warning(self, tmp_path, caplog):
        path = self._fixture(tmp_path / "fixture.hdf5")
        with h5py.File(path, "r+") as f:
            f["data/demo_0"].create_dataset("custom", data=np.zeros(3))
        logger = robomimic_adapter.torchrl_logger
        logger.addHandler(caplog.handler)
        try:
            ds = RobomimicDatasetAdapter().from_external(path)
        finally:
            logger.removeHandler(caplog.handler)
        assert "custom" not in ds[0].keys()
        assert any(
            "non-standard per-demo entries" in record.getMessage()
            for record in caplog.records
        )
        ds.close()

    def test_terminated_truncated_merge_and_exclude(self, tmp_path):
        _, _, frames = self._exported(tmp_path)
        frames["next", "terminated"] = frames["next", "done"].clone()
        frames["next", "truncated"] = torch.zeros(8, dtype=torch.bool)
        source = TensorStorage(frames).as_dataset()
        with pytest.raises(ValueError, match="must match"):
            RobomimicDatasetAdapter(
                root=tmp_path / "unmerged.hdf5", env_args=self.ENV_ARGS
            ).to_external(source)
        out = tmp_path / "merged.hdf5"
        RobomimicDatasetAdapter(
            root=out, env_args=self.ENV_ARGS, exclude_keys=["terminated", "truncated"]
        ).to_external(source)
        reimported = self._frames(RobomimicDatasetAdapter().from_external(out))
        keys = reimported.keys(include_nested=True)
        assert ("next", "terminated") not in keys
        assert ("next", "truncated") not in keys
        assert ("next", "done") in keys

    def test_root_next_flags_stored_as_obs(self, tmp_path):
        _, _, frames = self._exported(tmp_path)
        frames["flag"] = torch.arange(8, dtype=torch.float32)
        frames["next", "flag"] = torch.arange(8, dtype=torch.float32) + 100
        out = tmp_path / "flags.hdf5"
        RobomimicDatasetAdapter(root=out, env_args=self.ENV_ARGS).to_external(
            TensorStorage(frames).as_dataset()
        )
        with h5py.File(out, "r") as f:
            np.testing.assert_array_equal(f["data/demo_0/obs/flag"][()], np.arange(3))
            np.testing.assert_array_equal(
                f["data/demo_0/next_obs/flag"][()], np.arange(3) + 100
            )
        ds = RobomimicDatasetAdapter().from_external(out)
        assert ds[0]["flag"].item() == 0.0
        assert ds[0]["next", "flag"].item() == 100.0
        ds.close()

    def test_docstring(self):
        parser = doctest.DocTestParser()
        test = parser.get_doctest(
            RobomimicDatasetAdapter.__doc__, {}, "RobomimicDatasetAdapter", None, 0
        )
        assert doctest.DocTestRunner().run(test).failed == 0


def test_robomimic_adapter_optional_dependency(monkeypatch):
    monkeypatch.setattr(robomimic_adapter, "_has_h5py", False)
    with pytest.raises(ImportError, match="offline-data"):
        RobomimicDatasetAdapter()


if __name__ == "__main__":
    pytest.main([__file__, "--capture", "no", "--exitfirst"])
