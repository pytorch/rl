# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDictBase
from torch.utils.data import Dataset, IterableDataset

from .base import Storage


class DatasetStorage(Storage):
    """Read-only replay storage for a finite, map-style dataset.

    Mounting reads only the length. Keep the dataset and its row order fixed
    for the lifetime of the storage. Each integer index must return an
    unbatched TensorDict. When available, ``dataset.__getitems__(indices)``
    receives a list of indices and may return a list of rows or a batched
    TensorDict. Results are isolated from the source for in-place transforms.

    For a native bulk reader, implement ``read_batch(index)`` on the dataset.
    It receives a one-dimensional CPU int64 tensor of logical row indices
    and takes precedence over ``__getitems__``. Treat the indices as read-only.
    Return an owned TensorDict with batch size ``[index.numel()]`` in request
    order, with independently writable duplicates. Replay skips the defensive
    clone on this path. Do not return views into a cache or reusable buffer.

    Use :meth:`~torchrl.data.ReplayBuffer.from_dataset` to pair this storage
    with an :class:`~torchrl.data.ImmutableDatasetWriter`. Reopen the same
    snapshot on each worker. Checkpoint the source separately.

    Args:
        dataset (torch.utils.data.Dataset): the fixed snapshot to sample.
            Rename native ``index`` and ``index_generation`` fields before
            mounting, as replay uses these keys for sample metadata.

    .. seealso:: :class:`~torchrl.trainers.algorithms.configs.data.DatasetStorageConfig`

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from torch.utils.data import Subset
        >>> from torchrl.data import DatasetStorage
        >>> rows = TensorDict({"x": torch.arange(5)}, [5])
        >>> storage = DatasetStorage(Subset(rows, [4, 2, 1]))
        >>> storage[[1, 0, 1]]["x"]
        tensor([2, 4, 2])
    """

    def __init__(self, dataset: Dataset[TensorDictBase]) -> None:
        if isinstance(dataset, IterableDataset):
            raise TypeError("DatasetStorage requires a map-style dataset.")
        super().__init__(max_size=len(dataset))
        self.dataset = dataset

    def __len__(self) -> int:
        return self.max_size

    def contains(self, item: int | torch.Tensor) -> bool | torch.Tensor:
        return (item >= -len(self)) & (item < len(self))

    def get(self, index: Any) -> TensorDictBase:
        """Read one row or a batch in request order, preserving duplicates."""
        if isinstance(index, tuple) and len(index) == 1:
            index = index[0]
        if isinstance(index, slice):
            index = range(*index.indices(len(self)))
        # Map-style datasets take host indices, even when their data lives on GPU.
        index = torch.as_tensor(index, device="cpu")
        if not index.numel() or index.dtype not in (torch.int32, torch.int64):
            raise IndexError("Expected a nonempty integer index.")
        # SliceSampler's batch-time layout still needs just one batch read.
        shape = index.shape
        if index.ndim > 1:
            index = index.flatten()
        read_batch = getattr(self.dataset, "read_batch", None)
        owned = False
        if index.ndim == 0:
            data = self.dataset[range(len(self))[int(index)]]
        elif read_batch is not None:
            data = read_batch(index.long())
            owned = True
        elif isinstance(self.dataset, TensorDictBase):
            # Dense advanced indexing already owns its result. Materialize
            # lazy stacks, whose repeated rows can still refer to the source.
            data = self.dataset[index.long()].contiguous()
            owned = True
        else:
            indices = index.tolist()
            getitems = getattr(self.dataset, "__getitems__", None)
            if getitems is not None:
                data = getitems(indices)
            else:
                data = [self.dataset[i] for i in indices]
            if isinstance(data, list) and data and isinstance(data[0], TensorDictBase):
                data = torch.stack(data)
                owned = True
        if not isinstance(data, TensorDictBase):
            raise TypeError("DatasetStorage expects TensorDict rows.")
        if data.batch_size != index.shape:
            raise ValueError(
                f"Expected dataset batch size {index.shape}, got {data.batch_size}."
            )
        if "index" in data.keys() or "index_generation" in data.keys():
            raise ValueError(
                "Rename dataset fields 'index' and 'index_generation' before "
                "sampling. Replay reserves them for sample metadata."
            )
        # A scalar or a pre-collated batch may alias dataset tensors.
        if not owned:
            data = data.clone()
        return data.reshape(shape) if len(shape) > 1 else data

    def set(self, cursor: Any, data: Any, *, set_cursor: bool = True) -> None:
        raise RuntimeError("DatasetStorage is read-only.")

    def _empty(self) -> None:
        raise RuntimeError("DatasetStorage is read-only.")

    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Reopen the original dataset snapshot instead.")

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        raise NotImplementedError("Reopen the original dataset snapshot instead.")

    def dumps(self, path: str | Path) -> None:
        raise NotImplementedError("Reopen the original dataset snapshot instead.")

    def loads(self, path: str | Path) -> None:
        raise NotImplementedError("Reopen the original dataset snapshot instead.")
