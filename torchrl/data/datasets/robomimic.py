# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import importlib.util
import json
import os
import re
import tempfile
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import NestedKey, NonTensorStack, TensorDict, TensorDictBase
from tensordict.utils import unravel_key
from torch.utils.data import DataLoader, Dataset

from torchrl._utils import logger as torchrl_logger
from torchrl.data.datasets._adapter_utils import _validate_export_dtypes
from torchrl.data.replay_buffers.dataloader import tensordict_collate

__all__ = ["RobomimicDatasetAdapter"]

_has_h5py = importlib.util.find_spec("h5py") is not None

_DEFAULT_KEY_MAP: dict[str, NestedKey] = {
    "actions": "action",
    "rewards": ("next", "reward"),
    "dones": ("next", "done"),
    "states": "states",
}
_FIXED_FIELDS = ("actions", "rewards", "dones", "states")
# Canonical robomimic names: decimal without leading zeros, so that demo_2
# and demo_02 can never alias the same demonstration.
_DEMO_PATTERN = re.compile(r"demo_(0|[1-9][0-9]*)")
_MAX_DEMO_ID = 2**63 - 1
_NUMERIC_KINDS = "biuf"


def _key_tuple(key: NestedKey) -> tuple[str, ...]:
    key = unravel_key(key)
    return (key,) if isinstance(key, str) else tuple(key)


def _check_overlap(paths: Sequence[tuple[str, ...]]) -> None:
    if any(
        a == b[: len(a)] or b == a[: len(b)]
        for i, a in enumerate(paths)
        for b in paths[i + 1 :]
    ):
        raise ValueError(
            "key_map, episode_key and step_key contain duplicate or overlapping "
            "TensorDict keys."
        )


def _check_hdf5_name(name: str, what: str) -> None:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\0" in name
    ):
        raise ValueError(
            f"Invalid {what} {name!r}; names must be non-empty single HDF5 link "
            "components without '/', NUL, '.' or '..'."
        )


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{what} must be an integer, got {value!r}.")
    return int(value)


def _demo_id(name: str) -> int | None:
    match = _DEMO_PATTERN.fullmatch(name)
    if match is None:
        return None
    value = int(match.group(1))
    return value if value <= _MAX_DEMO_ID else None


def _read_filter_dataset(
    dataset: Any, demo_ids: set[int], name: str
) -> tuple[int, ...]:
    if dataset.ndim != 1 or dataset.dtype.kind not in "OS":
        raise ValueError(
            f"Filter key {name!r} must be a one-dimensional string dataset of "
            "demonstration names."
        )
    entries = dataset[()]
    ids: list[int] = []
    seen: set[int] = set()
    for entry in np.atleast_1d(entries):
        if isinstance(entry, bytes):
            entry = entry.decode("utf-8")
        if not isinstance(entry, str):
            raise ValueError(
                f"Filter key {name!r} contains a non-string entry {entry!r}."
            )
        demo_id = _demo_id(entry)
        if demo_id is None or demo_id not in demo_ids:
            raise ValueError(
                f"Filter key {name!r} references unknown demonstration {entry!r}."
            )
        if demo_id in seen:
            raise ValueError(
                f"Filter key {name!r} lists demonstration {entry!r} more than once."
            )
        seen.add(demo_id)
        ids.append(demo_id)
    return tuple(ids)


def _scan_file(
    file: Any,
    h5py: Any,
    *,
    obs_keys: Sequence[str] | None,
    load_next_obs: bool,
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]]]:
    """Read demonstration metadata and filter keys without loading sample data."""
    if "data" not in file or not isinstance(file["data"], h5py.Group):
        raise ValueError("Not a robomimic dataset: missing root 'data' group.")
    data = file["data"]
    demo_ids: list[int] = []
    for name in data:
        demo_id = _demo_id(name)
        if demo_id is not None:
            demo_ids.append(demo_id)
        elif name != "mask":
            raise ValueError(
                f"Unexpected entry {name!r} under 'data'; expected demonstration "
                "groups named 'demo_<id>' with canonical decimal ids (no leading "
                "zeros, at most 2**63 - 1) and an optional 'mask' group."
            )
    if not demo_ids:
        raise ValueError("The dataset contains no demonstration groups.")
    demo_ids.sort()
    known = set(demo_ids)

    lengths: dict[int, int] = {}
    schema: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    extra_fields: set[str] = set()
    has_states: bool | None = None
    obs_names: tuple[str, ...] | None = None
    for demo_id in demo_ids:
        grp = data[f"demo_{demo_id}"]
        num_samples = grp.attrs.get("num_samples")
        if num_samples is None:
            raise ValueError(f"demo_{demo_id} is missing the 'num_samples' attribute.")
        length = _as_int(num_samples, f"demo_{demo_id} 'num_samples'")
        if length < 1:
            raise ValueError(
                f"demo_{demo_id} has num_samples={length}; robomimic demonstrations "
                "must contain at least one sample."
            )
        lengths[demo_id] = length
        for field in ("actions", "rewards", "dones"):
            if field not in grp:
                raise ValueError(f"demo_{demo_id} is missing the {field!r} dataset.")
        if has_states is None:
            has_states = "states" in grp
        elif ("states" in grp) != has_states:
            raise ValueError(
                "'states' must be present in every demonstration or in none; "
                f"demo_{demo_id} disagrees with the first demonstration."
            )
        for group_name in ("obs", "next_obs") if load_next_obs else ("obs",):
            if group_name not in grp:
                raise ValueError(f"demo_{demo_id} is missing the {group_name!r} group.")
        names = tuple(sorted(grp["obs"].keys()))
        if obs_names is None:
            obs_names = names
        elif names != obs_names:
            raise ValueError(
                "Observation keys differ between demonstrations; "
                f"demo_{demo_id} has {names}, expected {obs_names}."
            )
        if load_next_obs and tuple(sorted(grp["next_obs"].keys())) != names:
            raise ValueError(
                f"demo_{demo_id} has next_obs keys different from its obs keys; "
                "robomimic requires matching observation modalities."
            )
        fields = {f: grp[f] for f in _FIXED_FIELDS if f in grp}
        fields.update({f"obs/{k}": grp["obs"][k] for k in names})
        if load_next_obs:
            fields.update({f"next_obs/{k}": grp["next_obs"][k] for k in names})
        for path, dataset in fields.items():
            if not isinstance(dataset, h5py.Dataset):
                raise ValueError(f"demo_{demo_id}/{path} is not a dataset.")
            if dataset.ndim < 1 or dataset.shape[0] != length:
                raise ValueError(
                    f"demo_{demo_id}/{path} has shape {tuple(dataset.shape)}, "
                    f"expected first dimension num_samples={length}."
                )
            if dataset.dtype.kind not in _NUMERIC_KINDS:
                raise ValueError(
                    f"demo_{demo_id}/{path} has non-numeric dtype {dataset.dtype}; "
                    "robomimic sample data must be numeric arrays."
                )
            signature = (tuple(dataset.shape[1:]), dataset.dtype)
            expected = schema.setdefault(path, signature)
            if signature != expected:
                raise ValueError(
                    f"demo_{demo_id}/{path} has shape/dtype {signature}, but "
                    f"previous demonstrations have {expected}."
                )
        extra_fields.update(
            entry
            for entry in grp
            if entry not in ("actions", "rewards", "dones", "states", "obs", "next_obs")
        )

    if extra_fields:
        torchrl_logger.warning(
            "Ignoring non-standard per-demo entries %s; only actions, rewards, "
            "dones, states, obs and next_obs are imported.",
            sorted(extra_fields),
        )
    total = data.attrs.get("total")
    if total is not None:
        total = _as_int(total, "The 'total' attribute")
        if total != sum(lengths.values()):
            raise ValueError(
                f"The 'total' attribute is {total}, but the demonstrations sum "
                f"to {sum(lengths.values())} samples."
            )

    env_args = data.attrs.get("env_args")
    if env_args is not None:
        if isinstance(env_args, bytes):
            env_args = env_args.decode("utf-8")
        try:
            env_args = json.loads(env_args)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "The 'env_args' attribute is not a valid JSON string."
            ) from error
        if not isinstance(env_args, dict):
            raise ValueError("The 'env_args' attribute must be a JSON object.")

    filters: dict[str, tuple[int, ...]] = {}
    for location in ("mask", "data/mask"):
        if location not in file:
            continue
        group = file[location]
        if not isinstance(group, h5py.Group):
            raise ValueError(f"{location!r} must be a group of filter keys.")
        for name in group:
            if name in filters:
                raise ValueError(
                    f"Filter key {name!r} appears both under 'mask' and 'data/mask'."
                )
            filters[name] = _read_filter_dataset(group[name], known, name)

    if obs_keys is not None:
        missing = [key for key in obs_keys if key not in (obs_names or ())]
        if missing:
            raise ValueError(
                f"Requested observation keys {missing} are not in the dataset; "
                f"available keys: {list(obs_names or ())}."
            )
    metadata = {
        "demo_ids": tuple(demo_ids),
        "lengths": lengths,
        "schema": schema,
        "has_states": bool(has_states),
        "obs_names": obs_names or (),
        "env_args": env_args,
    }
    return metadata, filters


class _RobomimicDataset(Dataset[TensorDictBase]):
    """Lazy map-style view over the transitions of a robomimic HDF5 file."""

    def __init__(
        self,
        path: Path,
        *,
        metadata: dict[str, Any],
        selected: Sequence[int],
        key_map: dict[str, NestedKey],
        episode_key: NestedKey,
        step_key: NestedKey,
        obs_keys: Sequence[str] | None,
        load_next_obs: bool,
        filters: dict[str, tuple[int, ...]],
        h5py: Any,
    ) -> None:
        self.path = Path(path)
        self.demo_ids = tuple(selected)
        self.env_args = metadata["env_args"]
        self.filter_keys = dict(filters)
        self._h5py = h5py
        self._lengths = tuple(metadata["lengths"][demo] for demo in selected)
        offsets = [0]
        for length in self._lengths:
            offsets.append(offsets[-1] + length)
        self._offsets = tuple(offsets)
        self._episode_key = _key_tuple(episode_key)
        self._step_key = _key_tuple(step_key)
        names = metadata["obs_names"]
        if obs_keys is not None:
            names = tuple(key for key in names if key in set(obs_keys))
        entries: list[tuple[tuple[str, ...], str, bool]] = []
        for field in _FIXED_FIELDS:
            if field == "states" and not metadata["has_states"]:
                continue
            entries.append((_key_tuple(key_map[field]), field, field == "dones"))
        for name in names:
            target = _key_tuple(key_map.get(name, name))
            entries.append((target, f"obs/{name}", False))
            if load_next_obs:
                entries.append((("next", *target), f"next_obs/{name}", False))
        self._entries = tuple(entries)
        self._file = None
        self._pid = None

    @property
    def _h5(self) -> Any:
        pid = os.getpid()
        if self._file is None or self._pid != pid:
            if self._file is not None:
                # A handle inherited through fork belongs to the parent process.
                with suppress(Exception):
                    self._file.close()
            self._file = self._h5py.File(self.path, "r")
            self._pid = pid
        return self._file

    def close(self) -> None:
        """Close the underlying HDF5 handle; the next read reopens the file."""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._pid = None

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def __getstate__(self) -> dict[str, Any]:
        state = {**self.__dict__, "_file": None, "_pid": None}
        del state["_h5py"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._h5py = importlib.import_module("h5py")

    def __len__(self) -> int:
        return self._offsets[-1]

    def _locate(self, index: int) -> tuple[int, int, int]:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"Indices must be integers, got {type(index).__name__}.")
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(
                f"Index {index} is out of range for a dataset of length {len(self)}."
            )
        position = bisect_right(self._offsets, index) - 1
        return position, self.demo_ids[position], index - self._offsets[position]

    def _to_array(
        self, array: np.ndarray | np.generic, *, done: bool, where: str
    ) -> np.ndarray:
        # torch.as_tensor rejects non-native byte order and uint64 NumPy
        # scalars; np.asarray normalizes both without copying native arrays.
        array = np.asarray(array, dtype=array.dtype.newbyteorder("="))
        if done:
            if not ((array == 0) | (array == 1)).all():
                raise ValueError(
                    f"Non-binary done value in {where}; robomimic dones must be "
                    "0 or 1 to convert to boolean TensorDict flags."
                )
            return array.astype(np.bool_)
        return array

    def __getitem__(self, index: int) -> TensorDictBase:
        position, demo_id, row = self._locate(index)
        grp = self._h5[f"data/demo_{demo_id}"]
        result = TensorDict({}, [])
        for key, path, done in self._entries:
            result.set(
                key,
                torch.as_tensor(
                    self._to_array(
                        grp[path][row], done=done, where=f"demo_{demo_id}/{path}"
                    )
                ),
            )
        result.set(self._episode_key, torch.tensor(demo_id, dtype=torch.int64))
        result.set(self._step_key, torch.tensor(row, dtype=torch.int64))
        return result

    def __getitems__(self, indices: list[int]) -> TensorDictBase:
        if not indices:
            return TensorDict({}, [0])
        located = [self._locate(index) for index in indices]
        result = TensorDict({}, [len(indices)])
        by_demo: dict[int, list[tuple[int, int]]] = {}
        for out_pos, (position, _, row) in enumerate(located):
            by_demo.setdefault(position, []).append((out_pos, row))
        # Gather and scatter in NumPy: torch index_put is not implemented for
        # uint16/uint32/uint64, which single-row reads support.
        columns: dict[tuple[str, ...], np.ndarray] = {}
        for position, requests in by_demo.items():
            demo_id = self.demo_ids[position]
            grp = self._h5[f"data/demo_{demo_id}"]
            rows = sorted({row for _, row in requests})
            local = {row: i for i, row in enumerate(rows)}
            gather = np.array([local[row] for _, row in requests])
            out_positions = np.array([out_pos for out_pos, _ in requests])
            for key, path, done in self._entries:
                batch = self._to_array(
                    grp[path][rows], done=done, where=f"demo_{demo_id}/{path}"
                )
                column = columns.get(key)
                if column is None:
                    column = np.empty(
                        (len(indices), *batch.shape[1:]), dtype=batch.dtype
                    )
                    columns[key] = column
                # Advanced indexing copies, so repeated indices stay independent.
                column[out_positions] = batch[gather]
        for key, column in columns.items():
            result.set(key, torch.as_tensor(column))
        result.set(
            self._episode_key,
            torch.tensor([demo_id for _, demo_id, _ in located], dtype=torch.int64),
        )
        result.set(
            self._step_key,
            torch.tensor([row for _, _, row in located], dtype=torch.int64),
        )
        return result

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(path={str(self.path)!r}, "
            f"demos={list(self.demo_ids)}, transitions={len(self)})"
        )


class RobomimicDatasetAdapter:
    """Exchange demonstration data between TorchRL and robomimic HDF5 files.

    `robomimic <https://robomimic.github.io/>`_ stores offline demonstrations
    as a single HDF5 file: a ``data`` group with one ``demo_<id>`` group per
    trajectory, each holding ``actions``, ``rewards``, ``dones``, an ``obs``
    group, a ``next_obs`` group with the same modalities, and optional
    ``states``. Named train/validation splits are stored as string arrays of
    demonstration names under a ``mask`` group (filter keys). This adapter
    implements the :class:`~torchrl.data.datasets.ReplayDatasetAdapter`
    protocol for that format; the native external object is the file path.

    Import (:meth:`from_external`) returns a lazy, finite map-style dataset
    with one unbatched :class:`~tensordict.TensorDict` per transition, ordered
    by increasing demonstration number and then by time step. Only the
    requested row is read from disk on access, so large image datasets are
    never materialized in full. Observation modalities map to root TensorDict
    keys, ``next_obs`` modalities to the same keys under ``"next"``, and
    ``actions``/``rewards``/``dones``/``states`` to ``"action"``,
    ``("next", "reward")``, ``("next", "done")`` and ``"states"`` by default;
    ``key_map`` overrides any of these names. Each item also carries the
    original demonstration number and the within-demo step index under
    ``episode_key`` and ``step_key``, preserving episode boundaries and sparse
    demonstration numbering for trajectory samplers. Demonstration groups must
    use canonical names ``demo_<id>`` with decimal ids without leading zeros
    (``demo_02`` is rejected, not aliased to ``demo_2``); ids must fit in
    ``[0, 2**63 - 1]``. Stored tensor shapes and dtypes are preserved, except
    ``dones``, which are normalized to boolean flags (non-binary values are
    rejected), and non-native byte order, which is converted to native so
    single-row and batched reads support the same dtypes (including ``uint16``,
    ``uint32`` and ``uint64``). The returned dataset exposes
    ``demo_ids``, ``env_args`` and ``filter_keys`` attributes and a ``close``
    method; it reopens its HDF5 handle per process, so DataLoader workers
    under both fork and spawn read safely.

    Export (:meth:`to_external`) writes ordered TensorDict frames to a new
    HDF5 file at ``root`` and returns its path. Frames must be grouped by
    demonstration, with consecutive steps within each group;
    :meth:`~torchrl.data.ReplayBuffer.export` can order them using
    ``trajectory_key`` and ``step_key``. Demonstration numbers may be sparse
    and are preserved as ``demo_<id>`` group names. Next observations and
    terminal flags must be supplied explicitly under ``"next"`` keys: export
    never synthesizes ``next_obs`` by shifting observations, so the first
    frame of one demonstration can never leak into the last frame of the
    previous one. Data is streamed to disk in ``batch_size`` chunks through
    resizable datasets, keeping host memory proportional to one batch (plus
    O(number of demonstrations) bookkeeping). Every batch is checked against
    the source's declared length, so a source returning short batches fails
    loudly instead of silently dropping rows. Existing files are protected:
    export refuses to overwrite ``root`` unless ``overwrite=True`` and
    publishes atomically and exclusively (a file created concurrently after
    the initial check is never replaced), writes through a temporary file,
    and removes the temporary file on failure.

    Limitations. robomimic ``dones`` conflate termination and truncation;
    TorchRL ``("next", "terminated")`` and ``("next", "truncated")`` cannot be
    represented separately: merge them into ``("next", "done")`` explicitly
    before export and pass both original keys to ``exclude_keys``, otherwise
    export refuses the unmatched observations. Flags stored under the same
    name at the root and under ``"next"`` are treated as observation
    modalities, not terminal flags. Per-step numbers are not stored in the
    format, so only the order of steps within a demonstration is preserved,
    not their absolute values. Per-demo ``model_file`` and other custom
    attributes are not imported; non-standard per-demo datasets are ignored
    with a warning (only ``actions``, ``rewards``, ``dones``, ``states``,
    ``obs`` and ``next_obs`` are read). When present, the ``data`` group's
    ``total`` attribute is checked against the sum of demonstration lengths.
    Non-tensor entries are not supported. robomimic conventions recommend
    ``uint8`` channel-last images and actions normalized to [-1, 1]; the
    adapter preserves whatever is stored and does not enforce these
    conventions. Closing the dataset releases its handle, but some platforms
    keep the file locked briefly afterwards; do not assume the path can be
    rewritten immediately after ``close`` on every platform.

    References:
        Mandlekar et al., "What Matters in Learning from Offline Human
        Demonstrations for Robot Manipulation", CoRL 2021.
        https://arxiv.org/abs/2108.03298

    Keyword Args:
        root (str, Path or None, optional): destination HDF5 file for export.
            Defaults to ``None``; required for export. The parent directory
            is created if missing.
        overwrite (bool, optional): whether export may replace an existing
            ``root`` file. Defaults to ``False``; an existing file raises
            ``FileExistsError`` and is left untouched on any failure, including
            a file created concurrently while the export is running. The
            exclusive publish uses a hard link, so the destination directory
            must be on a filesystem that supports hard links.
        env_args (Mapping or str or None, optional): environment metadata
            written to the ``data`` group's ``env_args`` attribute, as a JSON
            object with ``env_name``, ``type`` and ``env_kwargs`` keys, matching
            the native robomimic contract: ``type`` is an integer ``EnvType``
            (1=robosuite, 2=gym, 3=ig_momart), not a string such as
            ``"robosuite"``. Other integer values are accepted and written
            verbatim; whether the training environment supports them is not
            validated. Extra keys are preserved verbatim. A JSON string
            is accepted and validated. Defaults to ``None``; required for
            export.
        key_map (Mapping[str, NestedKey] or None, optional): overrides from
            robomimic field or observation names to TensorDict keys, used in
            both directions. Defaults to ``None``, using ``"action"``,
            ``("next", "reward")``, ``("next", "done")``, ``"states"`` and
            identity mapping for observation modalities. Observation names must
            be valid single HDF5 link components and must not collide with the
            fixed field names; observation targets must not start with
            ``"next"``; duplicate or overlapping targets are refused. Nested
            source observation keys require an explicit entry on export.
        episode_key (NestedKey, optional): source key holding the integer
            demonstration number, and imported key where it is written.
            Defaults to ``"episode"``.
        step_key (NestedKey, optional): source key holding the integer
            within-demo step, and imported key where it is written. Defaults
            to ``"step"``. Steps must be non-negative and consecutive within
            each demonstration on export; their absolute values are not
            stored.
        exclude_keys (Sequence[NestedKey] or None, optional): source keys (and
            their ``"next"`` counterparts) ignored on export. Defaults to
            ``None``. Cannot overlap mapped fields or the metadata keys.
        obs_keys (Sequence[str] or None, optional): import-only selection of
            robomimic observation modality names to read. Defaults to
            ``None``, reading every stored modality. Use it to skip large
            image modalities when only low-dimensional data is needed.
        filter_key (str or None, optional): import-only named split; only
            demonstrations listed under ``mask/<filter_key>`` are exposed.
            Defaults to ``None``. Mutually exclusive with ``demo_ids``.
        demo_ids (Sequence[int] or None, optional): import-only explicit
            demonstration numbers to expose, in any order (sorted
            numerically). Defaults to ``None``. Numbers must lie in
            ``[0, 2**63 - 1]``; unknown or duplicate numbers are refused.
            Mutually exclusive with ``filter_key``.
        load_next_obs (bool, optional): whether import reads the ``next_obs``
            group. Defaults to ``True``. When ``False``, files without
            ``next_obs`` are accepted and items carry no next observations.
        mask (Mapping[str, Sequence[int]] or None, optional): named filter
            keys written on export, mapping split names to demonstration
            numbers. Defaults to ``None``. Names must be valid single HDF5
            link components (non-empty, no ``"/"``, NUL, ``"."`` or ``".."``);
            numbers must be unique per split, lie in ``[0, 2**63 - 1]`` and
            refer to exported demonstrations.
        batch_size (int, optional): maximum frames written per export batch.
            Defaults to 256. Reduce for large cameras to limit host staging
            memory. Import batching is controlled by the caller's DataLoader,
            not by this argument.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from torchrl.data import LazyTensorStorage, ReplayBuffer
        >>> from torchrl.data.datasets import RobomimicDatasetAdapter
        >>> replay = ReplayBuffer(storage=LazyTensorStorage(4))
        >>> _ = replay.extend(TensorDict({
        ...     "state": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        ...     ("next", "state"): torch.arange(2, 10, dtype=torch.float32).reshape(4, 2),
        ...     "action": torch.zeros(4, 1),
        ...     ("next", "reward"): torch.zeros(4, 1),
        ...     ("next", "done"): torch.tensor([False, True, False, True])[:, None],
        ...     "episode": torch.tensor([1, 1, 0, 0]),
        ...     "step": torch.tensor([1, 0, 1, 0]),
        ... }, [4]))
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     adapter = RobomimicDatasetAdapter(
        ...         root=Path(directory) / "demos.hdf5",
        ...         env_args={"env_name": "Lift", "type": 1, "env_kwargs": {}},
        ...         mask={"valid": [0]},
        ...     )
        ...     path = replay.export(adapter, trajectory_key="episode", step_key="step")
        ...     demos = adapter.from_external(path)
        ...     valid = RobomimicDatasetAdapter(filter_key="valid").from_external(path)
        ...     len(demos), len(valid), demos.demo_ids
        ...     demos[1]["state"]
        ...     demos.close()
        (4, 2, (0, 1))
        tensor([4., 5.])

    .. seealso::
        :class:`~torchrl.data.datasets.ReplayDatasetAdapter` for the protocol,
        :class:`~torchrl.data.datasets.LeRobotDatasetAdapter` and
        :class:`~torchrl.data.datasets.HuggingFaceDatasetAdapter` for other
        format integrations, and :meth:`~torchrl.data.ReplayBuffer.export`
        for ordering replay data by trajectory.
    """

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        overwrite: bool = False,
        env_args: Mapping[str, Any] | str | None = None,
        key_map: Mapping[str, NestedKey] | None = None,
        episode_key: NestedKey = "episode",
        step_key: NestedKey = "step",
        exclude_keys: Sequence[NestedKey] | None = None,
        obs_keys: Sequence[str] | None = None,
        filter_key: str | None = None,
        demo_ids: Sequence[int] | None = None,
        load_next_obs: bool = True,
        mask: Mapping[str, Sequence[int]] | None = None,
        batch_size: int = 256,
    ) -> None:
        if not _has_h5py:
            raise ImportError(
                "RobomimicDatasetAdapter requires the `h5py` package. Install "
                "it directly or install TorchRL with the `offline-data` extra."
            )
        import h5py

        self._h5py = h5py
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.batch_size = batch_size
        if root is not None and not isinstance(root, (str, Path)):
            raise TypeError("root must be a str or Path.")
        self.root = Path(root) if root is not None else None
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a bool.")
        self.overwrite = overwrite
        if not isinstance(load_next_obs, bool):
            raise TypeError("load_next_obs must be a bool.")
        self.load_next_obs = load_next_obs

        self.key_map = {**_DEFAULT_KEY_MAP, **(key_map or {})}
        targets = [_key_tuple(value) for value in self.key_map.values()]
        self.episode_key = _key_tuple(episode_key)
        self.step_key = _key_tuple(step_key)
        _check_overlap([*targets, self.episode_key, self.step_key])
        for name, target in self.key_map.items():
            if name not in _FIXED_FIELDS:
                _check_hdf5_name(name, "key_map observation name")
                if _key_tuple(target)[0] == "next":
                    raise ValueError(
                        f"Observation mapping {name!r} targets a key under 'next'; "
                        "imported observations live at the root and their next "
                        "counterparts are derived automatically."
                    )
        self.exclude_keys = tuple(_key_tuple(key) for key in (exclude_keys or ()))
        _check_overlap([*targets, self.episode_key, self.step_key, *self.exclude_keys])

        if obs_keys is not None:
            obs_keys = tuple(obs_keys)
            if any(not isinstance(key, str) or not key for key in obs_keys):
                raise ValueError("obs_keys must be non-empty modality names.")
            if len(set(obs_keys)) != len(obs_keys):
                raise ValueError("obs_keys contains duplicate names.")
        self.obs_keys = obs_keys
        if filter_key is not None and demo_ids is not None:
            raise ValueError("Pass either filter_key or demo_ids, not both.")
        if filter_key is not None and (
            not isinstance(filter_key, str) or not filter_key
        ):
            raise ValueError("filter_key must be a non-empty string.")
        self.filter_key = filter_key
        if demo_ids is not None:
            demo_ids = tuple(_as_int(demo, "demo_ids entries") for demo in demo_ids)
            if any(not 0 <= demo <= _MAX_DEMO_ID for demo in demo_ids):
                raise ValueError(
                    f"demo_ids must be in [0, {_MAX_DEMO_ID}] to match canonical "
                    "robomimic demonstration names."
                )
            if len(set(demo_ids)) != len(demo_ids):
                raise ValueError("demo_ids contains duplicate demonstration numbers.")
        self.demo_ids = demo_ids

        self._env_args_json = self._validate_env_args(env_args)
        self.mask = self._validate_mask(mask)

    @staticmethod
    def _validate_env_args(env_args: Mapping[str, Any] | str | None) -> str | None:
        if env_args is None:
            return None
        if isinstance(env_args, str):
            try:
                env_args = json.loads(env_args)
            except ValueError as error:
                raise ValueError("env_args must be a valid JSON string.") from error
        if not isinstance(env_args, Mapping):
            raise TypeError("env_args must be a mapping or a JSON string.")
        missing = {"env_name", "type", "env_kwargs"} - set(env_args)
        if missing:
            raise ValueError(
                f"env_args is missing required keys {sorted(missing)}; robomimic "
                "expects env_name, type and env_kwargs."
            )
        env_type = env_args["type"]
        if isinstance(env_type, bool) or not isinstance(env_type, (int, np.integer)):
            raise ValueError(
                "env_args['type'] must be an integer robomimic EnvType "
                "(1=robosuite, 2=gym, 3=ig_momart), not a string such as "
                "'robosuite'; native robomimic reads this field as an integer."
            )
        try:
            payload = dict(env_args)
            payload["type"] = int(env_type)
            return json.dumps(payload)
        except (TypeError, ValueError) as error:
            raise ValueError("env_args must be JSON-serializable.") from error

    @staticmethod
    def _validate_mask(
        mask: Mapping[str, Sequence[int]] | None,
    ) -> dict[str, tuple[int, ...]]:
        validated: dict[str, tuple[int, ...]] = {}
        for name, demos in (mask or {}).items():
            _check_hdf5_name(name, "filter key name")
            ids = tuple(_as_int(demo, f"mask[{name!r}] entries") for demo in demos)
            if any(not 0 <= demo <= _MAX_DEMO_ID for demo in ids):
                raise ValueError(
                    f"mask[{name!r}] demonstration numbers must be in "
                    f"[0, {_MAX_DEMO_ID}]."
                )
            if len(set(ids)) != len(ids):
                raise ValueError(
                    f"mask[{name!r}] lists the same demonstration more than once."
                )
            validated[name] = ids
        return validated

    def from_external(self, dataset: str | Path, /) -> Dataset[TensorDictBase]:
        """Expose a robomimic HDF5 file as a lazy TensorDict dataset.

        Args:
            dataset (str or Path): path to a robomimic-format HDF5 file. The
                file is scanned for structure and metadata at construction;
                sample data is read per access. Keep the file fixed while the
                returned dataset is in use.

        Returns:
            Dataset[TensorDictBase]: one unbatched TensorDict per transition,
            ordered by demonstration number then step, with ``demo_ids``,
            ``env_args`` and ``filter_keys`` attributes and a ``close``
            method. Use :func:`~torchrl.data.tensordict_collate` as the
            DataLoader ``collate_fn`` to read batches, including with worker
            processes.
        """
        path = Path(dataset)
        if not path.is_file():
            raise FileNotFoundError(f"No robomimic HDF5 file at {path}.")
        with self._h5py.File(path, "r") as file:
            metadata, filters = _scan_file(
                file,
                self._h5py,
                obs_keys=self.obs_keys,
                load_next_obs=self.load_next_obs,
            )
        if self.filter_key is not None:
            if self.filter_key not in filters:
                raise ValueError(
                    f"Unknown filter key {self.filter_key!r}; available keys: "
                    f"{sorted(filters)}."
                )
            selected = sorted(filters[self.filter_key])
        elif self.demo_ids is not None:
            known = set(metadata["demo_ids"])
            unknown = [demo for demo in self.demo_ids if demo not in known]
            if unknown:
                raise ValueError(
                    f"Unknown demonstration numbers {unknown}; available: "
                    f"{sorted(known)}."
                )
            selected = sorted(self.demo_ids)
        else:
            selected = list(metadata["demo_ids"])

        names = metadata["obs_names"]
        if self.obs_keys is not None:
            names = tuple(name for name in names if name in set(self.obs_keys))
        targets = [
            _key_tuple(self.key_map[field])
            for field in _FIXED_FIELDS
            if field != "states" or metadata["has_states"]
        ]
        for name in names:
            target = _key_tuple(self.key_map.get(name, name))
            targets.append(target)
            if self.load_next_obs:
                targets.append(("next", *target))
        _check_overlap([*targets, self.episode_key, self.step_key])
        return _RobomimicDataset(
            path,
            metadata=metadata,
            selected=selected,
            key_map=dict(self.key_map),
            episode_key=self.episode_key,
            step_key=self.step_key,
            obs_keys=self.obs_keys,
            load_next_obs=self.load_next_obs,
            filters=filters,
            h5py=self._h5py,
        )

    def _collate(self, batch: Any, *, dtypes: dict[NestedKey, torch.dtype]) -> Any:
        if self.exclude_keys:
            drop = [
                key
                for item in (batch if isinstance(batch, list) else [batch])
                if isinstance(item, TensorDictBase)
                for key in self.exclude_keys
            ]
            drop = list(dict.fromkeys(drop))
            next_drop = [("next", *key) for key in drop]
            if isinstance(batch, list):
                batch = [
                    item.exclude(*drop, *next_drop)
                    if isinstance(item, TensorDictBase)
                    else item
                    for item in batch
                ]
            elif isinstance(batch, TensorDictBase):
                batch = batch.exclude(*drop, *next_drop)
        _validate_export_dtypes(batch, dtypes=dtypes)
        return tensordict_collate(batch)

    def _export_plan(
        self, batch: TensorDictBase
    ) -> list[tuple[tuple[str, ...], str, str]]:
        """Map source leaf keys to (kind, hdf5 name) export fields."""
        fixed_inverse = {
            _key_tuple(self.key_map[field]): field for field in _FIXED_FIELDS
        }
        obs_inverse = {
            _key_tuple(target): name
            for name, target in self.key_map.items()
            if name not in _FIXED_FIELDS
        }
        metadata = {self.episode_key, self.step_key}
        plan: list[tuple[tuple[str, ...], str, str]] = []
        seen: set[tuple[str, str]] = set()
        # leaves_only=True hides non-tensor leaves, so iterate all nodes and
        # skip intermediate TensorDicts to catch them. NonTensorStack is a
        # TensorDictBase subclass but is a non-tensor leaf, not a namespace.
        for key, value in batch.items(include_nested=True, leaves_only=False):
            if isinstance(value, TensorDictBase) and not isinstance(
                value, NonTensorStack
            ):
                continue
            key = _key_tuple(key)
            if key in metadata:
                continue
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"robomimic export does not support non-tensor entry at key "
                    f"{key!r} of type {type(value).__name__}."
                )
            if key in fixed_inverse:
                plan.append((key, fixed_inverse[key], fixed_inverse[key]))
                continue
            if key[0] == "next":
                kind, rest = "next_obs", key[1:]
            else:
                kind, rest = "obs", key
            if rest in fixed_inverse or rest in metadata:
                raise ValueError(
                    f"Key {key!r} conflicts with a mapped field or metadata key."
                )
            if rest in obs_inverse:
                name = obs_inverse[rest]
            elif len(rest) == 1:
                name = rest[0]
            else:
                raise ValueError(
                    f"Nested observation key {key!r} has no robomimic name; "
                    "add an explicit key_map entry or exclude it."
                )
            _check_hdf5_name(name, "observation name")
            if name in _FIXED_FIELDS:
                raise ValueError(
                    f"Observation name {name!r} is reserved for a robomimic fixed "
                    "field; rename the key or map it to a different name."
                )
            if (kind, name) in seen:
                raise ValueError(
                    f"Duplicate robomimic {kind} name {name!r}; two source keys "
                    "would write the same dataset."
                )
            seen.add((kind, name))
            plan.append((key, kind, name))
        obs_names = {name for _, kind, name in plan if kind == "obs"}
        next_names = {name for _, kind, name in plan if kind == "next_obs"}
        if obs_names != next_names:
            missing_next = sorted(obs_names - next_names)
            missing_obs = sorted(next_names - obs_names)
            raise ValueError(
                "Observations and next observations must match; missing next "
                f"observations for {missing_next}, missing observations for "
                f"{missing_obs}. Supply next values explicitly; export never "
                "shifts observations across steps or demonstrations."
            )
        if not any(kind == "actions" for _, kind, _ in plan):
            raise ValueError("robomimic export requires an 'actions' field.")
        for field in ("rewards", "dones"):
            if not any(kind == field for _, kind, _ in plan):
                raise ValueError(f"robomimic export requires a {field!r} field.")
        # The written names must map back to distinct TensorDict keys on import.
        import_targets: list[tuple[str, ...]] = []
        for key, kind, name in plan:
            if kind == "next_obs":
                continue
            if kind in _FIXED_FIELDS:
                import_targets.append(key)
            else:
                target = _key_tuple(self.key_map.get(name, name))
                import_targets.extend((target, ("next", *target)))
        _check_overlap([*import_targets, self.episode_key, self.step_key])
        return plan

    @staticmethod
    def _field_array(
        batch: TensorDictBase, key: tuple[str, ...], kind: str
    ) -> np.ndarray:
        value = batch.get(key)
        if value.layout != torch.strided or value.is_quantized or value.is_complex():
            raise TypeError(
                f"robomimic export does not support tensor layout or dtype at "
                f"key {key!r}: {value.layout}, {value.dtype}."
            )
        if kind == "dones":
            if not ((value == 0) | (value == 1)).all():
                raise ValueError(
                    f"Non-binary done value at key {key!r}; robomimic dones "
                    "must be 0 or 1."
                )
        # HDF5 writes host arrays. Move user-provided tensors in batches.
        try:
            array = value.detach().cpu().numpy()
        except (TypeError, RuntimeError) as error:
            raise TypeError(
                f"Cannot convert robomimic field at key {key!r} with dtype "
                f"{value.dtype} to NumPy."
            ) from error
        if kind == "dones" and array.dtype == np.bool_:
            array = array.astype(np.uint8)
        return array

    def to_external(self, dataset: Dataset[TensorDictBase], /) -> Path:
        """Write ordered TensorDict frames to a new robomimic HDF5 file.

        Args:
            dataset (Dataset[TensorDictBase]): finite map-style source with
                unbatched frames, grouped by demonstration number and ordered
                by consecutive step within each group. Demonstration numbers
                must increase across groups, lie in ``[0, 2**63 - 1]`` and are
                preserved as canonical ``demo_<id>`` names. Each batch must
                return exactly the requested rows; batch lengths are verified
                against ``len(dataset)`` so short batches fail instead of
                silently dropping data.

        Returns:
            Path: path of the written HDF5 file (``root``), readable by
            robomimic and by :meth:`from_external`. No source tensors are
            retained.
        """
        if self.root is None:
            raise ValueError("Export requires root.")
        if self._env_args_json is None:
            raise ValueError("Export requires env_args.")
        if not len(dataset):
            raise ValueError("Cannot export an empty robomimic dataset.")
        expected_total = len(dataset)
        root = self.root
        if root.exists() and not self.overwrite:
            raise FileExistsError(
                f"{root} already exists; pass overwrite=True to replace it."
            )
        root.parent.mkdir(parents=True, exist_ok=True)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            collate_fn=partial(self._collate, dtypes={}),
            num_workers=0,
            generator=torch.Generator(device="cpu").manual_seed(0),
        )
        fd, tmp_name = tempfile.mkstemp(
            suffix=".hdf5", prefix=".robomimic-", dir=root.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        file = None
        plan = None
        shapes: dict[tuple[str, ...], tuple[int, ...]] = {}
        handles: dict[tuple[str, ...], Any] = {}
        demo_ids: list[int] = []
        demo_lengths: list[int] = []
        demo_group = None
        current_demo = None
        current_length = 0
        previous_episode = previous_step = None
        offset = 0
        try:
            file = self._h5py.File(tmp_path, "w", libver="latest")
            data = file.create_group("data")
            data.attrs["env_args"] = self._env_args_json
            for batch in loader:
                if not isinstance(batch, TensorDict) or batch.ndim != 1:
                    raise ValueError(
                        "robomimic export requires dense, unbatched TensorDict "
                        "source items."
                    )
                expected = min(self.batch_size, expected_total - offset)
                if len(batch) != expected:
                    raise ValueError(
                        f"The source returned {len(batch)} rows at offset {offset}, "
                        f"expected {expected}; every requested row must be returned "
                        "so no demonstration data is silently dropped."
                    )
                metadata = []
                for key in (self.episode_key, self.step_key):
                    value = batch.get(key)
                    if (
                        not isinstance(value, torch.Tensor)
                        or value.dtype
                        not in (
                            torch.int8,
                            torch.int16,
                            torch.int32,
                            torch.int64,
                            torch.uint8,
                        )
                        or value.shape not in (batch.shape, (*batch.shape, 1))
                    ):
                        raise ValueError(f"{key!r} must contain one integer per frame.")
                    metadata.append(value.detach().cpu().numpy().reshape(-1))
                episodes, steps = (array.astype(np.int64) for array in metadata)
                if (steps < 0).any():
                    raise ValueError("Frame steps must be non-negative.")
                if (episodes < 0).any() or (episodes > _MAX_DEMO_ID).any():
                    raise ValueError(
                        f"Demonstration numbers must be in [0, {_MAX_DEMO_ID}] "
                        "to produce canonical 'demo_<id>' names."
                    )
                if plan is None:
                    plan = self._export_plan(batch)
                    for key, value in batch.items(
                        include_nested=True, leaves_only=True
                    ):
                        key = _key_tuple(key)
                        if key in (self.episode_key, self.step_key):
                            continue
                        shapes[key] = tuple(value.shape[1:])
                else:
                    batch_keys = {
                        _key_tuple(key)
                        for key, value in batch.items(
                            include_nested=True, leaves_only=False
                        )
                        if not isinstance(value, TensorDictBase)
                        or isinstance(value, NonTensorStack)
                    }
                    plan_keys = {key for key, _, _ in plan} | {
                        self.episode_key,
                        self.step_key,
                    }
                    if batch_keys != plan_keys:
                        raise ValueError(
                            f"Source row {offset} has different keys than the "
                            "first batch."
                        )
                    for key, value in batch.items(
                        include_nested=True, leaves_only=True
                    ):
                        key = _key_tuple(key)
                        if key in (self.episode_key, self.step_key):
                            continue
                        if tuple(value.shape[1:]) != shapes[key]:
                            raise ValueError(
                                f"Tensor at key {key!r} has shape "
                                f"{tuple(value.shape)}, but previous rows have "
                                f"trailing shape {shapes[key]}."
                            )
                arrays = {
                    key: self._field_array(batch, key, kind) for key, kind, _ in plan
                }
                # Split the batch at demonstration boundaries so each demo
                # receives exactly its own rows, in order.
                segments: list[tuple[int, int, int]] = []
                segment_start = 0
                segment_episode = None
                for i in range(len(batch)):
                    episode, step = int(episodes[i]), int(steps[i])
                    if segment_episode is None:
                        segment_episode = episode
                    if previous_episode is not None:
                        if episode != previous_episode:
                            if episode <= previous_episode:
                                raise ValueError(
                                    "Demonstrations must be contiguous and ordered "
                                    "by increasing number."
                                )
                            segments.append((segment_start, i, segment_episode))
                            segment_start = i
                            segment_episode = episode
                        elif step != previous_step + 1:
                            raise ValueError(
                                "Steps within each demonstration must be consecutive."
                            )
                    previous_episode, previous_step = episode, step
                segments.append((segment_start, len(batch), segment_episode))
                for start, end, episode in segments:
                    if current_demo != episode:
                        if current_demo is not None:
                            demo_group.attrs["num_samples"] = current_length
                            demo_lengths.append(current_length)
                        current_demo = episode
                        current_length = 0
                        demo_ids.append(current_demo)
                        demo_group = data.create_group(f"demo_{current_demo}")
                        obs_group = demo_group.create_group("obs")
                        next_group = demo_group.create_group("next_obs")
                        handles = {}
                        for key, kind, name in plan:
                            array = arrays[key]
                            parent = (
                                obs_group
                                if kind == "obs"
                                else next_group
                                if kind == "next_obs"
                                else demo_group
                            )
                            handles[key] = parent.create_dataset(
                                name,
                                shape=(0, *array.shape[1:]),
                                maxshape=(None, *array.shape[1:]),
                                chunks=True,
                                dtype=array.dtype,
                            )
                    for key, array in arrays.items():
                        chunk = array[start:end]
                        handle = handles[key]
                        size = handle.shape[0]
                        handle.resize(size + len(chunk), axis=0)
                        handle[size:] = chunk
                    current_length += end - start
                offset += len(batch)
            if offset != expected_total:
                raise ValueError(
                    f"Exported {offset} rows, but the source declared "
                    f"{expected_total}; the source must be fully consumed."
                )
            demo_group.attrs["num_samples"] = current_length
            demo_lengths.append(current_length)
            data.attrs["total"] = sum(demo_lengths)
            if self.mask:
                written = set(demo_ids)
                mask_group = file.create_group("mask")
                for name, ids in self.mask.items():
                    unknown = [demo for demo in ids if demo not in written]
                    if unknown:
                        raise ValueError(
                            f"mask[{name!r}] references demonstrations {unknown} "
                            "that were not exported."
                        )
                    mask_group.create_dataset(
                        name,
                        data=np.array([f"demo_{demo}" for demo in ids], dtype="S"),
                    )
            file.close()
            file = None
            if self.overwrite:
                os.replace(tmp_path, root)
            else:
                # Hard-linking fails atomically if root appeared after the
                # initial existence check, so a concurrent writer's file is
                # never silently replaced. Same directory, same filesystem.
                os.link(tmp_path, root)
                os.unlink(tmp_path)
        except BaseException:
            if file is not None:
                with suppress(Exception):
                    file.close()
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                torchrl_logger.warning(
                    "Could not remove incomplete robomimic file %s: %s",
                    tmp_path,
                    cleanup_error,
                )
            raise
        return root
