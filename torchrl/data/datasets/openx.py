# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import errno
import importlib.util
import io
import json
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import Any, Literal

import torch
from tensordict import make_tensordict, NonTensorData, pad, TensorDict
from tensordict.utils import _is_non_tensor

from torchrl._utils import logger as torchrl_logger
from torchrl.data.datasets.common import BaseDatasetExperienceReplay
from torchrl.data.datasets.utils import _get_root_dir
from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import (
    Sampler,
    SliceSampler,
    SliceSamplerWithoutReplacement,
)
from torchrl.data.replay_buffers.storages import _collate_id, Storage, TensorStorage
from torchrl.data.replay_buffers.writers import ImmutableDatasetWriter, Writer

if os.name == "nt":
    import portalocker
else:
    import fcntl

_has_datasets = importlib.util.find_spec("datasets", None) is not None
_has_tv = importlib.util.find_spec("torchvision", None) is not None
_OPENX_STAGING_MARKER = ".torchrl-openx"
_MISSING_SLICES = "A batch size with streaming=True requires num_slices or slice_len."
_ZERO_PAD_KEYS = (
    "is_init",
    "done",
    "terminated",
    "truncated",
    ("next", "done"),
    ("next", "terminated"),
    ("next", "truncated"),
    ("next", "reward"),
    "discount",
)


class OpenXExperienceReplay(BaseDatasetExperienceReplay):
    """Stream or cache robot trajectories in :ref:`TED format <TED-format>`.

    Args:
        dataset_id (str): Name from ``available_datasets``.
        batch_size (int, optional): Transitions per batch. With ``None`` (default),
            pass a size to ``sample()`` or iterate over trajectories.

    Keyword Args:
        streaming (bool, optional): Stream instead of opening a memmap. Defaults to
            ``None``, which streams unless a download is requested.
        download (bool or str, optional): In cached mode, ``True`` builds on a miss,
            ``False`` opens offline, and ``"force"`` rebuilds. Defaults to ``None`` (build on miss).
            Forced refresh raises ``FileExistsError`` if the dataset directory is a symlink.
        root (str or Path, optional): Cache parent. Defaults to ``~/.cache/torchrl/openx``.
        allow_pickle (bool, optional): Permit pickled fields in a trusted cache.
            ``None`` (default) trusts a fresh download and uses TensorDict's default on reopen.
        shuffle (bool, optional): Shuffle trajectories. Defaults to ``True``.
        num_slices (int, optional): Slices per batch. Defaults to ``None``.
        slice_len (int, optional): Steps per slice. Mutually exclusive with ``num_slices``.
            For batched streaming, one of the two is required and must divide the batch
            size, otherwise a ``ValueError`` is raised. Defaults to ``None``.
        init_key (str or None, optional): By default, ``"is_init"`` marks the first
            step of every sampled slice in both streaming and cached modes.
            Pass ``None`` to preserve only the original episode starts from
            ``is_first``. This leaves the slice-end flags unchanged.
        replacement (bool, optional): Sample slices with replacement. Defaults to
            ``None`` (enabled for cached slices, disabled for streams).
        pad (bool or float, optional): Short streamed slices use zero for either boolean,
            or the given numeric value. The value fills step data such as observations and actions;
            padding steps always get zero rewards and discounts and ``False`` flags.
            ``None`` (default) raises on short slices.
        strict_length (bool, optional): Require full-length cached slices. Defaults to ``True``.
        sampler (Sampler, optional): Custom sampler. ``None`` (default) selects one for the mode.
        writer (Writer, optional): Replay writer. ``None`` (default) selects an immutable writer.
        collate_fn (Callable, optional): Batch collation. ``None`` (default) uses the identity.
        pin_memory (bool, optional): Pin sampled batches. Defaults to ``False``.
        prefetch (int, optional): Batches to prefetch. Defaults to ``None`` (disabled).
        transform (Transform, optional): Batch transform. Defaults to ``None``.
        split_trajs (bool, optional): Reserved. Only ``False`` (default) is supported.

    Examples:
        >>> from torchrl.data.datasets import OpenXExperienceReplay
        >>> replay = OpenXExperienceReplay("cmu_stretch", download=True, num_slices=2)  # doctest: +SKIP
        >>> replay.sample(128).reshape(2, 64)["observation", "image"].shape  # doctest: +SKIP
        torch.Size([2, 64, 3, 128, 128])

    Reference: `Open X-Embodiment Collaboration (2023) <https://arxiv.org/abs/2310.08864>`_.
    """

    available_datasets = [
        "fractal20220817_data",
        "kuka",
        "bridge",
        "taco_play",
        "jaco_play",
        "berkeley_cable_routing",
        "roboturk",
        "nyu_door_opening_surprising_effectiveness",
        "viola",
        "berkeley_autolab_ur5",
        "toto",
        "language_table",
        "columbia_cairlab_pusht_real",
        "stanford_kuka_multimodal_dataset_converted_externally_to_rlds",
        "nyu_rot_dataset_converted_externally_to_rlds",
        "stanford_hydra_dataset_converted_externally_to_rlds",
        "austin_buds_dataset_converted_externally_to_rlds",
        "nyu_franka_play_dataset_converted_externally_to_rlds",
        "maniskill_dataset_converted_externally_to_rlds",
        "furniture_bench_dataset_converted_externally_to_rlds",
        "cmu_franka_exploration_dataset_converted_externally_to_rlds",
        "ucsd_kitchen_dataset_converted_externally_to_rlds",
        "ucsd_pick_and_place_dataset_converted_externally_to_rlds",
        "austin_sailor_dataset_converted_externally_to_rlds",
        "austin_sirius_dataset_converted_externally_to_rlds",
        "bc_z",
        "usc_cloth_sim_converted_externally_to_rlds",
        "utokyo_pr2_opening_fridge_converted_externally_to_rlds",
        "utokyo_pr2_tabletop_manipulation_converted_externally_to_rlds",
        "utokyo_saytap_converted_externally_to_rlds",
        "utokyo_xarm_pick_and_place_converted_externally_to_rlds",
        "utokyo_xarm_bimanual_converted_externally_to_rlds",
        "robo_net",
        "berkeley_mvp_converted_externally_to_rlds",
        "berkeley_rpt_converted_externally_to_rlds",
        "kaist_nonprehensile_converted_externally_to_rlds",
        "stanford_mask_vit_converted_externally_to_rlds",
        "tokyo_u_lsmo_converted_externally_to_rlds",
        "dlr_sara_pour_converted_externally_to_rlds",
        "dlr_sara_grid_clamp_converted_externally_to_rlds",
        "dlr_edan_shared_control_converted_externally_to_rlds",
        "asu_table_top_converted_externally_to_rlds",
        "stanford_robocook_converted_externally_to_rlds",
        "eth_agent_affordances",
        "imperialcollege_sawyer_wrist_cam",
        "iamlab_cmu_pickup_insert_converted_externally_to_rlds",
        "uiuc_d3field",
        "utaustin_mutex",
        "berkeley_fanuc_manipulation",
        "cmu_playing_with_food",
        "cmu_play_fusion",
        "cmu_stretch",
        "berkeley_gnm_recon",
        "berkeley_gnm_cory_hall",
        "berkeley_gnm_sac_son",
    ]

    # some very high number that should be above all trajecory lengths in the dataset
    _MAX_TRAJ_LEN = 1_000_000

    def __init__(
        self,
        dataset_id,
        batch_size: int | None = None,
        *,
        shuffle: bool = True,
        num_slices: int | None = None,
        slice_len: int | None = None,
        init_key: Literal["is_init"] | None = "is_init",
        pad: float | bool | None = None,
        replacement: bool | None = None,
        streaming: bool | None = None,
        root: str | Path | None = None,
        download: bool | Literal["force"] | None = None,
        allow_pickle: bool | None = None,
        sampler: Sampler | None = None,
        writer: Writer | None = None,
        collate_fn: Callable | None = None,
        pin_memory: bool = False,
        prefetch: int | None = None,
        transform: torchrl.envs.Transform | None = None,  # noqa-F821
        split_trajs: bool = False,
        strict_length: bool = True,
    ):
        if download is None and streaming is None:
            download = False
            streaming = True
        elif download is None:
            download = not streaming
        elif streaming is None:
            streaming = not download
        self.download = download
        self.streaming = streaming
        self.dataset_id = dataset_id
        self.split_trajs = split_trajs
        self.shuffle = shuffle
        self.num_slices = num_slices
        self.slice_len = slice_len
        if init_key not in ("is_init", None):
            raise ValueError('OpenX init_key must be "is_init" or None.')
        self.init_key = init_key
        self.pad = pad
        self.strict_length = strict_length
        if (self.num_slices is not None) and (self.slice_len is not None):
            raise ValueError("num_slices or slice_len can be not None, but not both.")
        if split_trajs:
            raise NotImplementedError
        if not streaming:
            if replacement is None:
                replacement = True
            if pad is not None:
                raise RuntimeError(
                    "the `pad` argument is to be used only with streaming datasets."
                )
            if root is None:
                root = _get_root_dir("openx")
                os.makedirs(root, exist_ok=True)
            self.root = Path(root)
            storage = self._open_storage(allow_pickle=allow_pickle)
            if num_slices is not None or slice_len is not None:
                if sampler is not None:
                    raise ValueError(
                        "`num_slices` and `slice_len` are exclusive with the `sampler` argument."
                    )

                if replacement:
                    if not self.shuffle:
                        raise RuntimeError(
                            "shuffle=False can only be used when replacement=False."
                        )
                    sampler = SliceSampler(
                        num_slices=num_slices,
                        slice_len=slice_len,
                        init_key=init_key,
                        strict_length=strict_length,
                    )
                else:
                    sampler = SliceSamplerWithoutReplacement(
                        num_slices=num_slices,
                        slice_len=slice_len,
                        init_key=init_key,
                        strict_length=strict_length,
                        shuffle=self.shuffle,
                    )

        else:
            if replacement is True:
                # replacement can be False or None
                raise RuntimeError(
                    "replacement=True is not available with streamed datasets."
                )
            self.root = None
            if download:
                raise ValueError(
                    "download and streaming cannot be set to ``True`` concomitantly."
                )
            if batch_size is not None and num_slices is None and slice_len is None:
                raise ValueError(_MISSING_SLICES)
            storage = _StreamingStorage(
                dataset_id=dataset_id,
                shuffle=self.shuffle,
                num_slices=self.num_slices,
                slice_len=self.slice_len,
                init_key=init_key,
                pad=self.pad,
            )
            if sampler is None:
                sampler = _StreamingSampler()
        if writer is None:
            writer = ImmutableDatasetWriter()
        if collate_fn is None:
            collate_fn = _collate_id
        super().__init__(
            storage=storage,
            sampler=sampler,
            writer=writer,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            prefetch=prefetch,
            batch_size=batch_size,
            transform=transform,
        )

    def __iter__(self):
        if self._batch_size is None:
            # we can still iterate over the dataset
            if isinstance(self._storage, _StreamingStorage):
                yield from self._storage
            elif self.slice_len is not None and self.num_slices is None:
                try:
                    # truncate the trajs with slice_len
                    self._batch_size = self.slice_len
                    self.num_slices = 1
                    self.slice_len = None
                    yield from self
                finally:
                    self.slice_len = self._batch_size
                    self._batch_size = None
                    self.num_slices = None
            else:
                # if we don't have a batch size but we know how many trajectories
                # we want in each batch, we can build that on the fly.
                # The only time we can do this is if num_slices is given but not
                # slice_len.
                num_slices = self.num_slices
                if not num_slices:
                    num_slices = 1
                sampler = SliceSamplerWithoutReplacement(
                    num_slices=num_slices,
                    init_key=self.init_key,
                    strict_length=False,
                    shuffle=self.shuffle,
                )
                batch_size = self._MAX_TRAJ_LEN
                yield from TensorDictReplayBuffer(
                    storage=self._storage,
                    sampler=sampler,
                    batch_size=batch_size,
                    transform=self._transform,
                )
        else:
            yield from super().__iter__()

    @property
    def data_path(self):
        if self.streaming:
            return None
        if self.split_trajs:
            return Path(self.root) / (self.dataset_id + "_split")
        return self.data_path_root

    @property
    def data_path_root(self):
        if self.streaming:
            return None
        return self.root / self.dataset_id

    def _is_downloaded(self):
        return os.path.exists(self.data_path_root)

    def _open_storage(self, *, allow_pickle: bool | None) -> TensorStorage:
        target = self.data_path_root
        staging = target.with_name(f".{target.name}.incomplete")
        marker = staging / _OPENX_STAGING_MARKER
        previous = staging / "previous"
        prepared = staging / "prepared"
        publishing = staging / "publishing"
        if self.download:
            target.parent.mkdir(parents=True, exist_ok=True)
        elif not target.parent.is_dir():
            raise FileNotFoundError(f"OpenX cache does not exist at {target}")

        lock_path = target.with_name(f".{target.name}.lock")
        with ExitStack() as stack:
            try:
                needs_writer = self.download == "force"
                if not needs_writer:
                    stack.enter_context(_openx_cache_lock(lock_path, shared=True))
                    needs_writer = _owns_openx_staging(staging) or (
                        self.download and not target.exists()
                    )
                if needs_writer:
                    # Release the shared lock before waiting for exclusive access.
                    # Another writer can finish the build or recovery in between.
                    stack.close()
                    stack.enter_context(_openx_cache_lock(lock_path, shared=False))
                    if _owns_openx_staging(staging):
                        _rollback_openx_publication(staging, target)
                        _cleanup_openx_staging(staging)
            except OSError as error:
                if (
                    error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS)
                    or self.download == "force"
                ):
                    raise
                # Lock creation or restoring the backup can fail on a read-only mount.
                stack.close()
                stack.enter_context(_openx_readonly_guard(lock_path))
                cache = target
                if _owns_openx_staging(staging):
                    if previous.is_dir() and (
                        publishing.exists() or not target.exists()
                    ):
                        cache = previous
                    elif publishing.exists() and not prepared.exists():
                        raise FileNotFoundError(f"No committed OpenX cache at {target}")
                if self.download and not cache.exists():
                    raise
                before = cache.stat()
                data = TensorDict.load_memmap(cache, allow_pickle=allow_pickle)
                if not os.path.samestat(before, cache.stat()):
                    raise RuntimeError(f"OpenX cache changed while opening {cache}.")
                if cache == previous:
                    return _OpenXBackupStorage(
                        data, previous, target, before, allow_pickle
                    )
                return TensorStorage(data)

            # Only recheck the target if we released the shared lock to become
            # a writer. A competing download may have published it meanwhile.
            if (
                not needs_writer
                or not self.download
                or (self.download != "force" and target.exists())
            ):
                return TensorStorage(
                    TensorDict.load_memmap(target, allow_pickle=allow_pickle)
                )

            if target.is_symlink():
                raise FileExistsError(f"Cannot replace symlinked OpenX cache: {target}")
            if staging.exists() and (
                staging.is_symlink() or not staging.is_dir() or any(staging.iterdir())
            ):
                raise FileExistsError(
                    f"Unrecognized OpenX staging directory: {staging}"
                )
            staging.mkdir(exist_ok=True)
            marker.touch(exist_ok=False)
            try:
                source = staging / "source"
                source.mkdir()
                self._write_memmap(prepared, source)
                # A crash before this marker is removed rolls back the swap.
                publishing.touch()
                if target.exists():
                    target.rename(previous)
                prepared.rename(target)
                storage = TensorStorage(
                    TensorDict.load_memmap(
                        target, allow_pickle=allow_pickle is not False
                    )
                )
                publishing.unlink()
            except BaseException:
                # Restore the committed cache before attempting any deletion.
                _rollback_openx_publication(staging, target)
                try:
                    _cleanup_openx_staging(staging)
                except PermissionError as error:
                    # A load_memmap traceback can keep a rejected file mapped on
                    # Windows. Preserve the load error and retry on the next open.
                    torchrl_logger.warning(
                        f"Could not clean up OpenX staging {staging}: {error}"
                    )
                raise
            try:
                _cleanup_openx_staging(staging)
            except OSError as error:
                # The replacement is committed. A later writable open retries cleanup.
                torchrl_logger.warning(
                    f"Could not clean up OpenX staging {staging}: {error}"
                )
            return storage

    def _write_memmap(self, destination: Path, cache_dir: Path) -> None:
        if not _has_datasets:
            raise ImportError(
                f"the `datasets` library is required for the dataset {self.dataset_id}."
            )
        import datasets

        dataset = datasets.load_dataset(
            "jxu124/OpenX-Embodiment",
            self.dataset_id,
            streaming=False,
            split="train",
            cache_dir=str(cache_dir),
            trust_remote_code=True,
        )
        # iterate over the dataset a first time to count elements
        total_frames = 0

        try:
            import tqdm

            _has_tqdm = True
            pbar = tqdm.tqdm(dataset, desc="counting")
        except ImportError:
            _has_tqdm = False
            pbar = dataset

        for data in pbar:
            if total_frames == 0:
                for step in data["data.pickle"]["steps"]:
                    td = _make_tensordict_image_conv(step).zero_()
                    # format td: requires td to have a non-null batch_size
                    td = td.expand(2, *td.shape)
                    _format_data(td, 0)
                    td = td[0]
            total_frames += _episode_len(data["data.pickle"]["steps"])
        td_data = td.expand(total_frames)

        def expand_non_tensor(x):
            if isinstance(x, NonTensorData):
                return x.maybe_to_stack()
            return x

        td_data = td_data._apply_nest(
            expand_non_tensor,
            is_leaf=lambda x: issubclass(x, torch.Tensor) or _is_non_tensor(x),
        )
        td_data = td_data.memmap_like(destination)
        try:
            if _has_tqdm:
                pbar = tqdm.tqdm(dataset, desc="preproc", total=total_frames)
            else:
                pbar = dataset
            written = 0
            for episode, data in enumerate(pbar):
                steps = data["data.pickle"]["steps"]
                current_ep = torch.stack(
                    [_make_tensordict_image_conv(step) for step in steps]
                ).contiguous()
                _format_data(current_ep, episode)
                current_ep = current_ep[: _episode_len(steps)]
                stop = written + len(current_ep)
                td_data[written:stop] = current_ep
                written = stop
                if _has_tqdm:
                    pbar.update(current_ep.shape[0])
            if written != total_frames:
                raise RuntimeError(
                    f"Expected {total_frames} frames in {self.dataset_id}, but wrote {written}."
                )
        finally:
            # Release the mappings before the staging directory is moved or removed.
            del td_data


@contextmanager
def _openx_cache_lock(path: Path, *, shared: bool) -> Iterator[None]:
    # Keep one stable lock file across publications. Shared access also works
    # on a read-only mount when the writer has already created the lock file.
    mode = "rb" if shared and path.exists() else "a+b"
    if os.name == "nt":
        flags = portalocker.LOCK_SH if shared else portalocker.LOCK_EX
        with portalocker.Lock(
            path,
            mode=mode,
            flags=flags | portalocker.LOCK_NB,
            timeout=float("inf"),
            check_interval=0.05,
        ):
            yield
    else:
        with path.open(mode) as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            yield


@contextmanager
def _openx_readonly_guard(lock_path: Path) -> Iterator[None]:
    try:
        lock_path.lstat()
    except FileNotFoundError:
        pass
    else:
        with _openx_cache_lock(lock_path, shared=True):
            yield
        return

    # Legacy caches can lack a lock file. Every writer creates it before
    # touching staging and leaves it in place, even after a rollback.
    yield
    try:
        lock_path.lstat()
    except FileNotFoundError:
        return
    raise RuntimeError(f"OpenX cache lock appeared while reading: {lock_path}")


def _owns_openx_staging(staging: Path) -> bool:
    try:
        return stat.S_ISDIR(staging.lstat().st_mode) and stat.S_ISREG(
            (staging / _OPENX_STAGING_MARKER).lstat().st_mode
        )
    except FileNotFoundError:
        return False


def _rollback_openx_publication(staging: Path, target: Path) -> None:
    previous = staging / "previous"
    prepared = staging / "prepared"
    publishing = staging / "publishing"
    if publishing.exists():
        # An absent prepared directory means the candidate was renamed to target.
        if not prepared.exists() and target.exists():
            target.rename(prepared)
        if previous.exists():
            previous.rename(target)
        publishing.unlink()
    elif previous.exists() and not target.exists():
        # Recover a swap interrupted by an older writer without a publishing marker.
        previous.rename(target)


def _cleanup_openx_staging(staging: Path) -> None:
    # Keep the ownership marker until all cache files are gone, even on interruption.
    for name in ("prepared", "previous", "source"):
        child = staging / name
        if child.exists():
            shutil.rmtree(child)
    (staging / _OPENX_STAGING_MARKER).unlink()
    if not any(staging.iterdir()):
        staging.rmdir()


class _OpenXBackupStorage(TensorStorage):
    """Reopen a read-only backup by directory identity after writable recovery."""

    def __init__(self, data, previous, target, stat, allow_pickle):
        super().__init__(data)
        self._cache_paths = (previous.absolute(), target.absolute())
        self._cache_stat = stat
        self._allow_pickle = allow_pickle

    def __getstate__(self):
        state = super().__getstate__()
        # Individual memmap filenames become stale when the directory is restored.
        del state["_storage"]
        return state

    def __setstate__(self, state):
        def matches_backup(path):
            try:
                return os.path.samestat(state["_cache_stat"], path.stat())
            except FileNotFoundError:
                return False

        target = state["_cache_paths"][1]
        with _openx_readonly_guard(target.with_name(f".{target.name}.lock")):
            for path in state["_cache_paths"]:
                if not matches_backup(path):
                    continue
                try:
                    data = TensorDict.load_memmap(
                        path, allow_pickle=state["_allow_pickle"]
                    )
                except (OSError, RuntimeError):
                    # Recovery can move the directory between opening two tensors.
                    if matches_backup(path):
                        raise
                    continue
                if matches_backup(path):
                    state["_storage"] = data
                    super().__setstate__(state)
                    return
        raise FileNotFoundError("The original OpenX backup is no longer available.")


class _StreamingStorage(Storage):
    SLICE_MISMATCH = "The batch_size {} must be divisible by num_slices {} or slice_len {} if provided."

    def __init__(
        self,
        dataset_id: str,
        repo: str = "jxu124/OpenX-Embodiment",
        split="train",
        base_path="data.pickle",
        shuffle: bool = True,
        truncate: bool = True,
        num_slices=None,
        slice_len=None,
        pad=None,
        init_key="is_init",
    ):
        self.shuffle = shuffle
        self.dataset_id = dataset_id
        self.repo = repo
        self.split = split
        self._init()
        self.base_path = base_path
        self.truncate = truncate
        self.num_slices = num_slices
        self.slice_len = slice_len
        self.pad = pad
        self.init_key = init_key

    def _init(self):
        if not _has_datasets:
            raise ImportError(
                f"the `datasets` library is required for the dataset {self.dataset_id}."
            )
        import datasets

        try:
            dataset = datasets.load_dataset(
                self.repo, self.dataset_id, streaming=True, split=self.split
            )
        except Exception as e:
            if "Dataset scripts are no longer supported" in str(e):
                raise RuntimeError(
                    f"Failed to load dataset {self.dataset_id}. Your version of `datasets` is too new - please downgrade to <4.0.0."
                ) from e
            raise e

        if self.shuffle:
            dataset = dataset.shuffle()
        self.dataset = dataset
        self.dataset_iter = iter(dataset)

    def __iter__(self):
        episode = 0
        for data in self.dataset:
            if self.base_path:
                data = data[self.base_path]
            steps = data["steps"]
            data = torch.stack(
                [_make_tensordict_image_conv(step) for step in steps]
            ).contiguous()
            _format_data(data, episode)
            data = data[: _episode_len(steps)]
            if self.slice_len is not None:
                yield _slice_data(
                    data,
                    slice_len=self.slice_len,
                    pad_value=self.pad,
                    init_key=self.init_key,
                )
            else:
                yield data

    def get(self, index: range | torch.Tensor) -> Any:
        if not isinstance(index, range):
            if (index[1:] != index[:-1] + 1).any():
                # we use a range to indicate how much data we want
                raise RuntimeError("iterable datasets do not support indexing.")
            index = range(index.shape[0])
        total = 0
        data_list = []
        episode = 0
        batch_size = index.stop
        if self.num_slices is not None:
            if batch_size % self.num_slices != 0:
                raise ValueError(
                    self.SLICE_MISMATCH.format(
                        batch_size, self.num_slices, self.slice_len
                    )
                )
            num_slices = self.num_slices
            slice_len = batch_size // num_slices
        elif self.slice_len is None:
            raise ValueError(_MISSING_SLICES)
        else:
            if batch_size % self.slice_len != 0:
                raise ValueError(
                    self.SLICE_MISMATCH.format(
                        batch_size, self.num_slices, self.slice_len
                    )
                )
            slice_len = self.slice_len
            # num_slices = batch_size // slice_len

        while total < batch_size:
            try:
                data = next(self.dataset_iter)
            except StopIteration:
                self.dataset_iter = iter(self.dataset)
                data = next(self.dataset_iter)

            if self.base_path:
                data = data[self.base_path]
            steps = data["steps"]
            data = torch.stack(
                [_make_tensordict_image_conv(step) for step in steps]
            ).contiguous()
            _format_data(data, episode)
            data = data[: _episode_len(steps)]
            data = _slice_data(
                data, slice_len=slice_len, pad_value=self.pad, init_key=self.init_key
            )
            data_list.append(data)
            total += data.numel()
            episode += 1
        data = torch.cat(data_list)
        if self.truncate:
            return data[: index.stop]
        return data

    def dumps(self, path):
        path = Path(path)
        state_dict = self.state_dict()
        json.dump(state_dict, path / "state_dict.json")

    def state_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "split": self.split,
            "dataset_id": self.dataset_id,
            "shuffle": self.shuffle,
            "base_path": self.base_path,
            "truncated": self.truncate,
            "num_slices": self.num_slices,
            "slice_len": self.slice_len,
            "init_key": self.init_key,
            "pad": self.pad,
        }

    def loads(self, path):
        path = Path(path)
        state_dict = json.load(path / "state_dict.json")
        self.load_state_dict(state_dict)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for key, val in state_dict.items():
            setattr(self, key, val)
        self._init()

    def __len__(self):
        raise RuntimeError(
            f"{type(self)} does not have a length. Use a downloaded dataset to "
            f"access this property."
        )


def _slice_data(data: TensorDict, slice_len, pad_value, init_key):
    if data.shape[-1] < slice_len:
        if pad_value is None:
            raise RuntimeError(
                f"The trajectory length ({data.shape[-1]}) is shorter than the slice length ({slice_len}). "
                f"Decrease the slice length or provide a padding value."
            )
        if pad_value is True:
            pad_value = 0
        padding = [0, slice_len - data.shape[-1]]
        if pad_value == 0:
            return pad(data, padding, value=0)
        # pad_value only fills the data; flags, rewards and discounts pad with zeros
        zero_padded = pad(data.select(*_ZERO_PAD_KEYS, strict=False), padding, value=0)
        return pad(data, padding, value=pad_value).update(zero_padded)

    if data.ndim == 1:
        random_range = torch.randint(0, data.shape[-1] - slice_len + 1, ()).item()
        random_range = slice(random_range, random_range + slice_len)
    else:
        raise NotImplementedError(data)
    data = data[..., random_range]
    if init_key is not None:
        # a slice can start mid-episode: mark its first step so recurrent state resets
        is_init = data.get(init_key)
        data.set(
            init_key,
            torch.index_fill(
                is_init,
                dim=data.ndim - 1,
                value=True,
                index=torch.as_tensor(0, device=is_init.device),
            ),
        )
    truncated = data.get(("next", "truncated"))
    truncated = torch.index_fill(
        truncated,
        dim=data.ndim - 1,
        value=True,
        index=torch.as_tensor(-1, device=truncated.device),
    )
    done = data.get(("next", "done"))
    data.set(("next", "truncated"), truncated)
    data.set(("next", "done"), truncated | done)
    return data


class _StreamingSampler(Sampler):
    def __init__(self):
        ...

    def sample(self, storage: Storage, batch_size: int) -> tuple[Any, dict]:
        return range(batch_size), {}

    def _empty(self):
        return

    def dumps(self, path):
        ...

    def loads(self, path):
        ...

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        ...


def _episode_len(steps):
    """Return the episode length without its repeated final steps.

    Some OpenX datasets (e.g., berkeley_autolab_ur5, taco_play) repeat the
    final step and mark both copies with is_last. When an episode ends with
    consecutive is_last steps, only the first of them is kept. Callers
    truncate after _format_data so the kept step's next observation comes
    from the copy instead of padding.
    """
    end = len(steps)
    while end > 1 and steps[end - 1]["is_last"] and steps[end - 2]["is_last"]:
        end -= 1
    return end


OPENX_KEY_MAP = {
    "is_first": "is_init",
    "is_last": ("next", "done"),
    "is_terminal": ("next", "terminated"),
    "reward": ("next", "reward"),
}


def _format_data(data: TensorDict, episode: int):
    observation_ = data.get("observation")
    observation_pad = pad(observation_[1:], [0, 1])
    data.set(("next", "observation"), observation_pad)
    for key, newkey in OPENX_KEY_MAP.items():
        data.rename_key_(key, newkey)
    data.set(
        ("next", "truncated"),
        data.get(("next", "done")) & ~data.get(("next", "terminated")),
    )

    for key in ("done", "terminated", "truncated", "reward"):
        data.set(("next", key), data.get(("next", key)).unsqueeze(-1))
        if key != "reward":
            data.set(key, torch.zeros_like(data.get(("next", key))))

    data.set(
        "episode", torch.full(data.shape, episode, device=data.device, dtype=torch.int)
    )


def _make_tensordict_image_conv(data):
    # in some datasets, the images are not well converted.
    # before building the tensordict, we load the PIL image and convert it to a tensor
    try:
        img_bytes = data["observation"]["image"]["bytes"]
        if not _has_tv:
            raise ImportError(
                "the `torchvision` library is required to read the image observation."
            )
        import torchvision.transforms.v2.functional
        from PIL import Image

        img = Image.open(io.BytesIO(img_bytes))
        tensor = torchvision.transforms.v2.functional.pil_to_tensor(img)
        data["observation"]["image"] = tensor
    except KeyError:
        pass
    return make_tensordict(data, auto_batch_size=True)
