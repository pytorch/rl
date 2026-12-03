# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Revisable rewards for human-in-the-loop training.

Rewards produced by a learned model are stored with where they came from, so
they can be revised after the fact: a person (or anything standing in for
one) answers questions about stored transitions, answers are written back to
every stored copy, and a reward model refit on the answers relabels the
transitions nobody checked.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import torch
from tensordict import is_tensor_collection, TensorDict, TensorDictBase
from tensordict.nn import TensorDictModuleBase
from tensordict.utils import NestedKey, unravel_key
from torch import nn

from torchrl.data import ReplayBufferEnsemble
from torchrl.trainers.trainers import Trainer, TrainerHookBase

__all__ = [
    "ClaimedPositives",
    "HumanFeedbackLogger",
    "LabelProvenance",
    "OracleAnswerer",
    "QueryBudget",
    "RewardFeedbackHook",
    "RewardModelHook",
    "TopConfidence",
    "reward_patch",
]

CHECKED_KEY = ("label", "checked")
VERSION_KEY = ("label", "version")
BOUNDARY_KEY = ("label", "boundary")
FAILURE_KEY = ("label", "failure")
ANSWER_KEY = ("label", "answer")
REWARD_KEY = ("next", "reward")


def _end_keys(reward_key: NestedKey) -> tuple[NestedKey, NestedKey, NestedKey]:
    """The done, terminated and truncated entries stored next to a reward entry.

    They replace the last element of ``reward_key``, as for the reward and done
    entries TorchRL environments write, nested ones included.
    """
    reward_key = unravel_key(reward_key)
    parent = reward_key[:-1] if isinstance(reward_key, tuple) else ()
    return tuple(
        unravel_key((*parent, name)) for name in ("done", "terminated", "truncated")
    )


def _td_state(td: TensorDictBase) -> dict[str, Any]:
    """A plain-dict snapshot of a tensordict that keeps every nested batch size."""
    return {
        "tensors": td.flatten_keys("|").to_dict(),
        "batch_sizes": {
            "|".join((key,) if isinstance(key, str) else key): list(value.batch_size)
            for key, value in td.items(include_nested=True)
            if isinstance(value, TensorDictBase)
        },
        "batch_size": list(td.batch_size),
    }


def _td_from_state(state: dict[str, Any]) -> TensorDictBase:
    td = TensorDict(
        dict(state["tensors"]), batch_size=state["batch_size"]
    ).unflatten_keys("|")
    for key in sorted(state["batch_sizes"], key=lambda k: k.count("|")):
        td.get(tuple(key.split("|"))).batch_size = state["batch_sizes"][key]
    return td


def _stored_entries(member, keys: Sequence[NestedKey]) -> TensorDictBase:
    """The rows stored in a replay buffer, reading only ``keys``.

    Selecting the entries before indexing returns views instead of copying
    every stored entry: a buffer that also holds images would otherwise be
    copied whole at every audit or refit, in blocks a caching allocator cannot
    reuse as the buffer grows.
    """
    storage = member.storage
    size = len(member)
    data = getattr(storage, "_storage", None)
    if is_tensor_collection(data):
        return data.select(*keys, strict=False)[:size]
    return storage.get(torch.arange(size, device=storage.device)).select(
        *keys, strict=False
    )


def _check_replay_buffer(
    replay_buffer: ReplayBufferEnsemble, owner: str, *, mask: bool
) -> None:
    """Fails early on a buffer whose stored records cannot be found again by address."""
    if not isinstance(replay_buffer, ReplayBufferEnsemble):
        raise TypeError(
            f"{owner} needs a ReplayBufferEnsemble, got {type(replay_buffer).__name__}: "
            "only an ensemble returns the write addresses its stored records are "
            "revised through."
        )
    if mask and replay_buffer.routing_mode != "mask":
        raise ValueError(
            f"{owner} needs an ensemble with routing_mode='mask', whose write "
            "addresses list every stored copy of a transition."
        )
    if not replay_buffer.writer.tracks_generations:
        raise ValueError(
            f"{owner} needs member writers built with track_generations=True, so "
            "an overwritten record is never revised in place of the original."
        )


def reward_patch(
    label: torch.Tensor,
    boundary: torch.Tensor,
    *,
    failure: torch.Tensor | None = None,
    reward_key: NestedKey = REWARD_KEY,
) -> dict[NestedKey, torch.Tensor]:
    """Rewards and episode ends that follow from a success label.

    A success ends the episode. A failure termination, an episode the
    environment ended without a claimed success, stays terminated whatever the
    label. Any other transition that ended its episode when it was collected,
    by a claimed success or the time limit, and whose label says no success
    becomes a time-out, so the critic keeps bootstrapping through it.

    Args:
        label (torch.Tensor): boolean success label, one per transition.
        boundary (torch.Tensor): boolean, whether the transition ended its
            episode when it was collected.

    Keyword Args:
        failure (torch.Tensor, optional): boolean, whether the transition was a
            failure termination when it was collected, as recorded by
            :class:`LabelProvenance`. Defaults to ``None`` (no failure
            terminations).
        reward_key (NestedKey, optional): reward entry to write. The episode-end
            entries are written next to it, replacing its last element with
            ``"done"``, ``"terminated"`` and ``"truncated"``. Defaults to
            ``("next", "reward")``.

    Returns:
        A mapping from ``reward_key`` and the three episode-end entries next to
        it to tensors of shape ``[N, 1]``.

    Examples:
        >>> import torch
        >>> from torchrl.trainers.reward_feedback import reward_patch
        >>> patch = reward_patch(
        ...     label=torch.tensor([True, False, False, False]),
        ...     boundary=torch.tensor([True, True, True, False]),
        ...     failure=torch.tensor([False, False, True, False]),
        ... )
        >>> patch["next", "terminated"].squeeze(-1)
        tensor([ True, False,  True, False])
        >>> patch["next", "truncated"].squeeze(-1)
        tensor([False,  True, False, False])
    """
    label = label.reshape(-1, 1).bool()
    boundary = boundary.reshape(-1, 1).bool().to(label.device)
    if failure is None:
        failure = torch.zeros_like(label)
    else:
        failure = failure.reshape(-1, 1).bool().to(label.device)
    terminated = label | failure
    truncated = boundary & ~terminated
    done_key, terminated_key, truncated_key = _end_keys(reward_key)
    return {
        unravel_key(reward_key): label.float(),
        terminated_key: terminated,
        truncated_key: truncated,
        done_key: terminated | truncated,
    }


class LabelProvenance(TensorDictModuleBase):
    """Records how each transition's reward was produced, so it can be revised later.

    Writes ``("label", "checked")`` (``False``: nobody answered for it yet),
    ``("label", "version")`` (the reward model version that labelled it),
    ``("label", "boundary")`` (whether it ended its episode when collected,
    which :func:`reward_patch` needs to turn a false success into a time-out)
    and ``("label", "failure")`` (whether the environment terminated it without
    a claimed success, a positive reward, so a relabel keeps it terminated).
    :class:`RewardModelHook` raises :attr:`version` after each refit.

    The episode-end entries are read next to ``reward_key``. Without a
    terminated entry, a done transition that was not truncated counts as
    terminated.

    Offline data (demos) should go through it as well before it is written.
    :class:`~torchrl.trainers.algorithms.offline_to_online.OfflineToOnlineReplayBufferHook`
    stores collected transitions with the keys of the offline data, so when
    the offline data lacks these keys they are dropped from the collected
    transitions too, and :class:`RewardFeedbackHook` (with ``write_back=True``)
    and :class:`RewardModelHook` raise. Whatever their checked flag, offline
    rows are never relabelled unless :class:`RewardModelHook` is built with
    ``relabel_offline=True``.

    Keyword Args:
        version (int, optional): starting reward model version. Defaults to ``0``.
        reward_key (NestedKey, optional): reward entry, a positive value meaning
            a claimed success. Defaults to ``("next", "reward")``.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from torchrl.trainers.reward_feedback import LabelProvenance
        >>> td = TensorDict(
        ...     {("next", "reward"): torch.tensor([[0.0], [1.0], [0.0], [0.0]]),
        ...      ("next", "done"): torch.tensor([[False], [True], [True], [True]]),
        ...      ("next", "terminated"): torch.tensor([[False], [True], [False], [True]]),
        ...      ("next", "truncated"): torch.tensor([[False], [False], [True], [False]])},
        ...     [4],
        ... )
        >>> td = LabelProvenance()(td)
        >>> td["label", "boundary"].squeeze(-1)
        tensor([False,  True,  True,  True])
        >>> td["label", "failure"].squeeze(-1)
        tensor([False, False, False,  True])
    """

    out_keys = [CHECKED_KEY, VERSION_KEY, BOUNDARY_KEY, FAILURE_KEY]

    def __init__(self, *, version: int = 0, reward_key: NestedKey = REWARD_KEY) -> None:
        super().__init__()
        self.version = int(version)
        self.reward_key = unravel_key(reward_key)
        self.done_key, self.terminated_key, self.truncated_key = _end_keys(
            self.reward_key
        )
        self.in_keys = [
            self.reward_key,
            self.done_key,
            self.terminated_key,
            self.truncated_key,
        ]

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        done = tensordict.get(self.done_key)
        truncated = tensordict.get(self.truncated_key, None)
        if truncated is None:
            truncated = torch.zeros_like(done)
        terminated = tensordict.get(self.terminated_key, None)
        if terminated is None:
            terminated = done & ~truncated
        claimed = tensordict.get(self.reward_key).reshape(done.shape) > 0
        tensordict.set(CHECKED_KEY, torch.zeros_like(done, dtype=torch.bool))
        tensordict.set(
            VERSION_KEY, torch.full_like(done, self.version, dtype=torch.int64)
        )
        tensordict.set(BOUNDARY_KEY, done | truncated)
        tensordict.set(FAILURE_KEY, terminated & ~claimed)
        return tensordict


class ClaimedPositives(TensorDictModuleBase):
    """Query rule asking about every claimed success, oldest or newest first.

    Writes a positive ``"score"`` for transitions rewarded as a success and zero
    for the others.

    Keyword Args:
        order (str, optional): ``"oldest"`` or ``"newest"`` first. Defaults to
            ``"oldest"``.
        reward_key (NestedKey, optional): stored reward. Defaults to
            ``("next", "reward")``.
    """

    out_keys = ["score"]

    def __init__(
        self,
        *,
        order: Literal["oldest", "newest"] = "oldest",
        reward_key: NestedKey = REWARD_KEY,
    ) -> None:
        super().__init__()
        if order not in ("oldest", "newest"):
            raise ValueError(f"Unknown order {order!r}.")
        self.order = order
        self.reward_key = unravel_key(reward_key)
        self.in_keys = [self.reward_key, "age"]

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        claimed = tensordict.get(self.reward_key).reshape(-1) > 0
        age = tensordict.get("age").float().reshape(-1)
        rank = 1.0 + age if self.order == "oldest" else 1.0 / (1.0 + age)
        tensordict.set("score", torch.where(claimed, rank, torch.zeros_like(rank)))
        return tensordict


class TopConfidence(TensorDictModuleBase):
    """Query rule asking about the states the reward model is most sure are successes.

    The query rule of VICE-RAQ (Singh et al., "End-to-End Robotic Reinforcement
    Learning without Reward Engineering", https://arxiv.org/abs/1904.07854).

    Keyword Args:
        prob_key (NestedKey, optional): stored success probability. Defaults to
            ``("next", "success_prob")``.
    """

    out_keys = ["score"]

    def __init__(self, *, prob_key: NestedKey = ("next", "success_prob")) -> None:
        super().__init__()
        self.prob_key = unravel_key(prob_key)
        self.in_keys = [self.prob_key]

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        tensordict.set("score", tensordict.get(self.prob_key).reshape(-1) + 1e-6)
        return tensordict


class OracleAnswerer(TensorDictModuleBase):
    """Answers success questions from a stored ground-truth entry.

    Stands in for a person in simulation: it copies ``answer_key`` (for
    instance the simulator's success flag) to ``("label", "answer")``. Keeping
    the ground truth behind an answerer means nothing else in training reads
    it, and a person can replace this module without changing the learner.

    Keyword Args:
        answer_key (NestedKey, optional): ground-truth entry. Defaults to
            ``("next", "success")``.
    """

    out_keys = [ANSWER_KEY]

    def __init__(self, *, answer_key: NestedKey = ("next", "success")) -> None:
        super().__init__()
        self.answer_key = unravel_key(answer_key)
        self.in_keys = [self.answer_key]

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        tensordict.set(ANSWER_KEY, tensordict.get(self.answer_key).reshape(-1).bool())
        return tensordict


class QueryBudget:
    """Hands out questions at a fixed rate per 1000 collected frames.

    Whole questions are handed out after each batch. Unused ones are lost, so
    the budget cannot be saved up for later.

    Args:
        rate (float): questions per 1000 frames.
    """

    def __init__(self, rate: float) -> None:
        if rate < 0:
            raise ValueError(f"rate must be nonnegative, got {rate}.")
        self.rate = float(rate)
        self.credit = 0.0
        self.spent = 0

    def accrue(self, frames: int) -> int:
        """Adds the credit earned by ``frames`` frames and returns the whole questions."""
        self.credit += self.rate * frames / 1000.0
        questions = int(math.floor(self.credit + 1e-9))
        self.credit -= questions
        return questions

    def state_dict(self) -> dict[str, Any]:
        return {"credit": self.credit, "spent": self.spent}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.credit = float(state_dict["credit"])
        self.spent = int(state_dict["spent"])


class RewardFeedbackHook(TrainerHookBase):
    """Asks questions about recently stored transitions and writes the answers back.

    Registered on ``pre_epoch`` after
    :class:`~torchrl.trainers.algorithms.offline_to_online.OfflineToOnlineReplayBufferHook`,
    it reads the write addresses that hook returns. It keeps the last ``window``
    batches as candidates, lets ``query_rule`` score the unchecked ones, asks
    ``answerer`` about the top scores the budget allows, and patches every
    stored copy of each answered transition with :func:`reward_patch`, marking it
    checked so a reward model never overwrites it. Answers are kept for
    :class:`RewardModelHook`.

    With ``write_back=False`` the stored rewards are left as they are and the
    answers are only recorded. This is how HIL-SERL reviews a classifier: a
    person checks the successes it claims during training, and the false ones
    become negatives for the next classifier rather than corrections to the
    running buffer.

    Before choosing, the entries ``query_rule`` reads (other than ``"age"``)
    and ``reward_key`` are read again from the buffer, so the rule and the
    counts of corrections see the rewards as they are stored now, for
    instance after a :class:`RewardModelHook` relabelled them. Candidates whose
    stored copies were all overwritten, or that are stored as checked, are
    dropped. Only collected transitions are candidates: offline data (demos)
    is never asked about.

    With ``write_back=True`` the collected batch must hold
    ``("label", "boundary")`` and ``("label", "failure")`` from
    :class:`LabelProvenance`, which the replay hook keeps only if the offline
    data carries the provenance keys too.

    Args:
        replay_buffer (ReplayBufferEnsemble): buffer the transitions were
            written to, in ``routing_mode="mask"`` with generation-tracking
            writers. Any other buffer raises, since it returns no addresses to
            revise its records through.
        query_rule (TensorDictModuleBase): writes a ``"score"`` per candidate;
            candidates scored zero are never asked about. It may read ``"age"``,
            the number of batches since the candidate was collected.
        answerer (TensorDictModuleBase): writes a boolean ``("label", "answer")``
            per question.

    Keyword Args:
        rate (float): questions per 1000 collected frames.
        window (int, optional): number of recent batches to choose from.
            Defaults to ``20``.
        address_key (NestedKey, optional): entry holding the write addresses.
            Defaults to ``"replay_address"``.
        observation_key (NestedKey, optional): entry stored with each answer for
            refitting. Defaults to ``("next", "observation")``.
        reward_key (NestedKey, optional): stored reward, read to count the
            corrections and written by the answers, along with the episode-end
            entries next to it (see :func:`reward_patch`). Defaults to
            ``("next", "reward")``.
        write_back (bool, optional): whether answers patch the stored
            transitions. Defaults to ``True``.
    """

    def __init__(
        self,
        replay_buffer: ReplayBufferEnsemble,
        query_rule: TensorDictModuleBase,
        answerer: TensorDictModuleBase,
        *,
        rate: float,
        window: int = 20,
        address_key: NestedKey = "replay_address",
        observation_key: NestedKey = ("next", "observation"),
        reward_key: NestedKey = REWARD_KEY,
        write_back: bool = True,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be positive, got {window}.")
        _check_replay_buffer(replay_buffer, type(self).__name__, mask=True)
        self.replay_buffer = replay_buffer
        self.query_rule = query_rule
        self.answerer = answerer
        self.budget = QueryBudget(rate)
        self.window = int(window)
        self.address_key = unravel_key(address_key)
        self.observation_key = unravel_key(observation_key)
        self.reward_key = unravel_key(reward_key)
        self.write_back = bool(write_back)
        rule_keys = {unravel_key(k) for k in query_rule.in_keys} - {"age"}
        keys = {
            self.observation_key,
            self.reward_key,
            *rule_keys,
            *(unravel_key(k) for k in answerer.in_keys),
        }
        if self.write_back:
            keys.update((BOUNDARY_KEY, FAILURE_KEY))
        self._keys = sorted(keys, key=str)
        self._current_keys = sorted(rule_keys | {self.reward_key}, key=str)
        self._pool: list[TensorDictBase] = []
        self._batch_id = -1
        self._answers: list[TensorDictBase] = []
        self.questions = 0
        self.corrected = 0
        self.false_positives = 0

    @property
    def answers(self) -> TensorDictBase | None:
        """Answered transitions: ``"observation"`` and boolean ``"label"``."""
        if not self._answers:
            return None
        return torch.cat(self._answers)

    def __call__(self, batch: TensorDictBase | None) -> TensorDictBase | None:
        if batch is None:
            return batch
        present = batch.keys(True)
        if self.address_key not in present:
            raise RuntimeError(
                f"The batch holds no write addresses under {self.address_key!r}. "
                "Register this hook after the OfflineToOnlineReplayBufferHook "
                "writing to the same ensemble (OfflineToOnlineTrainer registers "
                "one itself)."
            )
        missing = [key for key in self._keys if key not in present]
        if missing:
            hint = (
                " Provenance keys are dropped when the offline data lacks them: "
                "pass the offline data through LabelProvenance before writing it."
                if BOUNDARY_KEY in missing or FAILURE_KEY in missing
                else ""
            )
            raise ValueError(
                f"The collected batch is missing {missing}, needed to ask "
                f"about it.{hint}"
            )
        self._batch_id += 1
        frames = batch.shape[0]
        part = batch.select(*self._keys)
        part.set("address", batch.get(self.address_key))
        part.set("batch_id", torch.full((frames,), self._batch_id))
        part.set("checked", torch.zeros(frames, dtype=torch.bool))
        self._pool.append(part)
        self._pool = self._pool[-self.window :]
        questions = self.budget.accrue(frames)
        if questions:
            self._ask(questions)
        return batch

    @torch.no_grad()
    def _current(self, candidates: TensorDictBase) -> torch.Tensor:
        """Reads the candidates' entries as stored now and says which can be asked about.

        Each candidate is read from its last stored copy whose slot was not
        overwritten. A candidate is eligible when such a copy exists and it is
        not stored as checked.
        """
        address = candidates.get("address")
        present = address.get("present")
        index = address.get("index")
        generation = address.get("index_generation")
        found = torch.zeros_like(present[:, 0])
        checked = torch.zeros_like(found)
        for member_id in reversed(range(present.shape[-1])):
            rows = (present[:, member_id] & ~found).nonzero().squeeze(-1)
            if not rows.numel():
                continue
            member = self.replay_buffer[member_id]
            local = index[rows, member_id]
            live = member.writer.generations_of(local).reshape(-1).to(
                generation.device
            ) == generation[rows, member_id].reshape(-1)
            rows, local = rows[live], local[live]
            if not rows.numel():
                continue
            stored = _stored_entries(member, [*self._current_keys, CHECKED_KEY])
            stored = stored[local.to(stored.device)]
            for key in self._current_keys:
                if key in stored.keys(True):
                    value = candidates.get(key)
                    value[rows] = stored.get(key).to(value.device, value.dtype)
            if CHECKED_KEY in stored.keys(True):
                checked[rows] = stored.get(CHECKED_KEY).reshape(-1).to(checked.device)
            found[rows] = True
        return found & ~checked

    def _close(self, rows: torch.Tensor) -> None:
        offset = 0
        for part in self._pool:
            local = rows[(rows >= offset) & (rows < offset + part.shape[0])] - offset
            part.get("checked")[local] = True
            offset += part.shape[0]

    @torch.no_grad()
    def _ask(self, questions: int) -> None:
        candidates = torch.cat(self._pool)
        open_rows = (~candidates.get("checked")).nonzero().squeeze(-1)
        if not open_rows.numel():
            return
        open_candidates = candidates[open_rows]
        eligible = self._current(open_candidates)
        self._close(open_rows[~eligible])
        open_rows = open_rows[eligible]
        open_candidates = open_candidates[eligible]
        if not open_rows.numel():
            return
        open_candidates.set(
            "age", (self._batch_id - open_candidates.get("batch_id")).float()
        )
        score = self.query_rule(open_candidates).get("score").reshape(-1)
        k = min(questions, int((score > 0).sum()))
        if not k:
            return
        chosen = score.topk(k).indices
        asked = open_candidates[chosen]
        label = self.answerer(asked.clone()).get(ANSWER_KEY).reshape(-1).bool()
        if self.write_back:
            patch = reward_patch(
                label,
                asked.get(BOUNDARY_KEY),
                failure=asked.get(FAILURE_KEY),
                reward_key=self.reward_key,
            )
            patch[CHECKED_KEY] = torch.ones_like(label).reshape(-1, 1)
            address = asked.get("address")
            self.replay_buffer.update_if_present(
                index=address.select("buffer_ids", "index", "present"),
                generation=address.get("index_generation"),
                patch=patch,
            )
        self.questions += k
        self.budget.spent += k
        claimed = asked.get(self.reward_key).reshape(-1).to(label.device) > 0
        self.corrected += int((label != claimed).sum())
        self.false_positives += int((claimed & ~label).sum())
        self._answers.append(
            TensorDict(
                {
                    "observation": asked.get(self.observation_key).cpu(),
                    "label": label.cpu(),
                },
                [k],
            )
        )
        self._close(open_rows[chosen])

    def metrics(self) -> dict[str, float]:
        answers = self.answers
        positives = int(answers.get("label").sum()) if answers is not None else 0
        return {
            "feedback/questions": float(self.questions),
            "feedback/corrected": float(self.corrected),
            "feedback/false_positives": float(self.false_positives),
            "feedback/answered_positive": float(positives),
        }

    def state_dict(self) -> dict[str, Any]:
        pool = torch.cat(self._pool) if self._pool else None
        answers = self.answers
        return {
            "budget": self.budget.state_dict(),
            "batch_id": self._batch_id,
            "questions": self.questions,
            "corrected": self.corrected,
            "false_positives": self.false_positives,
            "pool": _td_state(pool) if pool is not None else None,
            "answers": _td_state(answers) if answers is not None else None,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.budget.load_state_dict(state_dict["budget"])
        self._batch_id = int(state_dict["batch_id"])
        self.questions = int(state_dict["questions"])
        self.corrected = int(state_dict["corrected"])
        self.false_positives = int(state_dict.get("false_positives", 0))
        self._pool = []
        if state_dict.get("pool") is not None:
            pool = _td_from_state(state_dict["pool"])
            if self.write_back and FAILURE_KEY not in pool.keys(True):
                pool.set(FAILURE_KEY, torch.zeros_like(pool.get(BOUNDARY_KEY)))
            for batch_id in pool.get("batch_id").unique(sorted=True).tolist():
                self._pool.append(pool[pool.get("batch_id") == batch_id])
        self._answers = []
        if state_dict.get("answers") is not None:
            self._answers.append(_td_from_state(state_dict["answers"]))

    def register(self, trainer: Trainer, name: str = "reward_feedback") -> None:
        trainer.register_op("pre_epoch", self)
        trainer.register_module(name, self)


class RewardModelHook(TrainerHookBase):
    """Refits a success classifier on answers and relabels the transitions nobody checked.

    Every ``refit_every`` collected batches the classifier is fine-tuned on the
    labelled data (for instance demo frames whose success the demonstrator
    marked), the answers of a :class:`RewardFeedbackHook`, and optionally
    ``assumed_negatives`` unchecked online transitions labelled as failures, as
    VICE does. Each transition of the online member that is not checked is then
    relabelled with :func:`reward_patch` and stamped with the new
    :class:`LabelProvenance` version. The classifier is updated in place, so an
    environment transform holding the same module labels new transitions with
    it too.

    Offline rewards are treated as checked: the rows of the offline members,
    demos and the collected transitions copied there alike, keep the reward
    they were stored with (answers of a :class:`RewardFeedbackHook` still
    patch every copy). With ``relabel_offline=True`` their unchecked rows are
    relabelled too, so demos whose reward must be kept should then be stored
    with ``("label", "checked")`` set to ``True``.

    The classifier is called on observations where they are stored: on the
    replay storage device when relabelling and on the CPU when refitting. A
    classifier kept on another device moves its inputs there itself; the refit
    loss is computed on the device of its outputs.

    Args:
        classifier (nn.Module): maps an observation to ``(probability,
            prediction)`` and exposes ``logits(observation)`` for training.
        replay_buffer (ReplayBufferEnsemble): buffer whose online member, the
            last one, is relabelled, with generation-tracking writers.
        provenance (LabelProvenance): version stamp raised after each refit.

    Keyword Args:
        feedback (RewardFeedbackHook, optional): source of answers. Defaults to
            ``None``.
        labelled (TensorDictBase, optional): extra training data with
            ``"observation"`` and boolean ``"label"`` entries. Defaults to ``None``.
        refit_every (int, optional): collected batches between refits.
            Defaults to ``10``.
        steps (int, optional): gradient steps per refit. Defaults to ``200``.
        lr (float, optional): learning rate of the refit. Defaults to ``3e-4``.
        batch_size (int, optional): refit batch size. Defaults to ``256``.
        assumed_negatives (int, optional): unchecked online transitions added as
            failures to each refit. Defaults to ``0``.
        observation_key (NestedKey, optional): stored observation the classifier
            reads. Defaults to ``("next", "observation")``.
        prob_key (NestedKey, optional): stored success probability, rewritten on
            relabelling. Defaults to ``("next", "success_prob")``.
        seed (int, optional): seed of the refit's minibatch sampling. Defaults
            to ``0``.
        relabel_offline (bool, optional): whether the unchecked rows of the
            offline members are relabelled as well. Defaults to ``False``.
        reward_key (NestedKey, optional): stored reward, rewritten on
            relabelling along with the episode-end entries next to it (see
            :func:`reward_patch`). Defaults to ``("next", "reward")``.
    """

    def __init__(
        self,
        classifier: nn.Module,
        replay_buffer: ReplayBufferEnsemble,
        provenance: LabelProvenance,
        *,
        feedback: RewardFeedbackHook | None = None,
        labelled: TensorDictBase | None = None,
        refit_every: int = 10,
        steps: int = 200,
        lr: float = 3e-4,
        batch_size: int = 256,
        assumed_negatives: int = 0,
        observation_key: NestedKey = ("next", "observation"),
        prob_key: NestedKey = ("next", "success_prob"),
        seed: int = 0,
        relabel_offline: bool = False,
        reward_key: NestedKey = REWARD_KEY,
    ) -> None:
        if refit_every < 1:
            raise ValueError(f"refit_every must be positive, got {refit_every}.")
        _check_replay_buffer(replay_buffer, type(self).__name__, mask=False)
        self.classifier = classifier
        self.replay_buffer = replay_buffer
        self.provenance = provenance
        self.feedback = feedback
        self.labelled = labelled
        self.refit_every = int(refit_every)
        self.steps = int(steps)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.assumed_negatives = int(assumed_negatives)
        self.observation_key = unravel_key(observation_key)
        self.prob_key = unravel_key(prob_key)
        self.generator = torch.Generator().manual_seed(seed)
        self.relabel_offline = bool(relabel_offline)
        self.reward_key = unravel_key(reward_key)
        self._batch_id = -1
        self.refits = 0
        self.relabelled = 0
        self.last_loss = float("nan")

    def __call__(self, batch: TensorDictBase | None) -> TensorDictBase | None:
        if batch is None:
            return batch
        self._batch_id += 1
        if self._batch_id % self.refit_every:
            return batch
        data = self._training_data()
        if data is None:
            return batch
        self.last_loss = self._refit(data.get("observation"), data.get("label"))
        self.provenance.version += 1
        self.refits += 1
        members = self.replay_buffer._rbs
        for member in members if self.relabel_offline else members[-1:]:
            self.relabelled += self._relabel(member)
        return batch

    def _training_data(self) -> TensorDictBase | None:
        parts = []
        if self.labelled is not None:
            parts.append(self.labelled.select("observation", "label").cpu())
        if self.feedback is not None and self.feedback.answers is not None:
            parts.append(self.feedback.answers)
        if self.assumed_negatives:
            online = self.replay_buffer._rbs[-1]
            if len(online):
                stored = _stored_entries(online, [CHECKED_KEY, self.observation_key])
                unchecked = (~stored.get(CHECKED_KEY).reshape(-1)).nonzero().reshape(-1)
                pick = torch.randperm(len(unchecked), generator=self.generator)[
                    : self.assumed_negatives
                ]
                observation = stored.get(self.observation_key)[
                    unchecked[pick.to(unchecked.device)]
                ].cpu()
                parts.append(
                    TensorDict(
                        {
                            "observation": observation,
                            "label": torch.zeros(len(observation), dtype=torch.bool),
                        },
                        [len(observation)],
                    )
                )
        if not parts:
            return None
        data = torch.cat(parts)
        return data if data.shape[0] else None

    def _refit(self, observation: torch.Tensor, label: torch.Tensor) -> float:
        label = label.float().reshape(-1)
        pos_weight = (1 - label).sum() / label.sum().clamp_min(1)
        # With only positives, use ordinary BCE rather than zeroing the objective.
        pos_weight = torch.where(
            pos_weight > 0, pos_weight, torch.ones_like(pos_weight)
        )
        optimizer = torch.optim.Adam(self.classifier.parameters(), lr=self.lr)
        loss = torch.zeros(())
        with torch.enable_grad():
            for _ in range(self.steps):
                rows = torch.randint(
                    len(label),
                    (min(self.batch_size, len(label)),),
                    generator=self.generator,
                )
                logits = self.classifier.logits(
                    observation[rows.to(observation.device)]
                ).squeeze(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    label[rows].to(logits.device),
                    pos_weight=pos_weight.to(logits.device),
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return float(loss.detach())

    @torch.no_grad()
    def _relabel(self, member) -> int:
        # Capture record identities and values together. Storage views can be
        # overwritten while inference runs after these locks are released.
        with member._replay_lock, member._write_lock:
            size = len(member)
            if not size:
                return 0
            stored = _stored_entries(
                member,
                [
                    CHECKED_KEY,
                    self.observation_key,
                    self.reward_key,
                    BOUNDARY_KEY,
                    FAILURE_KEY,
                ],
            ).clone()
            index = torch.arange(size, device=member.storage.device)
            generation = member.writer.generations_of(index)
        if CHECKED_KEY not in stored.keys(True):
            raise ValueError(
                f"A relabelled member stores no {CHECKED_KEY!r}, so the transitions "
                "a person checked cannot be told apart. Pass the collected and the "
                "offline data through LabelProvenance before writing them."
            )
        open_rows = ~stored.get(CHECKED_KEY).reshape(-1)
        if not open_rows.any():
            return 0
        outputs = [
            self.classifier(chunk)
            for chunk in stored.get(self.observation_key).split(16 * self.batch_size)
        ]
        prob = torch.cat([chunk_prob for chunk_prob, _ in outputs])
        pred = torch.cat([chunk_pred for _, chunk_pred in outputs])
        pred = pred.reshape(-1).to(open_rows.device)
        changed = (pred != (stored.get(self.reward_key).reshape(-1) > 0)) & open_rows
        rows = index[open_rows]
        failure = stored.get(FAILURE_KEY, None)
        patch = reward_patch(
            pred[open_rows],
            stored.get(BOUNDARY_KEY)[open_rows],
            failure=failure[open_rows] if failure is not None else None,
            reward_key=self.reward_key,
        )
        patch[self.prob_key] = prob.reshape(-1, 1).to(open_rows.device)[open_rows]
        patch[VERSION_KEY] = torch.full(
            (len(rows), 1), self.provenance.version, device=rows.device
        )
        result = member.update_if_present(
            index=rows,
            generation=generation[open_rows],
            patch=patch,
            # False can replace False but not True: check eligibility atomically
            # with the reward patch, preserving answers received during inference.
            version_key=CHECKED_KEY,
            version=False,
        )
        return int((changed[open_rows] & result.updated.to(changed.device)).sum())

    def metrics(self) -> dict[str, float]:
        return {
            "reward_model/version": float(self.provenance.version),
            "reward_model/refits": float(self.refits),
            "reward_model/relabelled": float(self.relabelled),
            "reward_model/refit_loss": self.last_loss,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "classifier": self.classifier.state_dict(),
            "version": self.provenance.version,
            "batch_id": self._batch_id,
            "refits": self.refits,
            "relabelled": self.relabelled,
            "generator": self.generator.get_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.classifier.load_state_dict(state_dict["classifier"])
        self.provenance.version = int(state_dict["version"])
        self._batch_id = int(state_dict["batch_id"])
        self.refits = int(state_dict["refits"])
        self.relabelled = int(state_dict["relabelled"])
        self.generator.set_state(state_dict["generator"])

    def register(self, trainer: Trainer, name: str = "reward_model") -> None:
        trainer.register_op("pre_epoch", self)
        trainer.register_module(name, self)


class HumanFeedbackLogger(TrainerHookBase):
    """Logs what the human costs and how far the rewards are from the truth.

    Logged on ``pre_steps_log`` for each collected batch:

    - ``human/intervention_rate`` over the last ``window`` batches, and the
      ``human/seconds`` spent intervening and answering, counting
      ``query_seconds`` per answer.
    - ``reward/claims``: rewarded transitions collected so far.
    - With ``oracle_key``, which only diagnostics may read:
      ``reward/false_claims`` and ``reward/false_claim_rate`` (claimed successes
      that did not happen, per failure), ``reward/missed``, and, with
      ``replay_buffer``, ``replay/label_error`` per member: the share of stored
      transitions whose reward disagrees with the truth at this moment. These
      are the reward-hacking signals.
    - ``train/episode_success`` and ``train/predicted_success`` over episodes
      that ended in the batch, from ``episode_success_key`` and the episode
      reward.
    - Answers and refits of ``feedback`` and ``reward_model`` hooks.

    Keyword Args:
        control_freq (float): control steps per second, to turn steps into seconds.
        intervention_key (NestedKey, optional): boolean intervention flag. A
            batch without it counts as not intervened. Defaults to
            ``"intervention"``.
        oracle_key (NestedKey, optional): ground-truth success. Defaults to
            ``None`` (no ground-truth diagnostics).
        replay_buffer (ReplayBufferEnsemble, optional): buffer to audit.
        member_names (sequence of str, optional): names of the members in the
            logged keys. Defaults to ``("offline", "online")``.
        feedback (RewardFeedbackHook, optional): source of question counts.
        reward_model (RewardModelHook, optional): source of refit counts.
        query_seconds (float, optional): human seconds per answer. Defaults to ``3.0``.
        window (int, optional): batches averaged for the intervention rate.
            Defaults to ``20``.
        audit_every (int, optional): batches between replay audits, the first
            batch included. Defaults to ``10``.
        episode_success_key (NestedKey, optional): ground-truth episode success
            at episode ends. Defaults to ``("next", "episode_success")``.
        episode_reward_key (NestedKey, optional): episode reward at episode ends.
            Defaults to ``("next", "episode_reward")``.
        reward_key (NestedKey, optional): reward, a positive value meaning a
            claimed success. Episode ends are read from the ``"done"`` entry
            next to it. Defaults to ``("next", "reward")``.
    """

    def __init__(
        self,
        *,
        control_freq: float,
        intervention_key: NestedKey = "intervention",
        oracle_key: NestedKey | None = None,
        replay_buffer: ReplayBufferEnsemble | None = None,
        member_names: Sequence[str] = ("offline", "online"),
        feedback: RewardFeedbackHook | None = None,
        reward_model: RewardModelHook | None = None,
        query_seconds: float = 3.0,
        window: int = 20,
        audit_every: int = 10,
        episode_success_key: NestedKey = ("next", "episode_success"),
        episode_reward_key: NestedKey = ("next", "episode_reward"),
        reward_key: NestedKey = REWARD_KEY,
    ) -> None:
        self.control_freq = float(control_freq)
        self.intervention_key = unravel_key(intervention_key)
        self.oracle_key = unravel_key(oracle_key) if oracle_key is not None else None
        self.replay_buffer = replay_buffer
        self.member_names = tuple(member_names)
        self.feedback = feedback
        self.reward_model = reward_model
        self.query_seconds = float(query_seconds)
        self.window = int(window)
        if audit_every < 1:
            raise ValueError(f"audit_every must be positive, got {audit_every}.")
        self.audit_every = int(audit_every)
        self.episode_success_key = unravel_key(episode_success_key)
        self.episode_reward_key = unravel_key(episode_reward_key)
        self.reward_key = unravel_key(reward_key)
        self.done_key = _end_keys(self.reward_key)[0]
        self._recent: list[tuple[int, int]] = []
        self._batches = 0
        self.frames = 0
        self.intervened = 0
        self.claims = 0
        self.false_claims = 0
        self.failures = 0
        self.missed = 0

    def __call__(self, batch: TensorDictBase | None) -> dict[str, float] | None:
        if batch is None:
            return None
        batch = batch.reshape(-1)
        self._batches += 1
        frames = batch.shape[0]
        intervention = batch.get(self.intervention_key, None)
        intervened = int(intervention.sum()) if intervention is not None else 0
        self.frames += frames
        self.intervened += intervened
        self._recent = (self._recent + [(intervened, frames)])[-self.window :]
        questions = self.feedback.questions if self.feedback is not None else 0
        out = {
            "human/intervention_rate": sum(i for i, _ in self._recent)
            / max(sum(f for _, f in self._recent), 1),
            "human/seconds": self.intervened / self.control_freq
            + questions * self.query_seconds,
        }
        claimed = batch.get(self.reward_key).reshape(-1) > 0
        self.claims += int(claimed.sum())
        out["reward/claims"] = float(self.claims)
        if self.oracle_key is not None:
            truth = batch.get(self.oracle_key).reshape(-1).bool()
            self.false_claims += int((claimed & ~truth).sum())
            self.missed += int((~claimed & truth).sum())
            self.failures += int((~truth).sum())
            out["reward/false_claims"] = float(self.false_claims)
            out["reward/false_claim_rate"] = self.false_claims / max(self.failures, 1)
            out["reward/missed"] = float(self.missed)
            if (
                self.replay_buffer is not None
                and (self._batches - 1) % self.audit_every == 0
            ):
                out.update(self._audit())
        done = batch.get(self.done_key).reshape(-1)
        if done.any():
            if self.episode_success_key in batch.keys(True):
                out["train/episode_success"] = float(
                    batch.get(self.episode_success_key).reshape(-1)[done].float().mean()
                )
            if self.episode_reward_key in batch.keys(True):
                out["train/predicted_success"] = float(
                    (batch.get(self.episode_reward_key).reshape(-1)[done] > 0)
                    .float()
                    .mean()
                )
        if self.feedback is not None:
            out.update(self.feedback.metrics())
        if self.reward_model is not None:
            out.update(self.reward_model.metrics())
        return out

    @torch.no_grad()
    def _audit(self) -> dict[str, float]:
        out = {}
        for name, member in zip(self.member_names, self.replay_buffer._rbs):
            size = len(member)
            if not size:
                continue
            stored = _stored_entries(member, [self.reward_key, self.oracle_key])
            reward = stored.get(self.reward_key).reshape(-1) > 0
            truth = stored.get(self.oracle_key).reshape(-1).bool()
            out[f"replay/label_error_{name}"] = float((reward != truth).float().mean())
            out[f"replay/false_positive_rows_{name}"] = float((reward & ~truth).sum())
            out[f"replay/size_{name}"] = float(size)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "recent": self._recent,
            "batches": self._batches,
            "frames": self.frames,
            "intervened": self.intervened,
            "claims": self.claims,
            "false_claims": self.false_claims,
            "failures": self.failures,
            "missed": self.missed,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._recent = [tuple(item) for item in state_dict["recent"]]
        self._batches = int(state_dict["batches"])
        for key in (
            "frames",
            "intervened",
            "claims",
            "false_claims",
            "failures",
            "missed",
        ):
            setattr(self, key, int(state_dict[key]))

    def register(self, trainer: Trainer, name: str = "human_feedback_logger") -> None:
        trainer.register_op("pre_steps_log", self)
        trainer.register_module(name, self)
