# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Revise binary success rewards using human or oracle feedback.

Apply LabelProvenance before storage, RewardFeedbackHook to collect answers,
and RewardModelHook to refit a classifier and relabel unchecked transitions.
Success labels imply episode termination.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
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
    """Read selected entries without copying unrelated storage, such as images."""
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


def _binary_vector(value: torch.Tensor, name: str, count: int) -> torch.Tensor:
    """Check labels before boolean conversion can turn NaN into success."""
    if value.numel() != count:
        raise ValueError(
            f"Expected one {name} per transition, got {value.numel()} for {count}."
        )
    if value.dtype != torch.bool and not ((value == 0) | (value == 1)).all():
        raise ValueError(f"{name} must contain only binary values (0 or 1).")
    return value.reshape(-1).bool()


def _probabilities(value: torch.Tensor, count: int) -> torch.Tensor:
    """Reject non-finite or out-of-range probabilities before scoring or writing."""
    if value.numel() != count or not ((value >= 0) & (value <= 1)).all():
        raise ValueError("Expected one finite probability in [0, 1] per transition.")
    return value.reshape(-1)


def reward_patch(
    label: torch.Tensor,
    boundary: torch.Tensor,
    *,
    failure: torch.Tensor | None = None,
    reward_key: NestedKey = REWARD_KEY,
) -> dict[NestedKey, torch.Tensor]:
    """Convert success labels into rewards and episode-end flags.

    Rewards are 1 for success and 0 otherwise. Successes and recorded failures
    terminate; other recorded episode ends truncate, allowing bootstrapping.

    Args:
        label (torch.Tensor): boolean success label, one per transition.
        boundary (torch.Tensor): boolean original episode-end flags, one per transition.

    Keyword Args:
        failure (torch.Tensor, optional): boolean failure terminations recorded by
            :class:`LabelProvenance`. Defaults to ``None`` (all false).
        reward_key (NestedKey, optional): output reward key. Defaults to
            ``("next", "reward")``; ``done``, ``terminated`` and ``truncated``
            share its parent key.

    Returns:
        dict[NestedKey, torch.Tensor]: reward and episode-end updates, each of
        shape ``[N, 1]``.

    Examples:
        >>> import torch
        >>> from torchrl.trainers.reward_feedback import reward_patch
        >>> patch = reward_patch(
        ...     label=torch.tensor([False, False]),
        ...     boundary=torch.tensor([True, True]),
        ...     failure=torch.tensor([False, True]),
        ... )
        >>> patch["next", "terminated"].squeeze(-1)
        tensor([False,  True])
        >>> patch["next", "truncated"].squeeze(-1)
        tensor([ True, False])
    """
    count = boundary.numel()
    label = _binary_vector(label, "label", count).unsqueeze(-1)
    boundary = (
        _binary_vector(boundary, "boundary", count).to(label.device).unsqueeze(-1)
    )
    if failure is None:
        failure = torch.zeros_like(label)
    else:
        failure = (
            _binary_vector(failure, "failure", count).to(label.device).unsqueeze(-1)
        )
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
    """Record which episode ends must survive later reward corrections.

    Adds ``label/boundary`` (original episode end), ``label/failure`` (termination
    without positive reward), ``label/checked`` (false), and ``label/version``
    (current model version). :class:`RewardModelHook` advances the version after refits.

    Apply once to offline and collected transitions before storing them. Episode-end
    keys share the reward's parent; missing ``terminated`` uses ``done & ~truncated``,
    and missing ``truncated`` defaults to false.

    Keyword Args:
        version (int, optional): starting reward model version. Defaults to ``0``.
        reward_key (NestedKey, optional): reward key; positive values indicate
            predicted success. Defaults to ``("next", "reward")``.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from torchrl.trainers.reward_feedback import LabelProvenance
        >>> td = TensorDict(
        ...     {("next", "reward"): torch.tensor([[1.0], [0.0]]),
        ...      ("next", "done"): torch.tensor([[True], [True]]),
        ...      ("next", "terminated"): torch.tensor([[True], [True]])},
        ...     [2],
        ... )
        >>> td = LabelProvenance()(td)
        >>> td["label", "boundary"].squeeze(-1)
        tensor([True, True])
        >>> td["label", "failure"].squeeze(-1)
        tensor([False,  True])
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
        prob = _probabilities(tensordict.get(self.prob_key), tensordict.numel())
        tensordict.set("score", prob + 1e-6)
        return tensordict


class OracleAnswerer(TensorDictModuleBase):
    """Answer success questions using a stored ground-truth flag.

    Copies ``answer_key`` to the boolean ``("label", "answer")`` output. Use
    this in simulation in place of a human answerer.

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
        answer = _binary_vector(
            tensordict.get(self.answer_key), "answer", tensordict.numel()
        )
        tensordict.set(ANSWER_KEY, answer)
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
    """Request success labels for recent transitions and optionally correct replay.

    Register after the replay hook on ``pre_epoch``. Selects the highest positive
    scores from the last ``window`` batches, skipping checked or overwritten
    transitions. Stored rewards are refreshed before scoring; offline demos are
    never queried. Answers are available to :class:`RewardModelHook`.

    With ``write_back=True``, :func:`reward_patch` corrects each surviving copy
    and marks it checked, protecting it from model relabelling. Apply
    :class:`LabelProvenance` before storing offline and collected data.
    ``write_back=False`` only records answers; ``feedback/corrected`` counts
    label disagreements in either mode.

    Args:
        replay_buffer (ReplayBufferEnsemble): buffer the transitions were
            written to. Requires ``routing_mode="mask"`` and member writers
            with ``track_generations=True``.
        query_rule (TensorDictModuleBase): writes a ``"score"`` per candidate;
            only positive scores are eligible. May read ``"age"`` in batches.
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
        reward_key (NestedKey, optional): reward read and corrected by answers.
            Sibling episode-end keys follow :func:`reward_patch`. Defaults to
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
            with member._replay_lock, member._write_lock:
                local = index[rows, member_id]
                live = member.writer.generations_of(local).reshape(-1).to(
                    generation.device
                ) == generation[rows, member_id].reshape(-1)
                rows, local = rows[live], local[live]
                if not rows.numel():
                    continue
                stored = _stored_entries(member, [*self._current_keys, CHECKED_KEY])
                stored = stored[local.to(stored.device)].clone()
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
        if score.numel() != len(open_candidates):
            raise ValueError("Expected one query score per transition.")
        score = torch.where(torch.isfinite(score), score, 0.0)
        k = min(questions, int((score > 0).sum()))
        if not k:
            return
        chosen = score.topk(k).indices
        asked = open_candidates[chosen]
        label = _binary_vector(
            self.answerer(asked.clone()).get(ANSWER_KEY), "answer", k
        )
        if self.write_back:
            patch = reward_patch(
                label,
                asked.get(BOUNDARY_KEY),
                failure=asked.get(FAILURE_KEY),
                reward_key=self.reward_key,
            )
            patch[CHECKED_KEY] = torch.ones_like(label).reshape(-1, 1)
            address = asked.get("address")
            try:
                self.replay_buffer.update_if_present(
                    index=address.select("buffer_ids", "index", "present"),
                    generation=address.get("index_generation"),
                    patch=patch,
                )
            finally:
                self.replay_buffer._discard_prefetched_samples()
                for i, member in enumerate(self.replay_buffer._rbs):
                    if member._prefetch and address["present"][:, i].any():
                        member._discard_prefetched_samples()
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
    """Refit a binary success classifier and relabel unchecked replay transitions.

    Trains on labelled data, feedback answers and optional assumed negatives.
    Each refit updates the classifier and provenance version, then applies
    :func:`reward_patch` to unchecked online transitions. Overwritten or newly
    checked transitions are skipped during write-back.

    Offline rewards are preserved unless ``relabel_offline=True``; checked demos
    are always preserved. Training inputs arrive on CPU, relabelling inputs on
    the storage device. The classifier must handle any required device transfer.

    Args:
        classifier (nn.Module): maps an observation to ``(probability,
            prediction)`` and exposes ``logits(observation)`` for training.
        replay_buffer (ReplayBufferEnsemble): buffer whose online member, the
            last one, is relabelled, with generation-tracking writers.
        provenance (LabelProvenance): module whose version advances after each refit.

    Keyword Args:
        feedback (RewardFeedbackHook, optional): source of answers. Defaults to
            ``None``.
        labelled (TensorDictBase, optional): extra training data with
            ``"observation"`` and boolean ``"label"`` entries. Defaults to ``None``.
        validation (TensorDictBase, optional): held-out episodes with batch shape
            [episode, time] or [group, episode, time], classifier inputs under
            "observation" and binary per-frame truth under "label". Use full
            unpadded episodes, disjoint from refit data. Each group must retain
            at least as many correct first claims and have no more incorrect
            first claims. A candidate must make a correct claim somewhere.
            Defaults to None, updating in place without a validation copy.
        refit_every (int, optional): collected batches between refits.
            Defaults to ``10``.
        steps (int, optional): gradient steps per refit. Defaults to ``200``.
        lr (float, optional): refit learning rate. Defaults to ``3e-4``.
        batch_size (int, optional): refit batch size. Defaults to ``256``.
        assumed_negatives (int, optional): unchecked online transitions added as
            failures to each refit. Defaults to ``0``.
        observation_key (NestedKey, optional): stored observation the classifier
            reads. Defaults to ``("next", "observation")``.
        prob_key (NestedKey, optional): stored success probability, rewritten on
            relabelling. Defaults to ``("next", "success_prob")``.
        seed (int, optional): refit sampling seed. Defaults to ``0``.
        relabel_offline (bool, optional): whether the unchecked rows of the
            offline members are relabelled as well. Defaults to ``False``.
        reward_key (NestedKey, optional): relabelled reward. Sibling episode-end
            keys follow :func:`reward_patch`. Defaults to ``("next", "reward")``.
    """

    def __init__(
        self,
        classifier: nn.Module,
        replay_buffer: ReplayBufferEnsemble,
        provenance: LabelProvenance,
        *,
        feedback: RewardFeedbackHook | None = None,
        labelled: TensorDictBase | None = None,
        validation: TensorDictBase | None = None,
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
        if validation is not None:
            if validation.ndim not in (2, 3) or not validation.numel():
                raise ValueError("Validation needs nonempty episodes with a time axis.")
            validation = validation.select("observation", "label")
            labels = _binary_vector(
                validation["label"], "validation label", validation.numel()
            )
            if not labels.any() or labels.all():
                raise ValueError("Validation needs both positive and negative frames.")
        self.validation = validation
        self.rejected = 0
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
        classifier = self.classifier
        if self.validation is not None:
            # The collector holds the live module. Keep its parameters and buffers
            # unchanged until a candidate passes every validation group.
            classifier = deepcopy(self.classifier)
            baseline = self._first_claims(classifier.eval())
            classifier.train(self.classifier.training)
        label = _binary_vector(data["label"], "training label", len(data))
        self.last_loss = self._refit(classifier, data["observation"], label)
        if self.validation is not None:
            if not math.isfinite(self.last_loss) or not self._accept(
                classifier, baseline
            ):
                self.rejected += 1
                return batch
            self.classifier.load_state_dict(classifier.state_dict())
        self.provenance.version += 1
        self.refits += 1
        members = self.replay_buffer._rbs
        if not self.relabel_offline:
            members = members[-1:]
        try:
            for member in members:
                self.relabelled += self._relabel(member)
        finally:
            self.replay_buffer._discard_prefetched_samples()
            for member in members:
                member._discard_prefetched_samples()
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

    @torch.no_grad()
    def _first_claims(self, classifier: nn.Module) -> TensorDictBase:
        data = self.validation
        flat = data.reshape(-1)
        outputs = [
            classifier(chunk) for chunk in flat["observation"].split(self.batch_size)
        ]
        prob, pred = (torch.cat(parts) for parts in zip(*outputs))
        _probabilities(prob, len(flat))
        claim = _binary_vector(pred, "validation prediction", len(flat)).view(
            data.shape
        )
        truth = (
            data["label"].reshape(data.shape).to(device=claim.device, dtype=torch.bool)
        )
        first = claim & (claim.cumsum(-1) == 1)
        return TensorDict(
            correct=(first & truth).sum((-1, -2)),
            wrong=(first & ~truth).sum((-1, -2)),
            batch_size=data.shape[:-2],
        )

    def _accept(self, candidate: nn.Module, baseline: TensorDictBase) -> bool:
        try:
            current = self._first_claims(candidate.eval())
        except ValueError:
            # Malformed validation predictions cannot replace a valid classifier.
            return False
        return bool(
            current["correct"].any()
            & (current["correct"] >= baseline["correct"]).all()
            & (current["wrong"] <= baseline["wrong"]).all()
        )

    def _refit(
        self, classifier: nn.Module, observation: torch.Tensor, label: torch.Tensor
    ) -> float:
        label = label.float().reshape(-1)
        pos_weight = (1 - label).sum() / label.sum().clamp_min(1)
        # With only positives, use ordinary BCE rather than zeroing the objective.
        pos_weight = torch.where(
            pos_weight > 0, pos_weight, torch.ones_like(pos_weight)
        )
        optimizer = torch.optim.Adam(classifier.parameters(), lr=self.lr)
        loss = torch.zeros(())
        with torch.enable_grad():
            for _ in range(self.steps):
                rows = torch.randint(
                    len(label),
                    (min(self.batch_size, len(label)),),
                    generator=self.generator,
                )
                logits = classifier.logits(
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
        prob = _probabilities(prob, size)
        pred = _binary_vector(pred, "prediction", size).to(open_rows.device)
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
            "reward_model/rejected": float(self.rejected),
            "reward_model/relabelled": float(self.relabelled),
            "reward_model/refit_loss": self.last_loss,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "classifier": self.classifier.state_dict(),
            "version": self.provenance.version,
            "batch_id": self._batch_id,
            "refits": self.refits,
            "rejected": self.rejected,
            "relabelled": self.relabelled,
            "generator": self.generator.get_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.classifier.load_state_dict(state_dict["classifier"])
        self.provenance.version = int(state_dict["version"])
        self._batch_id = int(state_dict["batch_id"])
        self.refits = int(state_dict["refits"])
        self.rejected = int(state_dict.get("rejected", 0))
        self.relabelled = int(state_dict["relabelled"])
        self.generator.set_state(state_dict["generator"])

    def register(self, trainer: Trainer, name: str = "reward_model") -> None:
        trainer.register_op("pre_epoch", self)
        trainer.register_module(name, self)


class HumanFeedbackLogger(TrainerHookBase):
    """Log human effort, predicted successes and reward errors on ``pre_steps_log``.

    Reports intervention rate over recent frames and cumulative human time
    (intervention frames / control frequency + questions * query seconds).
    With ``oracle_key``, also counts false claims and missed successes.
    ``reward/false_claim_rate`` divides false claims by all true failures.
    Among all claimed successes, ``reward/precision`` is the fraction that
    are correct and ``reward/false_discovery_rate`` is the fraction that
    are incorrect. Both are zero until the first claim. ``reward/recall``
    counts the fraction of true successes detected, or zero before the first
    true success. These metrics accumulate across batches.

    Replay audits report each member's label-error rate and false-positive count.
    Episode-end entries, when present, supply ``train/episode_success`` and
    ``train/predicted_success`` (fraction with positive episode reward).
    Attached feedback and reward-model hooks contribute their metrics.

    Keyword Args:
        control_freq (float): control steps per second.
        intervention_key (NestedKey, optional): boolean intervention flag. A
            batch without it counts as not intervened. Defaults to
            ``"intervention"``.
        oracle_key (NestedKey, optional): ground-truth success. Defaults to
            ``None`` (no ground-truth diagnostics).
        replay_buffer (ReplayBufferEnsemble, optional): buffer to audit. Defaults
            to ``None`` (no replay audit).
        member_names (sequence of str, optional): log-key suffixes paired with
            members in order. Supply one unique name per member. Defaults to
            ``("offline", "online")``.
        feedback (RewardFeedbackHook, optional): source of question counts and metrics.
            Defaults to ``None``.
        reward_model (RewardModelHook, optional): source of refit metrics.
            Defaults to ``None``.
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
        frames = batch.shape[0]
        if self.oracle_key is not None:
            truth = _binary_vector(batch.get(self.oracle_key), "oracle label", frames)
        self._batches += 1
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
            self.false_claims += int((claimed & ~truth).sum())
            self.missed += int((~claimed & truth).sum())
            self.failures += int((~truth).sum())
            out["reward/false_claims"] = float(self.false_claims)
            out["reward/false_claim_rate"] = self.false_claims / max(self.failures, 1)
            denominator = max(self.claims, 1)
            correct = self.claims - self.false_claims
            out["reward/precision"] = correct / denominator
            out["reward/recall"] = correct / max(correct + self.missed, 1)
            out["reward/false_discovery_rate"] = self.false_claims / denominator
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
