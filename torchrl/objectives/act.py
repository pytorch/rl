# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tensordict import TensorDict, TensorDictBase, TensorDictParams
from tensordict.nn import TensorDictModule
from tensordict.utils import NestedKey

from torchrl.data.vla import ACTION_CHUNK_KEY
from torchrl.objectives.common import LossModule


class ACTLoss(LossModule):
    r"""Loss module for Action Chunking with Transformers (ACT).

    Implements the training objective from *Learning Fine-Grained Bimanual
    Manipulation with Low-Cost Hardware* (`Zhao et al., 2023
    <https://arxiv.org/abs/2304.13705>`_), pairing an L1
    chunk-reconstruction term with a KL-divergence penalty on the CVAE
    latent:

    .. math::

        \mathcal{L} = \underbrace{\|a_{\text{pred}} -
        a_{\text{chunk}}\|_1}_{\text{reconstruction}}
        + \beta \cdot
        \underbrace{D_{\mathrm{KL}}\!\left(q(z|o,a)\,\|\,
        \mathcal{N}(0,I)\right)}_{\text{KL}}

    The input tensordict stores expert chunks under
    ``("vla_action", "chunk")`` by default. The ``actor_network`` itself must
    read ``"observation"`` and ``"action_chunk"`` and write
    ``"action_pred"``, ``"mu"``, and ``"log_var"``. This matches the contract
    of :class:`~torchrl.modules.models.ACTModel` when wrapped with a
    :class:`~tensordict.nn.TensorDictModule`.

    Three values are returned in the output TensorDict:

    * ``"loss_act"`` — the full (differentiable) training loss.
    * ``"loss_reconstruction"`` — detached L1 reconstruction term (for
      logging).
    * ``"loss_kl"`` — detached KL term (for logging).

    Args:
        actor_network (TensorDictModule): ACT policy. Must expose ``in_keys``
            containing ``"observation"`` and ``"action_chunk"`` and write
            ``"action_pred"``, ``"mu"``, ``"log_var"``.

    Keyword Args:
        kl_weight (float, optional): β — weight on the KL divergence term.
            Defaults to ``10.0`` (as in the original paper).
        reduction (str, optional): ``"none"`` | ``"mean"`` | ``"sum"``.
            Defaults to ``"mean"``.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import TensorDictModule
        >>> from torchrl.modules.models import ACTModel
        >>> from torchrl.objectives import ACTLoss
        >>> model = ACTModel(obs_dim=14, action_dim=7, chunk_size=10)
        >>> actor = TensorDictModule(
        ...     model,
        ...     in_keys=["observation", "action_chunk"],
        ...     out_keys=["action_pred", "mu", "log_var"],
        ... )
        >>> loss_fn = ACTLoss(actor, kl_weight=10.0)
        >>> td = TensorDict(
        ...     {
        ...         "observation": torch.randn(4, 14),
        ...         ("vla_action", "chunk"): torch.randn(4, 10, 7),
        ...     },
        ...     batch_size=[4],
        ... )
        >>> loss_td = loss_fn(td)
        >>> loss_td["loss_act"].backward()

    Chunks that run past the end of a trajectory are padded by
    :class:`~torchrl.envs.transforms.ActionChunkTransform`, which flags the
    padded steps in ``"action_is_pad"``. Set the ``pad_mask`` key to exclude
    them from the reconstruction term:

        >>> loss_fn.set_keys(pad_mask="action_is_pad")
        >>> td["action_is_pad"] = torch.zeros(4, 10, dtype=torch.bool)
        >>> td["action_is_pad"][:, 8:] = True
        >>> loss_fn(td)["loss_act"].backward()
    """

    @dataclass
    class _AcceptedKeys:
        """Configurable tensordict keys for :class:`ACTLoss`.

        Attributes:
            observation (NestedKey): Observation key. Default ``"observation"``.
            action_chunk (NestedKey): Expert action chunk
                ``(..., T, action_dim)``. Default
                ``("vla_action", "chunk")``.
            action_pred (NestedKey): Predicted chunk written by the policy.
                Default ``"action_pred"``.
            mu (NestedKey): CVAE encoder mean. Default ``"mu"``.
            log_var (NestedKey): CVAE encoder log-variance. Default
                ``"log_var"``.
            pad_mask (NestedKey, optional): a boolean entry of shape
                ``(..., T)`` marking padded steps of the action chunk
                (``True`` = padded), e.g. the ``"action_is_pad"`` mask written
                by :class:`~torchrl.envs.transforms.ActionChunkTransform`.
                Padded steps are excluded from the reconstruction term, which
                is averaged over the remaining steps of each chunk (a wholly
                padded chunk contributes ``0``). The KL term is unaffected and
                the mask is not passed to the ``actor_network``. If the entry
                is missing from the input, no masking is applied. Defaults to
                ``None`` (no masking).
        """

        observation: NestedKey = "observation"
        action_chunk: NestedKey = ACTION_CHUNK_KEY
        action_pred: NestedKey = "action_pred"
        mu: NestedKey = "mu"
        log_var: NestedKey = "log_var"
        pad_mask: NestedKey | None = None

    default_keys = _AcceptedKeys

    actor_network: TensorDictModule
    actor_network_params: TensorDictParams | None
    target_actor_network_params: TensorDictParams | None

    def _forward_value_estimator_keys(self, **kwargs) -> None:
        pass

    def __init__(
        self,
        actor_network: TensorDictModule,
        *,
        kl_weight: float = 10.0,
        reduction: str = "mean",
    ) -> None:
        self._in_keys = None
        self._out_keys = None
        super().__init__()
        self.convert_to_functional(actor_network, "actor_network")
        self.kl_weight = kl_weight
        self.reduction = reduction

    @property
    def in_keys(self):
        if self._in_keys is None:
            self._in_keys = [
                self.tensor_keys.observation,
                self.tensor_keys.action_chunk,
            ]
            if self.tensor_keys.pad_mask is not None:
                self._in_keys.append(self.tensor_keys.pad_mask)
        return self._in_keys

    @in_keys.setter
    def in_keys(self, value):
        self._in_keys = value

    def set_keys(self, **kwargs) -> None:
        super().set_keys(**kwargs)
        self._in_keys = None  # invalidate the cached in_keys

    @property
    def out_keys(self):
        if self._out_keys is None:
            self._out_keys = ["loss_act", "loss_reconstruction", "loss_kl"]
        return self._out_keys

    @out_keys.setter
    def out_keys(self, value):
        self._out_keys = value

    def forward(self, tensordict: TensorDictBase) -> TensorDict:
        """Compute the ACT loss.

        Args:
            tensordict (TensorDictBase): Input data containing
                ``"observation"`` and ``("vla_action", "chunk")`` by default.

        Returns:
            TensorDict with keys ``"loss_act"``, ``"loss_reconstruction"``,
            and ``"loss_kl"``.
        """
        action_chunk = tensordict.get(self.tensor_keys.action_chunk)
        td_in = TensorDict(
            {
                "observation": tensordict.get(self.tensor_keys.observation),
                "action_chunk": action_chunk,
            },
            batch_size=tensordict.batch_size,
            device=tensordict.device,
        )
        with self.actor_network_params.to_module(
            self.actor_network, preserve_module_state=False
        ):
            td_out = self.actor_network(td_in)

        action_pred = td_out.get(self.tensor_keys.action_pred)
        mu = td_out.get(self.tensor_keys.mu)
        log_var = td_out.get(self.tensor_keys.log_var)

        # L1 reconstruction — average over chunk and action dimensions first,
        # then apply the batch reduction. Reducing only the trailing two dims
        # keeps multi-dim batch shapes intact so the per-element loss matches
        # ``tensordict.batch_size`` under ``reduction="none"``.
        loss_recon = F.l1_loss(action_pred, action_chunk, reduction="none")
        pad_mask = None
        if self.tensor_keys.pad_mask is not None:
            pad_mask = tensordict.get(self.tensor_keys.pad_mask, default=None)
        if pad_mask is None:
            loss_recon = loss_recon.mean(dim=(-2, -1))
        else:
            valid = self._expand_loss_mask(~pad_mask, loss_recon)
            loss_recon = torch.where(valid, loss_recon, 0.0).sum(dim=(-2, -1))
            loss_recon = loss_recon / valid.sum(dim=(-2, -1)).clamp_min(1)
        if self.reduction == "mean":
            loss_recon = loss_recon.mean()
        elif self.reduction == "sum":
            loss_recon = loss_recon.sum()

        # KL divergence: KL(N(mu, sigma²) || N(0, I))
        kl_per_dim = -0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp())
        kl = kl_per_dim.sum(dim=-1)  # sum over latent dims
        if self.reduction == "mean":
            loss_kl = kl.mean()
        elif self.reduction == "sum":
            loss_kl = kl.sum()
        else:
            loss_kl = kl

        loss_act = loss_recon + self.kl_weight * loss_kl

        return TensorDict(
            {
                "loss_act": loss_act,
                "loss_reconstruction": loss_recon.detach(),
                "loss_kl": loss_kl.detach(),
            },
            batch_size=[],
        )
