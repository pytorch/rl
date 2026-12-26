# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import dataclasses
import importlib
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from tensordict import TensorDict
from torchrl.modules.tensordict_module.rnn import (
    _inv_pad_for_reset,
    _split_and_pad_for_reset,
)

_has_transformers = importlib.util.find_spec("transformers") is not None


class DecisionTransformer(nn.Module):
    """Online Decision Transformer.

    Desdescribed in https://arxiv.org/abs/2202.05607 .

    The transformer utilizes a default config to create the GPT2 model if the user does not provide a specific config.
    default_config = {
    ... "n_embd": 256,
    ... "n_layer": 4,
    ... "n_head": 4,
    ... "n_inner": 1024,
    ... "activation": "relu",
    ... "n_positions": 1024,
    ... "resid_pdrop": 0.1,
    ... "attn_pdrop": 0.1,
    }

    Args:
        state_dim (int): dimension of the state space
        action_dim (int): dimension of the action space
        config (:obj:`~.DTConfig` or dict, optional): transformer architecture configuration,
            used to create the GPT2Config from transformers.
            Defaults to ``default_config``.


    Example:
        >>> config = DecisionTransformer.default_config()
        >>> config.n_embd = 128
        >>> print(config)
        DTConfig(n_embd: 128, n_layer: 4, n_head: 4, n_inner: 1024, activation: relu, n_positions: 1024, resid_pdrop: 0.1, attn_pdrop: 0.1)
        >>> # alternatively
        >>> config = DecisionTransformer.DTConfig(n_embd=128)
        >>> model = DecisionTransformer(state_dim=4, action_dim=2, config=config)
        >>> batch_size = [3, 32]
        >>> length = 10
        >>> observation = torch.randn(*batch_size, length, 4)
        >>> action = torch.randn(*batch_size, length, 2)
        >>> return_to_go = torch.randn(*batch_size, length, 1)
        >>> output = model(observation, action, return_to_go)
        >>> output.shape
        torch.Size([3, 32, 10, 128])

    """

    @dataclass
    class DTConfig:
        """Default configuration for DecisionTransformer."""

        n_embd: Any = 256
        n_layer: Any = 4
        n_head: Any = 4
        n_inner: Any = 1024
        activation: Any = "relu"
        n_positions: Any = 1024
        resid_pdrop: Any = 0.1
        attn_pdrop: Any = 0.1

        def __repr__(self):
            fields = []
            for f in dataclasses.fields(self):
                value = getattr(self, f.name)
                fields.append(f"{f.name}: {value}")
            fields = ", ".join(fields)
            return f"{self.__class__.__name__}({fields})"

    @classmethod
    def default_config(cls):
        return cls.DTConfig()

    def __init__(
        self,
        state_dim,
        action_dim,
        config: dict | DTConfig = None,
        device: torch.device | None = None,
    ):

        if not _has_transformers:
            raise ImportError(
                "transformers is not installed. Please install it with `pip install transformers`."
            )
        import transformers
        from transformers.models.gpt2.modeling_gpt2 import GPT2Model

        if config is None:
            config = self.default_config()
        if isinstance(config, self.DTConfig):
            config = dataclasses.asdict(config)
        if not isinstance(config, dict):
            try:
                config = dict(config)
            except Exception as err:
                raise TypeError(
                    f"Config of type {type(config)} is not supported."
                ) from err

        super().__init__()

        with torch.device(device) if device is not None else nullcontext():
            gpt_config = transformers.GPT2Config(
                n_embd=config["n_embd"],
                n_layer=config["n_layer"],
                n_head=config["n_head"],
                n_inner=config["n_inner"],
                activation_function=config["activation"],
                n_positions=config["n_positions"],
                resid_pdrop=config["resid_pdrop"],
                attn_pdrop=config["attn_pdrop"],
                vocab_size=1,
            )
            self.state_dim = state_dim
            self.action_dim = action_dim
            self.hidden_size = config["n_embd"]

            self.transformer = GPT2Model(config=gpt_config)

            self.embed_return = torch.nn.Linear(1, self.hidden_size)
            self.embed_state = torch.nn.Linear(self.state_dim, self.hidden_size)
            self.embed_action = torch.nn.Linear(self.action_dim, self.hidden_size)

            self.embed_ln = nn.LayerNorm(self.hidden_size)

    def forward(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        return_to_go: torch.Tensor,
    ):
        batch_size, seq_length = observation.shape[:-2], observation.shape[-2]
        batch_size_orig = batch_size
        if len(batch_size) != 1:
            # TODO: vmap over transformer once this is possible
            observation = observation.view(-1, *observation.shape[-2:])
            action = action.view(-1, *action.shape[-2:])
            return_to_go = return_to_go.view(-1, *return_to_go.shape[-2:])
            batch_size = torch.Size([batch_size.numel()])

        # embed each modality with a different head
        state_embeddings = self.embed_state(observation)
        action_embeddings = self.embed_action(action)
        returns_embeddings = self.embed_return(return_to_go)

        # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        # which works nice in an autoregressive sense since states predict actions
        stacked_inputs = torch.stack(
            (returns_embeddings, state_embeddings, action_embeddings), dim=-2
        ).reshape(*batch_size, 3 * seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
        )
        x = transformer_outputs["last_hidden_state"]

        # reshape x so that the second dimension corresponds to the original
        # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
        x = x.reshape(*batch_size, seq_length, 3, self.hidden_size).transpose(-3, -2)
        if batch_size_orig is batch_size:
            return x[..., 1, :, :]  # only state tokens
        return x[..., 1, :, :].reshape(*batch_size_orig, *x.shape[-2:])


class _DecoupledDT(DecisionTransformer):
    """Continuous action prediction from observation tokens and local RTGs.

    Wang et al., Decoupling Return-to-Go for Efficient Decision Transformer
    (https://arxiv.org/abs/2601.15953v1), Fig. 3 and Eq. 5. Positions count
    valid tokens within each episode of the sampled window.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: dict | DecisionTransformer.DTConfig,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(state_dim, action_dim, config, device)
        # Replace the DT return embedding with the head's affine parameters.
        self.embed_return = nn.Linear(1, 2 * self.hidden_size, device=device)
        # adaLN-Zero starts with identity modulation (Section 6.0.3).
        nn.init.zeros_(self.embed_return.weight)
        nn.init.zeros_(self.embed_return.bias)
        self.norm = nn.LayerNorm(self.hidden_size, eps=1e-6, elementwise_affine=False)
        self.output = nn.Linear(self.hidden_size, action_dim, device=device)

    def forward(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        return_to_go: torch.Tensor,
        valid: torch.Tensor,
        is_init: torch.Tensor,
    ) -> torch.Tensor:
        """Predict actions for [..., time, features] inputs and boolean step flags."""
        shape = observation.shape[:-1]
        length = shape[-1]
        capacity = self.transformer.config.n_positions
        if not length or 2 * length > capacity:
            raise ValueError(
                f"Window length {length} requires 2T={2*length} tokens with n_positions={capacity}. Use a positive window of at most {capacity//2} steps."
            )
        if action.shape != (*shape, self.action_dim) or return_to_go.shape != (
            *shape,
            1,
        ):
            raise ValueError("Expected aligned actions and scalar returns per step")
        for flag in (valid, is_init):
            if flag.dtype != torch.bool or flag.shape not in (shape, (*shape, 1)):
                raise ValueError("Expected boolean flags with one value per step")
        valid = valid.reshape(-1, length)
        starts = is_init.reshape_as(valid) & valid
        keep = valid.reshape(*shape, 1)
        states = self.embed_state(observation.masked_fill(~keep, 0))
        actions = self.embed_action(action.masked_fill(~keep, 0))
        # Separate episodes before GPT2 so a 2-D key mask suffices even on
        # versions that flatten 4-D attention masks. Preserve pair alignment.
        windows = TensorDict(
            {
                "tokens": torch.stack((states, actions), -2).reshape(
                    -1, length, 2, self.hidden_size
                ),
                "is_init": starts.unsqueeze(-1),
                "valid": valid,
            },
            batch_size=valid.shape,
        )
        packed, splits, original = _split_and_pad_for_reset(
            windows, ["tokens", "valid"]
        )
        if packed is None:
            packed = windows
        keys = packed["valid"].repeat_interleave(2, -1)
        positions = (keys.long().cumsum(-1) - 1).clamp_min(0)
        hidden = self.transformer(
            inputs_embeds=self.embed_ln(packed["tokens"].flatten(1, 2)),
            position_ids=positions,
            attention_mask=keys,
            use_cache=False,
        ).last_hidden_state[:, ::2]
        if splits is not None:
            hidden = _inv_pad_for_reset(
                TensorDict({"hidden": hidden}, packed.shape), splits, original
            )["hidden"]
        # o_t precedes a_t. Only this final pointwise operation sees RTG.
        features = self.norm(hidden).reshape(*shape, self.hidden_size)
        scale, shift = self.embed_return(return_to_go.masked_fill(~keep, 0)).chunk(
            2, -1
        )
        return self.output(features * (1 + scale) + shift).tanh().masked_fill(~keep, 0)
