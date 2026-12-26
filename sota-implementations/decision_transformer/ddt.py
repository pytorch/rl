# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Train a decoupled decision transformer on fixed offline windows."""

from __future__ import annotations

import hydra
import torch
from ddt_utils import _update, _valid_windows
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torchrl._utils import logger as torchrl_logger
from torchrl.data import TensorDictReplayBuffer, TensorStorage
from torchrl.modules.models.decision_transformer import _DecoupledDT
from torchrl.objectives.value.functional import reward2go
from utils import make_dt_loss, make_dt_optimizer


@hydra.main(config_path="", config_name="ddt_config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Fit the action head and backbone with the offline DT objective."""
    torch.manual_seed(cfg.env.seed)
    device = torch.device(cfg.optim.device)
    if cfg.windows is None:
        # A fixed synthetic dataset for smoke tests, with undiscounted RTGs.
        shape = (16, cfg.replay_buffer.stacked_frames)
        if not 0 < 2 * shape[1] <= cfg.transformer.n_positions:
            raise ValueError("Expected 0 < 2T <= n_positions")
        obs = torch.randn(*shape, 3, device=device)
        reward = obs[..., :1]
        done = torch.zeros_like(reward, dtype=torch.bool)
        done[:, -1] = True
        data = TensorDict(
            {
                "observation_cat": obs,
                "action_cat": obs[..., :2].tanh(),
                "return_to_go_cat": reward2go(reward, done, gamma=1.0),
                ("collector", "mask"): torch.ones(
                    *shape, 1, dtype=torch.bool, device=device
                ),
                "is_init": torch.zeros(*shape, 1, dtype=torch.bool, device=device),
            },
            shape,
            device=device,
        )
    else:
        data = TensorDict.load_memmap(cfg.windows)
    data = _valid_windows(data)
    normalization = OmegaConf.to_container(cfg.normalization)
    for key, value in normalization.items():
        stat = torch.as_tensor(value, dtype=torch.float32, device=device)
        if stat.ndim and (
            key == "return_scale" or stat.shape != data["observation_cat"].shape[-1:]
        ):
            raise ValueError(f"Invalid shape for {key}")
        if not torch.isfinite(stat).all() or (key != "loc" and (stat <= 0).any()):
            raise ValueError(f"Invalid normalization for {key}")
    buffer = TensorDictReplayBuffer(
        storage=TensorStorage(data, device="auto"),
        batch_size=cfg.replay_buffer.batch_size,
    )
    actor = TensorDictModule(
        _DecoupledDT(
            data["observation_cat"].shape[-1],
            data["action_cat"].shape[-1],
            cfg.transformer,
            device=device,
        ),
        in_keys=[
            "observation_cat",
            "action_cat",
            "return_to_go_cat",
            ("collector", "mask"),
            "is_init",
        ],
        out_keys=["action"],
    )
    loss = make_dt_loss(cfg.loss, actor, device)
    optimizer, scheduler = make_dt_optimizer(cfg.optim, loss, device)
    actor.train()
    updates = 0
    for _ in range(cfg.optim.pretrain_gradient_steps):
        # User-provided memory maps reside on the host.
        batch = buffer.sample().to(device)
        value = _update(batch, loss, optimizer, scheduler, cfg.optim.clip_grad)
        if value is not None:
            updates += 1
            torchrl_logger.info(
                "Update %d, %s %.6f", updates, cfg.loss.loss_function, value
            )
    if cfg.checkpoint:
        torch.save(
            {
                "weights": actor.module.state_dict(),
                "state_dim": data["observation_cat"].size(-1),
                "action_dim": data["action_cat"].size(-1),
                "config": OmegaConf.to_container(cfg.transformer),
                "normalization": normalization,
                "window": data.size(1),
                "updates": updates,
                "scheduler_steps": scheduler.last_epoch,
            },
            cfg.checkpoint,
        )


if __name__ == "__main__":
    main()
