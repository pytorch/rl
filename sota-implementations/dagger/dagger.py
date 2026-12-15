# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""DAgger Example.

Trains a policy to lift a cube, or to stack two cubes
(``env.task=Stack env.max_steps=200``), with a Franka Panda arm in robosuite by
imitating a scripted expert with DAgger (Ross et al., 2011).

At each round the policy and the expert share the control of the robot: the
expert drives with probability beta, which decays over the rounds. The expert
labels every visited state with the action it would have taken, the labels are
added to the dataset and the policy is trained on all the data so far.

With ``dagger.beta_end=1.0`` the expert always drives, which is behavior
cloning with the same number of expert labels.

The helper functions are coded in the utils.py associated with this script.

"""
from __future__ import annotations

import hydra
import numpy as np
import torch
from torchrl._utils import get_available_device, logger as torchrl_logger, timeit
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.objectives import BCLoss
from torchrl.record.loggers import generate_exp_name, get_logger
from utils import evaluate, make_actor, make_env, make_expert, make_policy


@hydra.main(config_path="", config_name="config", version_base="1.3")
def main(cfg: DictConfig):  # noqa: F821
    logger = None
    if cfg.logger.backend:
        logger = get_logger(
            logger_type=cfg.logger.backend,
            logger_name="dagger_logging",
            experiment_name=generate_exp_name("DAgger", cfg.logger.exp_name),
            wandb_kwargs={
                "mode": cfg.logger.mode,
                "config": dict(cfg),
                "project": cfg.logger.project_name,
                "group": cfg.logger.group_name,
            },
        )

    torch.manual_seed(cfg.env.seed)
    np.random.seed(cfg.env.seed)
    device = (
        torch.device(cfg.network.device)
        if cfg.network.device
        else get_available_device()
    )

    env = make_env(cfg)
    eval_env = make_env(cfg, seed=cfg.env.seed + 1)
    actor = make_actor(cfg, env, device)
    policy, intervener = make_policy(cfg, actor, env)

    total_frames = cfg.dagger.rounds * cfg.dagger.frames_per_round
    collector = Collector(
        env,
        policy,
        frames_per_batch=cfg.dagger.frames_per_round,
        total_frames=total_frames,
        policy_device=device,
    )
    # every round stays in the buffer: this is the aggregated dataset
    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(total_frames, device=device),
        sampler=SamplerWithoutReplacement(),
        batch_size=cfg.optim.batch_size,
    )
    loss_module = BCLoss(actor, loss_function="l2")
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=cfg.optim.lr)

    # what the learner is measured against
    expert_success = evaluate(
        eval_env, make_expert(cfg), cfg.logger.eval_episodes, cfg.env.max_steps
    )
    torchrl_logger.info(f"expert alone: eval/success={expert_success:.3f}")

    collector_iter = iter(collector)
    for round_num in range(cfg.dagger.rounds):
        timeit.erase()
        beta = intervener.beta.item()
        with timeit("collection"):
            batch = next(collector_iter).reshape(-1)
        # the expert's action is the label; the stored transitions followed the
        # executed action, so only the policy's inputs and the label are kept
        batch.set("action", batch.get(("intervener", "action")))
        replay_buffer.extend(batch.select(*actor.in_keys, "action"))

        updates = 0
        with timeit("training"):
            for _ in range(cfg.optim.epochs_per_round):
                for minibatch in replay_buffer:
                    loss = loss_module(minibatch)["loss_bc"]
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    updates += 1
        seconds = timeit.todict(percall=False)

        intervener.step()
        collector.update_policy_weights_()

        success = evaluate(eval_env, actor, cfg.logger.eval_episodes, cfg.env.max_steps)
        metrics = {
            "train/beta": beta,
            "train/expert_labels": len(replay_buffer),
            "train/takeover_fraction": batch["intervention"].float().mean().item(),
            "train/loss_bc": loss.item(),
            "train/frames_per_second": batch.numel() / seconds["collection"],
            "train/updates_per_second": updates / seconds["training"],
            "eval/success": success,
            "eval/expert_success": expert_success,
        }
        torchrl_logger.info(
            f"round {round_num}: "
            + ", ".join(f"{key}={value:.3f}" for key, value in metrics.items())
        )
        if logger is not None:
            for key, value in metrics.items():
                logger.log_scalar(key, value, step=len(replay_buffer))

    collector.shutdown()
    if not env.is_closed:
        env.close()
    if not eval_env.is_closed:
        eval_env.close()


if __name__ == "__main__":
    main()
