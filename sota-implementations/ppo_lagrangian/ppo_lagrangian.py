# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""PPO-Lagrangian on Safety-Gymnasium.

Trains a policy that maximizes the return while keeping the expected episode
cost under ``loss.cost_limit``, following Ray, Achiam and Amodei (2019),
"Benchmarking Safe Exploration in Deep Reinforcement Learning".
"""
from __future__ import annotations

import hydra
import torch
import tqdm
from omegaconf import DictConfig
from tensordict import TensorDict
from tensordict.nn import AddStateIndependentNormalScale, TensorDictModule

from torchrl._utils import get_available_device, logger as torchrl_logger, timeit
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import (
    ClipTransform,
    Compose,
    DoubleToFloat,
    RewardSum,
    StepCounter,
    TransformedEnv,
    VecNorm,
)
from torchrl.envs.libs.safety_gymnasium import SafetyGymnasiumEnv
from torchrl.modules import MLP, ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import group_optimizers, PPOLagrangianLoss
from torchrl.objectives.value.advantages import GAE
from torchrl.record.loggers import generate_exp_name, get_logger


def make_env(env_name: str, device: torch.device) -> TransformedEnv:
    """Build a Safety-Gymnasium env that normalizes observations and tracks the episode reward and cost."""
    env = SafetyGymnasiumEnv(env_name, device=device, cost_trailing_dim=True)
    return TransformedEnv(
        env,
        Compose(
            DoubleToFloat(in_keys=["observation", "cost"]),
            VecNorm(in_keys=["observation"], decay=0.99999, eps=1e-2),
            ClipTransform(in_keys=["observation"], low=-10, high=10),
            RewardSum(
                in_keys=["reward", "cost"], out_keys=["episode_reward", "episode_cost"]
            ),
            StepCounter(),
        ),
    )


def make_models(
    env: TransformedEnv, num_cells: list[int], device: torch.device
) -> tuple[ProbabilisticActor, ValueOperator, ValueOperator]:
    """Build the Gaussian policy, the reward critic and the cost critic."""
    observation_dim = env.observation_spec["observation"].shape[-1]
    action_spec = env.action_spec_unbatched
    policy_mlp = torch.nn.Sequential(
        MLP(
            in_features=observation_dim,
            out_features=action_spec.shape[-1],
            num_cells=num_cells,
            activation_class=torch.nn.Tanh,
            device=device,
        ),
        AddStateIndependentNormalScale(
            action_spec.shape[-1], scale_lb=1e-8, device=device
        ),
    )
    actor = ProbabilisticActor(
        TensorDictModule(
            policy_mlp, in_keys=["observation"], out_keys=["loc", "scale"]
        ),
        in_keys=["loc", "scale"],
        spec=env.full_action_spec_unbatched,
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": action_spec.space.low,
            "high": action_spec.space.high,
            "tanh_loc": False,
        },
        return_log_prob=True,
    )
    critics = []
    for value_key in ("state_value", "cost_value"):
        value_mlp = MLP(
            in_features=observation_dim,
            out_features=1,
            num_cells=num_cells,
            activation_class=torch.nn.Tanh,
            device=device,
        )
        critics.append(
            ValueOperator(value_mlp, in_keys=["observation"], out_keys=[value_key])
        )
    critic, cost_critic = critics
    return actor, critic, cost_critic


@hydra.main(config_path="", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    """Train PPO-Lagrangian and log the episode reward, the episode cost and the multiplier."""
    torch.manual_seed(cfg.seed)
    device = (
        torch.device(cfg.optim.device) if cfg.optim.device else get_available_device()
    )

    train_env = make_env(cfg.env.env_name, device)
    train_env.set_seed(cfg.seed)
    actor, critic, cost_critic = make_models(
        train_env, list(cfg.network.num_cells), device
    )
    collector = Collector(
        create_env_fn=train_env,
        policy=actor,
        frames_per_batch=cfg.collector.frames_per_batch,
        total_frames=cfg.collector.total_frames,
        device=device,
    )
    data_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(cfg.collector.frames_per_batch, device=device),
        sampler=SamplerWithoutReplacement(drop_last=True),
        batch_size=cfg.loss.mini_batch_size,
    )

    reward_gae = GAE(
        gamma=cfg.loss.gamma, lmbda=cfg.loss.gae_lambda, value_network=critic
    )
    cost_gae = GAE(
        gamma=cfg.loss.gamma, lmbda=cfg.loss.gae_lambda, value_network=cost_critic
    )
    cost_gae.set_keys(
        reward="cost",
        value="cost_value",
        advantage="cost_advantage",
        value_target="cost_value_target",
    )
    loss_module = PPOLagrangianLoss(
        actor,
        critic,
        cost_critic,
        cost_limit=cfg.loss.cost_limit,
        lagrange_multiplier_init=cfg.loss.lagrange_multiplier_init,
        lagrange_multiplier_lr=cfg.loss.lagrange_multiplier_lr,
        clip_epsilon=cfg.loss.clip_epsilon,
        entropy_coeff=cfg.loss.entropy_coeff,
        critic_coeff=cfg.loss.critic_coeff,
        loss_critic_type=cfg.loss.loss_critic_type,
        normalize_advantage=True,
    )
    optim = group_optimizers(
        torch.optim.Adam(actor.parameters(), lr=cfg.optim.lr, eps=1e-5),
        torch.optim.Adam(
            [*critic.parameters(), *cost_critic.parameters()],
            lr=cfg.optim.lr,
            eps=1e-5,
        ),
    )

    logger = None
    if cfg.logger.backend:
        logger = get_logger(
            cfg.logger.backend,
            logger_name="ppo_lagrangian",
            experiment_name=generate_exp_name("PPOLag", cfg.env.env_name),
            wandb_kwargs={
                "mode": cfg.logger.mode,
                "config": dict(cfg),
                "project": cfg.logger.project_name,
                "group": cfg.logger.group_name,
            },
        )

    num_mini_batches = cfg.collector.frames_per_batch // cfg.loss.mini_batch_size
    collected_frames = 0
    progress_bar = tqdm.tqdm(total=cfg.collector.total_frames)
    for data in collector:
        frames_in_batch = data.numel()
        collected_frames += frames_in_batch
        progress_bar.update(frames_in_batch)
        metrics = {}

        done = data["next", "done"]
        episode_cost = data["next", "episode_cost"][done]
        if episode_cost.numel():
            metrics["episode_reward"] = data["next", "episode_reward"][done].mean()
            metrics["episode_cost"] = episode_cost.mean()
        metrics["lagrange_multiplier"] = loss_module.update_lagrange_multiplier(
            episode_cost
        )

        losses = TensorDict(batch_size=[cfg.loss.ppo_epochs, num_mini_batches])
        with timeit("training"):
            for epoch in range(cfg.loss.ppo_epochs):
                with torch.no_grad():
                    data = cost_gae(reward_gae(data))
                data_buffer.extend(data.reshape(-1))
                for minibatch_index, minibatch in enumerate(data_buffer):
                    loss = loss_module(minibatch)
                    total_loss = (
                        loss["loss_objective"]
                        + loss["loss_entropy"]
                        + loss["loss_critic"]
                        + loss["loss_cost_critic"]
                    )
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        loss_module.parameters(), cfg.optim.max_grad_norm
                    )
                    optim.step()
                    optim.zero_grad(set_to_none=True)
                    losses[epoch, minibatch_index] = loss.select(
                        "loss_objective", "loss_critic", "loss_cost_critic"
                    ).detach()
        metrics.update(losses.apply(torch.mean, batch_size=[]).to_dict())

        if logger is not None:
            logger.log_metrics(metrics, collected_frames)
        torchrl_logger.info(
            "frames %d: %s",
            collected_frames,
            ", ".join(f"{name}={float(value):.3f}" for name, value in metrics.items()),
        )
        collector.update_policy_weights_()

    collector.shutdown()
    train_env.close()


if __name__ == "__main__":
    main()
