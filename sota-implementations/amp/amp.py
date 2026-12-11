# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""PPO with Adversarial Motion Priors, imitating state-only expert transitions."""
from __future__ import annotations

import hydra
import torch
import tqdm
from omegaconf import DictConfig
from tensordict.nn import AddStateIndependentNormalScale, TensorDictModule
from torchrl._utils import get_available_device, timeit
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.data.datasets.d4rl import D4RLExperienceReplay
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import (
    Compose,
    DoubleToFloat,
    ExplorationType,
    ObservationNorm,
    RewardSum,
    set_exploration_type,
    set_gym_backend,
    TransformedEnv,
)
from torchrl.envs.libs.gym import GymEnv
from torchrl.modules import MLP, ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import AMPLoss, ClipPPOLoss
from torchrl.objectives.value.advantages import GAE
from torchrl.record.loggers import generate_exp_name, get_logger


def make_env(cfg, loc, scale, device):
    return TransformedEnv(
        GymEnv(cfg.env.env_name, device=device),
        Compose(
            DoubleToFloat(in_keys=["observation"]),
            ObservationNorm(loc, scale, in_keys=["observation"], standard_normal=True),
            RewardSum(),
        ),
    )


def make_models(env, cfg, device):
    n_obs = env.observation_spec["observation"].shape[-1]
    action_spec = env.action_spec_unbatched
    actor = ProbabilisticActor(
        TensorDictModule(
            torch.nn.Sequential(
                MLP(
                    in_features=n_obs,
                    out_features=action_spec.shape[-1],
                    num_cells=[64, 64],
                    activation_class=torch.nn.Tanh,
                    device=device,
                ),
                AddStateIndependentNormalScale(action_spec.shape[-1], device=device),
            ),
            in_keys=["observation"],
            out_keys=["loc", "scale"],
        ),
        in_keys=["loc", "scale"],
        spec=action_spec,
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": action_spec.space.low,
            "high": action_spec.space.high,
            "tanh_loc": False,
        },
        return_log_prob=True,
    )
    critic = ValueOperator(
        MLP(
            in_features=n_obs,
            out_features=1,
            num_cells=[64, 64],
            activation_class=torch.nn.Tanh,
            device=device,
        ),
        in_keys=["observation"],
    )
    discriminator = TensorDictModule(
        MLP(
            in_features=2 * n_obs,
            out_features=1,
            num_cells=[cfg.amp.hidden_dim] * 2,
            device=device,
        ),
        in_keys=["observation", ("next", "observation")],
        out_keys=["discriminator_score"],
    )
    return actor, critic, discriminator


@hydra.main(config_path="", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    set_gym_backend(cfg.env.backend).set()
    torch.manual_seed(cfg.env.seed)
    device = torch.device(cfg.device) if cfg.device else get_available_device()

    expert_buffer = D4RLExperienceReplay(
        cfg.replay_buffer.dataset,
        split_trajs=False,
        batch_size=cfg.loss.mini_batch_size,
        direct_download=True,
    )
    observation = expert_buffer[:]["observation"]
    loc, scale = observation.mean(0), observation.std(0).clamp_min(1e-2)
    expert_buffer.append_transform(
        ObservationNorm(
            loc,
            scale,
            in_keys=["observation", ("next", "observation")],
            standard_normal=True,
        )
    )
    loc, scale = loc.to(device), scale.to(device)
    env = make_env(cfg, loc, scale, device)
    test_env = make_env(cfg, loc, scale, device).eval()
    actor, critic, discriminator = make_models(env, cfg, device)

    collector = Collector(
        env,
        actor,
        frames_per_batch=cfg.collector.frames_per_batch,
        total_frames=cfg.collector.total_frames,
        device=device,
    )
    data_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(cfg.collector.frames_per_batch, device=device),
        sampler=SamplerWithoutReplacement(),
        batch_size=cfg.loss.mini_batch_size,
    )
    advantage = GAE(
        gamma=cfg.loss.gamma,
        lmbda=cfg.loss.gae_lambda,
        value_network=critic,
        average_gae=False,
        device=device,
    )
    ppo_loss = ClipPPOLoss(
        actor,
        critic,
        clip_epsilon=cfg.loss.clip_epsilon,
        entropy_coeff=cfg.loss.entropy_coeff,
        critic_coeff=cfg.loss.critic_coeff,
        normalize_advantage=True,
    )
    amp_loss = AMPLoss(discriminator, gradient_penalty=cfg.amp.gradient_penalty)
    optim = torch.optim.Adam(
        [*ppo_loss.parameters(), *amp_loss.parameters()], lr=cfg.optim.lr, eps=1e-5
    )

    logger = None
    if cfg.logger.backend:
        logger = get_logger(
            cfg.logger.backend,
            logger_name="amp_logging",
            experiment_name=generate_exp_name("AMP", cfg.logger.exp_name),
            wandb_kwargs={
                "mode": cfg.logger.mode,
                "config": dict(cfg),
                "project": cfg.logger.project_name,
                "group": cfg.logger.group_name,
            },
        )

    frames = 0
    pbar = tqdm.tqdm(total=cfg.collector.total_frames)
    for data in collector:
        frames += data.numel()
        pbar.update(data.numel())
        task_reward = data["next", "reward"]
        with timeit("style_reward"):
            amp_loss.style_reward(data)
        data["next", "reward"] = (
            cfg.amp.task_reward_weight * task_reward
            + cfg.amp.style_reward_weight * data["style_reward"]
        )
        with timeit("update"):
            for _ in range(cfg.loss.ppo_epochs):
                with torch.no_grad():
                    advantage(data)
                data_buffer.extend(data.reshape(-1))
                for batch in data_buffer:
                    batch["expert"] = expert_buffer.sample().to(device)
                    losses = ppo_loss(batch).update(amp_loss(batch))
                    losses.sum(reduce=True).backward()
                    optim.step()
                    optim.zero_grad(set_to_none=True)

        metrics = {
            "train/style_reward": data["style_reward"].mean(),
            "train/loss_discriminator": losses["loss_discriminator"].detach(),
        }
        done = data["next", "done"]
        if done.any():
            metrics["train/reward"] = data["next", "episode_reward"][done].mean()
        if (
            frames // cfg.logger.test_interval
            > (frames - data.numel()) // cfg.logger.test_interval
        ):
            with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
                metrics["eval/reward"] = torch.stack(
                    [
                        test_env.rollout(10_000, actor)["next", "episode_reward"][-1]
                        for _ in range(cfg.logger.num_test_episodes)
                    ]
                ).mean()
        if logger is not None:
            for key, value in {**metrics, **timeit.todict()}.items():
                logger.log_scalar(key, value, frames)
    pbar.close()
    collector.shutdown()


if __name__ == "__main__":
    main()
