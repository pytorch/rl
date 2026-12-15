# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""PPO with Adversarial Motion Priors on the Isaac Lab humanoid motion tasks."""
from __future__ import annotations

import argparse

import gymnasium as gym
import hydra
import isaaclab_tasks  # noqa: F401
import torch
import tqdm
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config
from omegaconf import DictConfig
from tensordict.nn import AddStateIndependentNormalScale, TensorDictModule
from torchrl._utils import timeit
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer, Unbounded
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import Compose, StepCounter, TransformedEnv, VecNormV2
from torchrl.envs.libs.gym import default_info_dict_reader
from torchrl.envs.libs.isaac_lab import IsaacLabWrapper
from torchrl.envs.transforms import RunningMeanStd
from torchrl.modules import IndependentNormal, MLP, ProbabilisticActor, ValueOperator
from torchrl.objectives import AMPLoss, ClipPPOLoss
from torchrl.objectives.value.advantages import GAE
from torchrl.record.loggers import generate_exp_name, get_logger


def make_env(isaac_env):
    task = isaac_env.unwrapped
    env = IsaacLabWrapper(isaac_env, native_autoreset=True, device=task.device)
    amp_shape = task.amp_observation_space.shape
    env.set_info_dict_reader(
        default_info_dict_reader(
            ["amp_obs"],
            spec=[Unbounded((*env.batch_size, *amp_shape), device=env.device)],
        )
    )
    return TransformedEnv(
        env,
        Compose(
            VecNormV2(in_keys=["observation"], reduce_batch_dims=True, decay=1.0),
            StepCounter(),
        ),
    )


def make_models(cfg, n_obs, n_act, n_amp, device):
    def mlp(in_features, out_features):
        return MLP(
            in_features=in_features,
            out_features=out_features,
            num_cells=cfg.amp.num_cells,
            activation_class=torch.nn.ReLU,
            device=device,
        )

    actor = ProbabilisticActor(
        TensorDictModule(
            torch.nn.Sequential(
                mlp(n_obs, n_act),
                AddStateIndependentNormalScale(
                    n_act, make_param=False, init_value=cfg.amp.log_std, device=device
                ),
            ),
            in_keys=["observation"],
            out_keys=["loc", "scale"],
        ),
        in_keys=["loc", "scale"],
        distribution_class=IndependentNormal,
        return_log_prob=True,
    )
    critic = ValueOperator(mlp(n_obs, 1), in_keys=["observation"])
    discriminator = TensorDictModule(
        mlp(n_amp, 1), in_keys=[("next", "amp_obs")], out_keys=["discriminator_score"]
    )
    return actor, critic, discriminator


@hydra.main(config_path="", config_name="config_isaac", version_base="1.3")
def main(cfg: DictConfig):
    torch.manual_seed(cfg.env.seed)
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args, _ = parser.parse_known_args([])
    env_cfg, _ = resolve_task_config(cfg.env.task, None, overrides=[])
    env_cfg.scene.num_envs = cfg.env.num_envs
    env_cfg.seed = cfg.env.seed
    with launch_simulation(env_cfg, args):
        isaac_env = gym.make(cfg.env.task, cfg=env_cfg)
        sample_motion = isaac_env.unwrapped.collect_reference_motions
        env = make_env(isaac_env)
        device = env.device
        n_amp = env.observation_spec["amp_obs"].shape[-1]
        actor, critic, discriminator = make_models(
            cfg, env_cfg.observation_space, env_cfg.action_space, n_amp, device
        )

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
        with torch.device(device):
            amp_norm = RunningMeanStd((n_amp,))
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
            loss_critic_type="l2",
        )
        amp_loss = AMPLoss(
            discriminator, gradient_penalty=cfg.amp.gradient_penalty, variant="logistic"
        )
        optim = torch.optim.Adam(
            [*ppo_loss.parameters(), *amp_loss.parameters()], lr=cfg.optim.lr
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
            policy_amp = data["next", "amp_obs"]
            amp_valid = ~policy_amp.isnan().any(-1)
            amp_norm.update(
                torch.cat([policy_amp[amp_valid], sample_motion(data.numel())])
            )
            data["next", "amp_obs"] = amp_norm.normalize(policy_amp)
            with timeit("style_reward"):
                style_reward = torch.zeros_like(task_reward)
                if amp_valid.any():
                    valid_amp = data.select(("next", "amp_obs"))[amp_valid]
                    style_reward[amp_valid] = amp_loss.style_reward(valid_amp)[
                        "style_reward"
                    ]
            data["next", "reward"] = (
                cfg.amp.task_reward_weight * task_reward
                + cfg.amp.style_reward_weight * style_reward
            )
            discriminator_loss = None
            with timeit("update"):
                for _ in range(cfg.loss.ppo_epochs):
                    with torch.no_grad():
                        advantage(data)
                    data_buffer.extend(data.reshape(-1))
                    for batch in data_buffer:
                        losses = ppo_loss(batch)
                        amp_valid = ~batch["next", "amp_obs"].isnan().any(-1)
                        amp_batch = batch[amp_valid]
                        n_valid = amp_batch.batch_size[0]
                        if n_valid > 0:
                            amp_batch["expert", "next", "amp_obs"] = amp_norm.normalize(
                                sample_motion(n_valid)
                            )
                            amp_losses = amp_loss(amp_batch)
                            losses.update(amp_losses)
                            discriminator_loss = amp_losses[
                                "loss_discriminator"
                            ].detach()
                        sum(
                            v for k, v in losses.items() if k.startswith("loss_")
                        ).backward()
                        optim.step()
                        optim.zero_grad(set_to_none=True)

            done = data["next", "done"].squeeze(-1)
            metrics = {"train/style_reward": style_reward.mean()}
            if discriminator_loss is not None:
                metrics["train/loss_discriminator"] = discriminator_loss
            if done.any():
                metrics["train/episode_length"] = (
                    data["step_count"][done].float().mean() + 1
                )
            if logger is not None:
                for key, value in {**metrics, **timeit.todict()}.items():
                    logger.log_scalar(key, value, frames)
        pbar.close()
        collector.shutdown()
        env.close()


if __name__ == "__main__":
    main()
