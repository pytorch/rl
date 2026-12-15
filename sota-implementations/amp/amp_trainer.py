# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""PPO with Adversarial Motion Priors on the PPOTrainer, imitating state-only expert transitions."""
from __future__ import annotations

import hydra
import torch
from amp import make_env, make_expert, make_models
from omegaconf import DictConfig
from tensordict import TensorDictBase
from torchrl._utils import get_available_device
from torchrl.collectors import Collector, Evaluator
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import set_gym_backend
from torchrl.objectives import AMPLoss, ClipPPOLoss
from torchrl.objectives.value.advantages import GAE
from torchrl.record.loggers import generate_exp_name, get_logger
from torchrl.trainers.algorithms import PPOTrainer


class ClipPPOAMPLoss(ClipPPOLoss):
    def __init__(self, actor, critic, amp_loss: AMPLoss, **kwargs):
        super().__init__(actor, critic, **kwargs)
        self.amp_loss = amp_loss

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return super().forward(tensordict).update(self.amp_loss(tensordict))


@hydra.main(config_path="", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    set_gym_backend(cfg.env.backend).set()
    torch.manual_seed(cfg.env.seed)
    device = torch.device(cfg.device) if cfg.device else get_available_device()

    expert_buffer, loc, scale = make_expert(cfg, device)
    env = make_env(cfg, loc, scale, device)
    env.set_seed(cfg.env.seed)
    test_env = make_env(cfg, loc, scale, device).eval()
    test_env.set_seed(cfg.env.seed + 1)
    actor, critic, discriminator = make_models(env, cfg, device)

    amp_loss = AMPLoss(discriminator, gradient_penalty=cfg.amp.gradient_penalty)
    loss = ClipPPOAMPLoss(
        actor,
        critic,
        amp_loss,
        clip_epsilon=cfg.loss.clip_epsilon,
        entropy_coeff=cfg.loss.entropy_coeff,
        critic_coeff=cfg.loss.critic_coeff,
        normalize_advantage=True,
    )
    logger = None
    if cfg.logger.backend:
        logger = get_logger(
            cfg.logger.backend,
            logger_name="amp_logging",
            experiment_name=generate_exp_name("AMPTrainer", cfg.logger.exp_name),
            wandb_kwargs={
                "mode": cfg.logger.mode,
                "config": dict(cfg),
                "project": cfg.logger.project_name,
                "group": cfg.logger.group_name,
            },
        )

    trainer = PPOTrainer(
        collector=Collector(
            env,
            actor,
            frames_per_batch=cfg.collector.frames_per_batch,
            total_frames=cfg.collector.total_frames,
            device=device,
        ),
        total_frames=cfg.collector.total_frames,
        frame_skip=1,
        optim_steps_per_batch=None,
        loss_module=loss,
        optimizer=torch.optim.Adam(loss.parameters(), lr=cfg.optim.lr, eps=1e-5),
        logger=logger,
        num_epochs=cfg.loss.ppo_epochs,
        replay_buffer=TensorDictReplayBuffer(
            storage=LazyTensorStorage(cfg.collector.frames_per_batch, device=device),
            sampler=SamplerWithoutReplacement(),
            batch_size=cfg.loss.mini_batch_size,
        ),
        gae=GAE(
            gamma=cfg.loss.gamma,
            lmbda=cfg.loss.gae_lambda,
            value_network=critic,
            device=device,
        ),
    )

    def amp_reward(batch: TensorDictBase) -> TensorDictBase:
        amp_loss.style_reward(batch)
        batch["next", "reward"] = (
            cfg.amp.task_reward_weight * batch["next", "reward"]
            + cfg.amp.style_reward_weight * batch["style_reward"]
        )
        return batch

    def add_expert(batch: TensorDictBase) -> TensorDictBase:
        return batch.set("expert", expert_buffer.sample(batch_size=batch.numel()))

    evaluator = Evaluator(
        test_env, actor, num_trajectories=cfg.logger.num_test_episodes
    )

    def evaluate(batch: TensorDictBase) -> None:
        frames = trainer.collected_frames
        if frames % cfg.logger.test_interval < batch.numel():
            metrics = evaluator.evaluate(step=frames)
            if logger is not None:
                logger.log_metrics(metrics, step=frames)

    trainer.register_op("batch_process", amp_reward)
    trainer.register_op("process_optim_batch", add_expert)
    trainer.register_op("post_steps_log", evaluate)
    trainer.register_op("shutdown", evaluator.shutdown)
    trainer.train()


if __name__ == "__main__":
    main()
