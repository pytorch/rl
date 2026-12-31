# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Train a Lift policy with demonstrations, scripted takeovers and a success reward."""
from __future__ import annotations

import hashlib
import pathlib

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from reward_review import register_reward_review
from torchrl._utils import get_available_device, logger as torchrl_logger
from torchrl.checkpoint import Checkpoint, resolve_checkpoint_path
from torchrl.record.loggers import generate_exp_name, get_logger
from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer
from torchrl.trainers.algorithms.sac import SACOptimizationStepper
from torchrl.trainers.reward_feedback import LabelProvenance
from utils import (
    _confirmation,
    _export_actor,
    evaluate,
    make_collector,
    make_demos,
    make_env,
    make_loss,
    make_optimizers,
    make_policy,
    make_replay_buffer,
    make_sac_agent,
)

torch.set_float32_matmul_precision("high")

ORACLE_KEY = ("next", "success")


def with_success_prob(batch):
    """Gives simulator-rewarded batches the success probability classifier batches carry."""
    if ("next", "success_prob") not in batch.keys(True):
        batch.set(("next", "success_prob"), batch.get(ORACLE_KEY).float())
    return batch


def without_oracle(batch):
    """Drops the simulator's success flag before anything is stored."""
    return batch.exclude(ORACLE_KEY)


@hydra.main(version_base="1.3", config_path="", config_name="config")
def main(cfg: DictConfig):
    checkpoint_path = cfg.checkpoint.path
    if cfg.checkpoint.resume:
        if not checkpoint_path:
            raise ValueError("checkpoint.resume requires checkpoint.path to be set.")
        if not pathlib.Path(checkpoint_path).expanduser().exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    device = (
        torch.device(cfg.network.device)
        if cfg.network.device
        else get_available_device()
    )
    replay_device = torch.device(cfg.replay.device) if cfg.replay.device else device
    torch.manual_seed(cfg.env.seed)
    np.random.seed(cfg.env.seed)

    confirmation = _confirmation(cfg)
    refits = cfg.reward_model.refit_every > 0
    if cfg.reward_model.get("validation_path") and not refits:
        raise ValueError("reward_model.validation_path requires periodic refits.")
    reward_identity = cfg.reward.source
    classifier = None
    if cfg.reward.source == "classifier":
        with open(cfg.reward.classifier_path, "rb") as file:
            if checkpoint_path and not refits:
                digest = hashlib.sha256()
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(block)
                reward_identity = digest.hexdigest()
                file.seek(0)
            classifier = torch.load(file, weights_only=False)
        classifier.eval()
        if classifier.in_key == "pixels":
            classifier.to(device)
    elif cfg.reward.source != "oracle":
        raise ValueError(f"Unknown reward source {cfg.reward.source!r}.")
    if confirmation is not None or cfg.demos.get("trust_success", False):
        reward_identity = [
            reward_identity,
            cfg.reward.confirmation_steps,
            cfg.reward.verify_lift,
            cfg.demos.trust_success,
        ]
        if cfg.reward.get("terminal_only", False):
            reward_identity.append(cfg.env.max_steps)
    if cfg.checkpoint.resume:
        saved_identity = Checkpoint.read_component(
            resolve_checkpoint_path(checkpoint_path), "reward_identity", default=None
        )
        if saved_identity is None:
            torchrl_logger.warning(
                "This checkpoint predates reward identity tracking. "
                "Use the original reward source and classifier file to resume."
            )
        elif saved_identity != reward_identity:
            raise ValueError(
                "The reward source or classifier file differs from the checkpoint. "
                "Restore the original classifier, confirmation settings and demo trust policy."
            )
    asks = cfg.feedback.query_rule != "none"
    if (asks or refits) and classifier is None:
        raise ValueError("Questions and refits need reward.source=classifier.")
    if refits and cfg.collector.async_collection:
        raise ValueError(
            "A refit classifier is not sent to the collector's process; "
            "use collector.async_collection=false with reward_model.refit_every."
        )
    if asks and not cfg.replay.store_oracle:
        raise ValueError(
            "The OracleAnswerer reads the stored success flag; "
            "set replay.store_oracle=true or use another answerer."
        )

    eval_env = make_env(cfg, terminate_on_success=False, seed=cfg.env.seed + 1)
    actor, qvalue = make_sac_agent(cfg, eval_env, device)
    loss, target_updater = make_loss(cfg, actor, qvalue)
    stepper = SACOptimizationStepper(
        *make_optimizers(cfg, loss),
        actor_update_interval=cfg.optim.cta_ratio,
        compile={"mode": cfg.compile.mode} if cfg.compile.compile else False,
    )

    provenance = LabelProvenance()
    demos = make_demos(cfg, classifier=classifier, env=eval_env)
    replay = make_replay_buffer(cfg, device=replay_device)
    stored_demos = demos if cfg.replay.store_oracle else without_oracle(demos)
    replay[0].extend(stored_demos.to(replay_device))

    policy = make_policy(actor, cfg)
    collector = make_collector(cfg, policy, device, classifier=classifier)
    logger = None
    if cfg.logger.backend:
        kwargs = {}
        if cfg.logger.backend == "wandb":
            kwargs["wandb_kwargs"] = {
                "project": cfg.logger.project,
                "group": cfg.logger.group,
                "id": cfg.logger.run_id,
                "resume": "allow",
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
        logger = get_logger(
            cfg.logger.backend,
            logger_name=cfg.logger.log_dir,
            experiment_name=generate_exp_name("HIL-SERL", cfg.logger.exp_name),
            **kwargs,
        )

    checkpoint = Checkpoint() if checkpoint_path else None
    trainer = OfflineToOnlineTrainer(
        collector=collector,
        total_frames=cfg.collector.total_frames,
        optim_steps_per_batch=cfg.collector.frames_per_batch * cfg.optim.utd_ratio,
        loss_module=loss,
        replay_buffer=replay,
        offline_copy_key="intervention",
        optimization_stepper=stepper,
        collector_policy=policy,
        target_net_updater=target_updater,
        device=device,
        logger=logger,
        log_interval=cfg.logger.log_interval,
        progress_bar=cfg.logger.progress_bar,
        checkpoint=checkpoint,
        save_trainer_file=checkpoint_path,
        save_trainer_interval=cfg.checkpoint.interval,
        log_timings=True,
        enable_logging=False,
    )
    trainer.register_op("batch_process", with_success_prob)
    if not cfg.replay.store_oracle:
        trainer.register_op("batch_process", without_oracle)
    trainer.register_op("batch_process", provenance)

    register_reward_review(trainer, cfg, classifier, demos, provenance)

    def evaluation(batch):
        frames = cfg.collector.frames_per_batch
        if trainer.collected_frames % cfg.logger.eval_every >= frames:
            return None
        result = evaluate(
            eval_env,
            actor,
            cfg.logger.eval_episodes,
            cfg.env.max_steps,
            classifier=classifier,
            confirmation=confirmation,
        )
        out = {f"eval/{key}": float(value) for key, value in result.items()}
        out["eval/hacking_gap"] = out["eval/predicted_success"] - out["eval/success"]
        return out

    trainer.register_op("post_steps_log", evaluation)

    def final_evaluation():
        result = evaluate(
            eval_env,
            actor,
            cfg.logger.final_eval_episodes,
            cfg.env.max_steps,
            classifier=classifier,
            confirmation=confirmation,
        )
        torchrl_logger.info(f"final evaluation {dict(result.items())}")
        if logger is not None:
            for key, value in result.items():
                logger.log_scalar(
                    f"final/{key}", float(value), step=trainer.collected_frames
                )

    try:
        if cfg.checkpoint.resume:
            trainer.load_from_file(checkpoint_path)
            torchrl_logger.info(
                f"resumed at {trainer.collected_frames} frames, "
                f"{trainer.completed_steps} updates"
            )
        if checkpoint is not None:
            # Register after loading so older checkpoints can acquire an identity.
            checkpoint.register("reward_identity", reward_identity)
        trainer.train()
        # Shutdown hooks also run after an exception or keyboard interrupt.
        final_evaluation()
        if cfg.get("export") and cfg.export.enabled:
            _export_actor(
                actor,
                eval_env,
                device,
                pathlib.Path(cfg.export.path),
                cfg.export.format,
            )
    finally:
        eval_env.close()


if __name__ == "__main__":
    main()
