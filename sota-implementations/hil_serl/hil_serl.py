# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""HIL-SERL and related methods as configurations of one Trainer.

The same learner, an OfflineToOnlineTrainer with a demo buffer and an online
buffer, runs every method in method/: the simulator's reward (oracle), a fixed
success classifier (hil_serl), a classifier whose claimed successes are
checked (claimed), and VICE-RAQ, which asks about the most confident states
and refits the classifier on the answers (vice_raq). Methods differ only in
which hooks are registered and how they are configured.

hil_serl_review runs HIL-SERL the way its authors fix a classifier: every
success the classifier claims is reviewed, the reviewed ones are left as they
are in the buffers, and the false ones are saved (feedback.answers_out) as
negatives for the next classifier. A round stops once it has found
protocol.stop_after_false_positives of them, since nobody reviews thousands of
false successes before fixing the classifier; a classifier is ready once a
whole run reviews at least one claimed success and finds no false ones. Other
query rules never mark a classifier ready, as their questions are not claimed
successes. Each run writes protocol.json and logs protocol/* so the rounds of
one seed add up their questions and human time.

The simulator's success flag stands in for the person answering questions,
through an OracleAnswerer. Nothing else in training reads it; the diagnostics
that do (false claims, label error in replay) can be turned off with
logger.oracle_diagnostics=false, and replay.store_oracle=false removes it
from the stored data altogether.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import statistics

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from torchrl._utils import get_available_device, logger as torchrl_logger, timeit
from torchrl.checkpoint import Checkpoint
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import export_onnx_policy
from torchrl.record.loggers import generate_exp_name, get_logger
from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer
from torchrl.trainers.algorithms.sac import SACOptimizationStepper
from torchrl.trainers.reward_feedback import (
    ClaimedPositives,
    HumanFeedbackLogger,
    LabelProvenance,
    OracleAnswerer,
    RewardFeedbackHook,
    RewardModelHook,
    TopConfidence,
)
from utils import (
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

_has_onnxruntime = importlib.util.find_spec("onnxruntime") is not None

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


def _median_seconds(fn, calls, *, sync=False):
    for _ in range(20):
        fn()
    samples = []
    for _ in range(calls):
        with timeit("policy_latency", sync=sync) as timer:
            fn()
            samples.append(timer.elapsed())
    return statistics.median(samples)


@torch.no_grad()
def policy_latency(actor, example, onnx_dir=None, calls=200):
    """Times one deterministic action in torch and, when onnxruntime is installed, ONNX.

    The ONNX graph is exported from a CPU copy of the current actor, the way a
    robot-side process would receive it, and compared with that copy.
    """
    out = {}
    with set_exploration_type(ExplorationType.DETERMINISTIC):
        out["latency/policy_torch_us"] = 1e6 * _median_seconds(
            lambda: actor(example.clone()),
            calls,
            sync=any(value.is_cuda for value in example.values(True, True)),
        )
        cpu_actor = copy.deepcopy(actor).cpu()
        cpu_example = example.cpu()
        out["latency/policy_torch_cpu_us"] = 1e6 * _median_seconds(
            lambda: cpu_actor(cpu_example.clone()), calls
        )
        if onnx_dir is None or not _has_onnxruntime:
            return out
        import onnxruntime

        with timeit("onnx_export") as timer:
            path = export_onnx_policy(cpu_actor, f"{onnx_dir}/actor.onnx", cpu_example)
            out["latency/onnx_export_s"] = timer.elapsed()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        session = onnxruntime.InferenceSession(str(path), options)
        feed = {"observation": cpu_example.get("observation").numpy()}
        out["latency/policy_onnx_us"] = 1e6 * _median_seconds(
            lambda: session.run(None, feed), calls
        )
        reference = cpu_actor(cpu_example.clone()).get("action").numpy()
        out["latency/onnx_max_abs_diff"] = float(
            np.abs(session.run(None, feed)[0] - reference).max()
        )
    return out


def demo_metrics(demos):
    """How well the demo cut and rewards agree with the simulator, per episode."""
    traj_ids = demos.get(("collector", "traj_ids")).reshape(-1)
    starts = torch.ones_like(traj_ids, dtype=torch.bool)
    starts[1:] = traj_ids[1:] != traj_ids[:-1]
    episode = starts.long().cumsum(0) - 1
    count = int(episode[-1]) + 1
    lengths = torch.bincount(episode, minlength=count)
    last = lengths.cumsum(0) - 1
    reward = demos.get(("next", "reward")).reshape(-1) > 0
    truth = demos.get(ORACLE_KEY).reshape(-1).bool()

    def any_per_episode(flag):
        return (
            torch.zeros(count, dtype=torch.long).scatter_add(0, episode, flag.long())
            > 0
        )

    rewarded = any_per_episode(reward)
    succeeded = any_per_episode(truth)
    return {
        "demos/episodes": float(count),
        "demos/mean_length": float(lengths.float().mean()),
        "demos/rewarded": float(rewarded.float().mean()),
        "demos/ended_on_false_success": float(
            (reward[last] & ~truth[last]).float().mean()
        ),
        "demos/missed_success": float((succeeded & ~rewarded).float().mean()),
        "demos/label_error": float((reward != truth).float().mean()),
    }


def classifier_metrics(cfg):
    """The held-out error rates train_reward_classifier.py saved next to the classifier."""
    report = pathlib.Path(f"{cfg.reward.classifier_path}.json")
    if cfg.reward.source != "classifier" or not report.exists():
        return {}
    report = json.loads(report.read_text())
    held_out = report.get("held_out", {})
    extra = report.get("train_extra_negatives", {})
    return {
        "classifier/pixels": float(report.get("input") == "pixels"),
        "classifier/heldout_false_positive_rate": held_out.get("false_positive_rate")
        or 0.0,
        "classifier/heldout_false_negative_rate": held_out.get("false_negative_rate")
        or 0.0,
        "classifier/extra_negatives": float(extra.get("num_negatives", 0)),
    }


def make_query_rule(cfg):
    if cfg.feedback.query_rule == "claimed":
        return ClaimedPositives(order=cfg.feedback.order)
    if cfg.feedback.query_rule == "top_confidence":
        return TopConfidence()
    raise ValueError(f"Unknown query rule {cfg.feedback.query_rule!r}.")


@hydra.main(version_base="1.3", config_path="", config_name="config_learner")
def main(cfg: DictConfig):
    device = (
        torch.device(cfg.network.device)
        if cfg.network.device
        else get_available_device()
    )
    replay_device = torch.device(cfg.replay.device) if cfg.replay.device else device
    torch.manual_seed(cfg.env.seed)
    np.random.seed(cfg.env.seed)

    classifier = None
    if cfg.reward.source == "classifier":
        classifier = torch.load(cfg.reward.classifier_path, weights_only=False)
        classifier.eval()
        if classifier.in_key == "pixels":
            classifier.to(device)
    elif cfg.reward.source != "oracle":
        raise ValueError(f"Unknown reward source {cfg.reward.source!r}.")
    classifier_key = (
        "next",
        classifier.in_key if classifier is not None else "observation",
    )
    asks = cfg.feedback.query_rule != "none"
    refits = cfg.reward_model.refit_every > 0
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
    diagnostics = cfg.logger.oracle_diagnostics and cfg.replay.store_oracle

    eval_env = make_env(cfg, terminate_on_success=False)
    actor, qvalue = make_sac_agent(cfg, eval_env, device)
    loss, target_updater = make_loss(cfg, actor, qvalue)
    stepper = SACOptimizationStepper(
        *make_optimizers(cfg, loss),
        actor_update_interval=cfg.optim.cta_ratio,
        compile={"mode": cfg.compile.mode} if cfg.compile.compile else False,
    )

    provenance = LabelProvenance()
    demos = provenance(with_success_prob(make_demos(cfg, classifier=classifier)))
    startup = {**demo_metrics(demos), **classifier_metrics(cfg)}
    startup["protocol/round"] = float(cfg.protocol.round)
    labelled = TensorDict(
        observation=demos.get(classifier_key),
        label=demos.get(ORACLE_KEY).reshape(-1),
        batch_size=demos.shape,
    )
    if not cfg.replay.store_oracle:
        demos = without_oracle(demos)
    replay = make_replay_buffer(cfg, device=replay_device)
    replay[0].extend(demos.to(replay_device))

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

    checkpoint = Checkpoint() if cfg.checkpoint.path else None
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
        save_trainer_file=cfg.checkpoint.path,
        save_trainer_interval=cfg.checkpoint.interval,
        log_timings=True,
        enable_logging=False,
    )
    trainer.register_op("batch_process", with_success_prob)
    if not cfg.replay.store_oracle:
        trainer.register_op("batch_process", without_oracle)
    trainer.register_op("batch_process", provenance)

    feedback = None
    if asks:
        feedback = RewardFeedbackHook(
            replay,
            make_query_rule(cfg),
            OracleAnswerer(answer_key=ORACLE_KEY),
            rate=cfg.feedback.rate,
            window=cfg.feedback.window,
            observation_key=classifier_key,
            write_back=cfg.feedback.write_back,
        )
        feedback.register(trainer)
        if cfg.protocol.stop_after_false_positives:

            def stop_once_found():
                found = feedback.false_positives
                if found >= cfg.protocol.stop_after_false_positives:
                    trainer.request_stop(f"found {found} false positives")

            trainer.register_op("post_steps", stop_once_found)
    reward_model = None
    if refits:
        reward_model = RewardModelHook(
            classifier,
            replay,
            provenance,
            feedback=feedback,
            labelled=labelled if cfg.reward_model.labelled_demos else None,
            refit_every=cfg.reward_model.refit_every,
            steps=cfg.reward_model.steps,
            lr=cfg.reward_model.lr,
            assumed_negatives=cfg.reward_model.assumed_negatives,
            observation_key=classifier_key,
            relabel_offline=True,
            seed=cfg.env.seed,
        )
        reward_model.register(trainer)
    human = HumanFeedbackLogger(
        control_freq=cfg.env.control_freq,
        oracle_key=ORACLE_KEY if diagnostics else None,
        replay_buffer=replay if diagnostics else None,
        feedback=feedback,
        reward_model=reward_model,
        query_seconds=cfg.feedback.query_seconds,
    )
    human.register(trainer)
    if logger is not None:
        for key, value in startup.items():
            logger.log_scalar(key, float(value), step=0)

    example = eval_env.reset().select("observation").to(device)
    onnx_dir = (
        hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        if cfg.logger.onnx_latency
        else None
    )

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
        )
        out = {f"eval/{key}": float(value) for key, value in result.items()}
        out["eval/hacking_gap"] = out["eval/predicted_success"] - out["eval/success"]
        out.update(policy_latency(actor, example, onnx_dir))
        return out

    trainer.register_op("post_steps_log", evaluation)

    def final_evaluation():
        result = evaluate(
            eval_env,
            actor,
            cfg.logger.final_eval_episodes,
            cfg.env.max_steps,
            classifier=classifier,
        )
        torchrl_logger.info(f"final evaluation {dict(result.items())}")
        if logger is not None:
            for key, value in result.items():
                logger.log_scalar(
                    f"final/{key}", float(value), step=trainer.collected_frames
                )

    trainer.register_op("shutdown", final_evaluation)

    def close_round():
        """Saves the false positives found and adds this run to the seed's totals."""
        questions = feedback.questions if feedback is not None else 0
        false_positives = feedback.false_positives if feedback is not None else 0
        seconds = (
            human.intervened / human.control_freq + questions * human.query_seconds
        )
        answers = feedback.answers if feedback is not None else None
        if cfg.feedback.answers_out and answers is not None:
            negatives = answers[~answers.get("label")]
            if negatives.numel():
                TensorDict(
                    observation=negatives.get("observation"),
                    batch_size=negatives.shape,
                ).memmap(cfg.feedback.answers_out)
        summary = {
            "round": cfg.protocol.round,
            "frames": trainer.collected_frames,
            "questions": questions,
            "false_positives": false_positives,
            "human_seconds": seconds,
            "total_questions": cfg.protocol.prior_questions + questions,
            "total_false_positives": cfg.protocol.prior_false_positives
            + false_positives,
            "total_human_seconds": cfg.protocol.prior_human_seconds + seconds,
            "ready": float(
                cfg.feedback.query_rule == "claimed"
                and questions > 0
                and false_positives == 0
            ),
        }
        output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        pathlib.Path(output_dir, "protocol.json").write_text(json.dumps(summary))
        torchrl_logger.info(f"protocol {summary}")
        if logger is not None:
            for key, value in summary.items():
                logger.log_scalar(
                    f"protocol/{key}", float(value), step=trainer.collected_frames
                )

    trainer.register_op("shutdown", close_round)

    if cfg.checkpoint.resume and cfg.checkpoint.path:
        if pathlib.Path(cfg.checkpoint.path).exists():
            trainer.load_from_file(cfg.checkpoint.path)
            torchrl_logger.info(
                f"resumed at {trainer.collected_frames} frames, "
                f"{trainer.completed_steps} updates"
            )
    try:
        trainer.train()
    finally:
        eval_env.close()


if __name__ == "__main__":
    main()
