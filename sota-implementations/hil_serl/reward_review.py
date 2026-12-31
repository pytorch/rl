# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Optional reward review and refitting experiments for the Lift recipe."""
from __future__ import annotations

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig
from tensordict import TensorDict, TensorDictBase
from torchrl._utils import logger as torchrl_logger
from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer
from torchrl.trainers.reward_feedback import (
    ClaimedPositives,
    HumanFeedbackLogger,
    LabelProvenance,
    OracleAnswerer,
    RewardFeedbackHook,
    RewardModelHook,
    TopConfidence,
)
from utils import PixelSuccessClassifier, SuccessClassifier


def _make_query_rule(cfg):
    if cfg.feedback.query_rule == "claimed":
        return ClaimedPositives(order=cfg.feedback.order)
    if cfg.feedback.query_rule == "top_confidence":
        return TopConfidence()
    raise ValueError(f"Unknown query rule {cfg.feedback.query_rule!r}.")


def register_reward_review(
    trainer: OfflineToOnlineTrainer,
    cfg: DictConfig,
    classifier: SuccessClassifier | PixelSuccessClassifier | None,
    demos: TensorDictBase,
    provenance: LabelProvenance,
) -> None:
    """Attach feedback hooks for the selected experiment and record supervision per round."""
    replay = trainer.replay_buffer
    oracle_key = ("next", "success")
    classifier_key = ("next", classifier.in_key) if classifier is not None else None
    asks = cfg.feedback.query_rule != "none"
    refits = cfg.reward_model.refit_every > 0
    labelled = None
    if refits and cfg.reward_model.labelled_demos:
        labelled = TensorDict(
            observation=demos.get(classifier_key),
            label=demos.get(oracle_key).reshape(-1),
            batch_size=demos.shape,
        )
    feedback = None
    if asks:
        feedback = RewardFeedbackHook(
            replay,
            _make_query_rule(cfg),
            OracleAnswerer(answer_key=oracle_key),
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
        path = cfg.reward_model.get("validation_path")
        reward_model = RewardModelHook(
            classifier,
            replay,
            provenance,
            feedback=feedback,
            labelled=labelled,
            validation=TensorDict.load_memmap(path) if path else None,
            refit_every=cfg.reward_model.refit_every,
            steps=cfg.reward_model.steps,
            lr=cfg.reward_model.lr,
            assumed_negatives=cfg.reward_model.assumed_negatives,
            observation_key=classifier_key,
            relabel_offline=True,
            seed=cfg.env.seed,
        )
        reward_model.register(trainer)
    diagnostics = cfg.logger.oracle_diagnostics and cfg.replay.store_oracle
    human = HumanFeedbackLogger(
        control_freq=cfg.env.control_freq,
        oracle_key=oracle_key if diagnostics else None,
        replay_buffer=replay if diagnostics else None,
        feedback=feedback,
        reward_model=reward_model,
        query_seconds=cfg.feedback.query_seconds,
    )
    human.register(trainer)

    if not (asks or refits):
        return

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
            "demo_transition_labels": 0 if labelled is None else labelled.numel(),
            "reviewed_without_false_positives": (
                cfg.feedback.query_rule == "claimed"
                and questions > 0
                and false_positives == 0
            ),
        }
        output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        Path(output_dir, "protocol.json").write_text(json.dumps(summary))
        torchrl_logger.info(f"protocol {summary}")
        if trainer.logger is not None:
            for key, value in summary.items():
                trainer.logger.log_scalar(
                    f"protocol/{key}", float(value), step=trainer.collected_frames
                )

    trainer.register_op("shutdown", close_round)
