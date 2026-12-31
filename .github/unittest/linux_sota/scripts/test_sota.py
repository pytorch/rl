# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.nn import composite_lp_aggregate, TensorDictModule
from torchrl.checkpoint import Checkpoint, resolve_checkpoint_path
from torchrl.envs import RenameTransform, ToyVLAEnv, TransformedEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type

# Check that we're using the new behavior
assert (
    not composite_lp_aggregate()
), "Composite LP must be set to False. Run this test with COMPOSITE_LP_AGGREGATE=0"

commands = {
    "fql": """python sota-implementations/fql/fql.py \
  device=cpu dataset.name=null dataset.random_frames=64 \
  env.max_episode_steps=20 \
  optim.offline_steps=10 optim.online_steps=12 optim.batch_size=16 \
  network.width=32 network.depth=2 network.num_steps=3 \
  evaluation.interval=10 evaluation.episodes=1 log_interval=1 \
  hydra.run.dir=$SOTA_LOG_DIR/fql
""",
    "transitive_rl": """python sota-implementations/transitive_rl/transitive_rl.py \
  device=cpu dataset.name=null dataset.random_frames=64 env.max_episode_steps=16 \
  optim.steps=10 optim.batch_size=8 'network.hidden=[32,32]' \
  evaluation.interval=10 evaluation.num_tasks=1 evaluation.episodes=1 \
  evaluation.max_steps=5 log_interval=1 \
  compile.compile=false compile.cudagraphs=false \
  hydra.run.dir=$SOTA_LOG_DIR/transitive_rl
""",
    "tdmpc2": """python sota-implementations/tdmpc2_trainer/train.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  trainer.batch_size=4 \
  trainer.optim_steps_per_batch=1 \
  trainer.seed_pretrain_steps=1 \
  models.planner.num_samples=16 \
  models.planner.num_elites=4 \
  models.planner.num_pi_trajs=2 \
  models.planner.iterations=2 \
  hydra.run.dir=outputs/sota_tdmpc2
""",
    "dqn_trainer_resume": """python sota-implementations/dqn_trainer/train.py \
  collector.total_frames=2000 \
  collector.frames_per_batch=1000 \
  collector.init_random_frames=1000 \
  trainer.optim_steps_per_batch=2 \
  trainer.progress_bar=false \
  hydra.run.dir=outputs/sota_dqn_trainer \
&& python sota-implementations/dqn_trainer/train.py \
  resume=outputs/sota_dqn_trainer/checkpoints \
  collector.total_frames=3000 \
  trainer.progress_bar=false \
  hydra.run.dir=outputs/sota_dqn_trainer_resumed
""",
    "sac_resume": """python sota-implementations/sac/sac.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=Pendulum-v1 \
  logger.backend= \
  checkpoint.interval=16 \
  hydra.run.dir=outputs/sota_sac \
&& python sota-implementations/sac/sac.py \
  resume=outputs/sota_sac/checkpoints \
  collector.total_frames=80 \
  hydra.run.dir=outputs/sota_sac_resumed
""",
    "td3_resume": """python sota-implementations/td3/td3.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  collector.num_workers=4 \
  collector.env_per_collector=2 \
  logger.mode=offline \
  env.name=Pendulum-v1 \
  logger.backend= \
  checkpoint.interval=16 \
  hydra.run.dir=outputs/sota_td3 \
&& python sota-implementations/td3/td3.py \
  resume=outputs/sota_td3/checkpoints \
  collector.total_frames=80 \
  hydra.run.dir=outputs/sota_td3_resumed
""",
    "ddpg_resume": """python sota-implementations/ddpg/ddpg.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=Pendulum-v1 \
  logger.backend= \
  checkpoint.interval=16 \
  hydra.run.dir=outputs/sota_ddpg \
&& python sota-implementations/ddpg/ddpg.py \
  resume=outputs/sota_ddpg/checkpoints \
  collector.total_frames=80 \
  hydra.run.dir=outputs/sota_ddpg_resumed
""",
    "vla_grpo": """python sota-implementations/vla_grpo/vla-grpo.py \
  collector.groups_per_iter=2 \
  collector.group_size=2 \
  collector.total_iters=3 \
  loss.mini_batch_size=8 \
  logger.backend= \
  logger.eval_iter=2 \
  logger.eval_episodes=4 \
  checkpoint.save_iter=2
""",
    "reward_model_training": """python sota-implementations/reward_model_training/reward_model.py \
  model.name= \
  data.dataset_name= \
  data.synthetic_size=32 \
  data.batch_size=8 \
  data.max_length=32 \
  optim.max_iters=3 \
  logger.eval_iter=2 \
  logger.eval_iters=1 \
  logger.log_interval=1 \
  logger.backend= \
  export.save_iter=2
""",
    "diffusion_bc": """python sota-implementations/diffusion_bc/diffusion_bc.py \
  optim.gradient_steps=55 \
  replay_buffer.dataset= \
  replay_buffer.demo_episodes=5 \
  env.name=Pendulum-v1 \
  env.max_episode_steps=200 \
  network.num_steps=5 \
  logger.backend= \
  logger.eval_iter=50
""",
    "td3_bc": """python sota-implementations/td3_bc/td3_bc.py \
  optim.gradient_steps=55 \
  logger.backend=
""",
    "impala_single_node": """python sota-implementations/impala/impala_single_node.py \
  collector.total_frames=80 \
  collector.frames_per_batch=20 \
  collector.num_workers=1 \
  logger.backend= \
  env.backend=gymnasium \
  logger.test_interval=10
""",
    "ppo_mujoco": """python sota-implementations/ppo/ppo_mujoco.py \
  env.env_name=HalfCheetah-v4 \
  env.max_episode_steps=20 \
  collector.total_frames=40 \
  collector.frames_per_batch=20 \
  loss.mini_batch_size=10 \
  loss.ppo_epochs=2 \
  optim.device=cpu \
  logger.backend=csv \
  logger.video=False \
  logger.test_interval=10 \
  logger.num_test_episodes=1 \
  hydra.run.dir=$SOTA_LOG_DIR/ppo_mujoco
""",
    "rnd_mujoco": """python sota-implementations/rnd/rnd_mujoco.py \
  env.env_name=HalfCheetah-v4 \
  collector.total_frames=40 \
  collector.frames_per_batch=20 \
  loss.mini_batch_size=10 \
  loss.ppo_epochs=2 \
  logger.backend= \
  logger.test_interval=40 \
  logger.num_test_episodes=1
""",
    "ppo_atari": """python sota-implementations/ppo/ppo_atari.py \
  collector.total_frames=80 \
  collector.frames_per_batch=20 \
  loss.mini_batch_size=20 \
  loss.ppo_epochs=2 \
  logger.backend= \
  env.backend=gymnasium \
  logger.test_interval=10
""",
    "ddpg": """python sota-implementations/ddpg/ddpg.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=Pendulum-v1 \
  logger.backend=
""",
    "a2c_mujoco": """python sota-implementations/a2c/a2c_mujoco.py \
  env.env_name=HalfCheetah-v4 \
  collector.total_frames=40 \
  collector.frames_per_batch=20 \
  loss.mini_batch_size=10 \
  logger.backend= \
  logger.test_interval=40
""",
    "a2c_atari": """python sota-implementations/a2c/a2c_atari.py \
  collector.total_frames=80 \
  collector.frames_per_batch=20 \
  loss.mini_batch_size=20 \
  logger.backend= \
  env.backend=gymnasium \
  logger.test_interval=40
""",
    "dqn_atari": """python sota-implementations/dqn/dqn_atari.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  buffer.batch_size=10 \
  loss.num_updates=1 \
  logger.backend= \
  env.backend=gymnasium \
  buffer.buffer_size=120
""",
    "discrete_cql_online": """python sota-implementations/cql/discrete_cql_online.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  replay_buffer.size=120 \
  logger.backend=
""",
    "discrete_cql_offline": """python sota-implementations/cql/discrete_cql_offline.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  replay_buffer.batch_size=10 \
  logger.backend=
""",
    "redq": """python sota-implementations/redq/redq.py \
  num_workers=4 \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  buffer.batch_size=10 \
  optim.steps_per_batch=1 \
  logger.video=True \
  logger.record_frames=4 \
  buffer.size=120 \
  logger.backend=
""",
    "hil_serl": """python sota-implementations/hil_serl/hil_serl.py \
  method=oracle \
  network.device=cpu \
  intervention.workspace_radius=0 \
  intervention.noise_std=0 \
  checkpoint.path=$SOTA_LOG_DIR/takeover \
  hydra.run.dir=$SOTA_LOG_DIR/oracle \
  demos.num_demos=2 \
  env.max_steps=20 \
  collector.total_frames=48 \
  collector.frames_per_batch=16 \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  replay.demo_capacity=1000 \
  replay.online_capacity=1000 \
  compile.compile=false \
  logger.eval_every=48 \
  logger.eval_episodes=1 \
  logger.final_eval_episodes=1 \
  logger.backend=
""",
    "hil_serl_pixels_feedback": """python sota-implementations/hil_serl/train_reward_classifier.py \
  classifier.input=pixels \
  env.camera=agentview \
  classifier.train_episodes=1 \
  classifier.held_out_episodes=1 \
  classifier.controller_noise=0 \
  classifier.episode_steps=40 \
  classifier.positives=4 \
  classifier.negatives=20 \
  classifier.epochs=1 \
  classifier.out=$SOTA_LOG_DIR/hil_serl/classifier_0.pt \
  hydra.run.dir=$SOTA_LOG_DIR/hil_serl/classifier_0 \
&& python sota-implementations/hil_serl/hil_serl.py \
  method=vice_raq \
  env.camera=agentview \
  reward.classifier_path=$SOTA_LOG_DIR/hil_serl/classifier_0.pt \
  feedback.rate=200 \
  reward_model.refit_every=1 \
  reward_model.steps=2 \
  reward_model.assumed_negatives=10 \
  demos.num_demos=2 \
  env.max_steps=20 \
  collector.total_frames=48 \
  collector.frames_per_batch=16 \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  replay.demo_capacity=1000 \
  replay.online_capacity=1000 \
  compile.compile=false \
  logger.eval_every=48 \
  logger.eval_episodes=1 \
  logger.final_eval_episodes=1 \
  logger.backend= \
  hydra.run.dir=$SOTA_LOG_DIR/hil_serl/vice_raq
""",
    "sac": """python sota-implementations/sac/sac.py \
  env.max_episode_steps=20 \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=1 \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=Pendulum-v1 \
  logger.backend=csv \
  logger.video=False \
  logger.eval_iter=16 \
  hydra.run.dir=$SOTA_LOG_DIR/sac
""",
    "tqc": """python sota-implementations/tqc/tqc.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  collector.device= \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=Pendulum-v1 \
  network.device= \
  logger.backend=
""",
    "discrete_sac": """python sota-implementations/discrete_sac/discrete_sac.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=1 \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=CartPole-v1 \
  logger.backend=
""",
    "crossq": """python sota-implementations/crossq/crossq.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=2 \
  collector.device= \
  optim.batch_size=10 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=Pendulum-v1 \
  network.device= \
  logger.backend=
""",
    "td3": """python sota-implementations/td3/td3.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  collector.num_workers=4 \
  collector.env_per_collector=2 \
  logger.mode=offline \
  env.name=Pendulum-v1 \
  logger.backend=
""",
    "iql_online": """python sota-implementations/iql/iql_online.py \
  collector.total_frames=48 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  env.train_num_envs=2 \
  logger.mode=offline \
  logger.backend=
""",
    "discrete_iql": """python sota-implementations/iql/discrete_iql.py \
  collector.total_frames=48 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  env.train_num_envs=2 \
  logger.mode=offline \
  logger.backend=
""",
    "cql_online": """python sota-implementations/cql/cql_online.py \
  collector.total_frames=48 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  env.train_num_envs=2 \
  logger.mode=offline \
  logger.backend=
""",
    "amp": """python sota-implementations/amp/amp.py \
  collector.total_frames=48 \
  collector.frames_per_batch=16 \
  loss.mini_batch_size=8 \
  loss.ppo_epochs=1 \
  logger.mode=offline \
  logger.backend=
""",
    "amp_trainer": """python sota-implementations/amp/amp_trainer.py \
  collector.total_frames=48 \
  collector.frames_per_batch=16 \
  loss.mini_batch_size=8 \
  loss.ppo_epochs=1 \
  logger.mode=offline \
  logger.backend=
""",
    "gail": """python sota-implementations/gail/gail.py \
  ppo.collector.total_frames=48 \
  replay_buffer.batch_size=16 \
  ppo.loss.mini_batch_size=10 \
  ppo.collector.frames_per_batch=16 \
  logger.mode=offline \
  logger.backend=
""",
    "ddpg-single": """python sota-implementations/ddpg/ddpg.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=1 \
  optim.utd_ratio=1 \
  replay_buffer.size=120 \
  env.name=Pendulum-v1 \
  logger.backend=
""",
    "redq-single": """python sota-implementations/redq/redq.py \
  num_workers=2 \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=1 \
  buffer.batch_size=10 \
  optim.steps_per_batch=1 \
  logger.video=True \
  logger.record_frames=4 \
  buffer.size=120 \
  logger.backend=
""",
    "iql_online-single": """python sota-implementations/iql/iql_online.py \
  collector.total_frames=48 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  env.train_num_envs=1 \
  logger.mode=offline \
  logger.backend=
""",
    "cql_online-single": """python sota-implementations/cql/cql_online.py \
  collector.total_frames=48 \
  optim.batch_size=10 \
  collector.frames_per_batch=16 \
  collector.env_per_collector=1 \
  logger.mode=offline \
  logger.backend=
""",
    "td3-single": """python sota-implementations/td3/td3.py \
  collector.total_frames=48 \
  collector.init_random_frames=10 \
  collector.frames_per_batch=16 \
  collector.num_workers=2 \
  collector.env_per_collector=1 \
  logger.mode=offline \
  optim.batch_size=10 \
  env.name=Pendulum-v1 \
  logger.backend=
""",
    "mappo_ippo": """python sota-implementations/multiagent/mappo_ippo.py \
  collector.n_iters=2 \
  collector.frames_per_batch=200 \
  train.num_epochs=3 \
  train.minibatch_size=100 \
  logger.backend=
""",
    "maddpg_iddpg": """python sota-implementations/multiagent/maddpg_iddpg.py \
  collector.n_iters=2 \
  collector.frames_per_batch=200 \
  train.num_epochs=3 \
  train.minibatch_size=100 \
  logger.backend=
""",
    "iql_marl": """python sota-implementations/multiagent/iql.py \
  collector.n_iters=2 \
  collector.frames_per_batch=200 \
  train.num_epochs=3 \
  train.minibatch_size=100 \
  logger.backend=
""",
    "qmix_vdn": """python sota-implementations/multiagent/qmix_vdn.py \
  collector.n_iters=2 \
  collector.frames_per_batch=200 \
  train.num_epochs=3 \
  train.minibatch_size=100 \
  logger.backend=
""",
    "marl_sac": """python sota-implementations/multiagent/sac.py \
  collector.n_iters=2 \
  collector.frames_per_batch=200 \
  train.num_epochs=3 \
  train.minibatch_size=100 \
  logger.backend=
""",
    "bandits": """python sota-implementations/bandits/dqn.py --n_steps=100 --dataset=synthetic
""",
    "pilco": """python sota-implementations/pilco/pilco.py \
  device=cpu \
  logger.backend= \
  logger.video=false \
  pilco.epochs=1 \
  pilco.policy_training_steps=2 \
  pilco.eval_interval=1 \
  pilco.horizon=5 \
  pilco.eval_horizon=5 \
  pilco.initial_rollout_length=20 \
  pilco.max_rollout_length=25
""",
    "pilco_csv": """python sota-implementations/pilco/pilco.py \
  device=cpu \
  logger.backend=csv \
  logger.video=false \
  pilco.epochs=1 \
  pilco.policy_training_steps=2 \
  pilco.eval_interval=1 \
  pilco.horizon=5 \
  pilco.eval_horizon=5 \
  pilco.initial_rollout_length=20 \
  pilco.max_rollout_length=25
""",
    "dreamer": """python sota-implementations/dreamer/dreamer.py \
  optimization.total_optim_steps=2 \
  optimization.log_every=1 \
  optimization.compile.enabled=False \
  collector.init_random_frames=32 \
  collector.frames_per_batch=200 \
  collector.num_collectors=1 \
  env.n_parallel_envs=1 \
  logger.eval_every=1000000 \
  logger.video=False \
  logger.backend=csv \
  replay_buffer.buffer_size=120 \
  replay_buffer.batch_size=8 \
  replay_buffer.batch_length=8 \
  replay_buffer.prefetch=1 \
  networks.rssm_hidden_dim=17
""",
    "dreamer_v3": """python sota-implementations/dreamer_v3/train.py \
  collector.total_frames=400 \
  collector.frames_per_batch=200 \
  replay_buffer.batch_size=2 \
  replay_buffer.seq_len=4 \
  replay_buffer.warmup_factor=1 \
  optimization.updates_per_batch=1 \
  optimization.compile=off \
  logger.eval_every=200 \
  logger.eval_episodes=1 \
  logger.output_plot= \
  networks.hidden_dim=8 \
  networks.encoder_layers=1 \
  networks.decoder_layers=1 \
  networks.reward_layers=1 \
  networks.actor_layers=1 \
  networks.value_layers=1 \
  networks.num_categoricals=2 \
  networks.num_classes=2 \
  networks.num_reward_bins=11 \
  networks.num_value_bins=11 \
  networks.rnn_hidden_dim=8
""",
}

_OFFLINE_DATASETS = {
    "amp": "halfcheetah-expert-v2",
    "amp_trainer": "halfcheetah-expert-v2",
    "gail": "halfcheetah-expert-v2",
    "td3_bc": "halfcheetah-medium-v2",
}


def _write_synthetic_d4rl_dataset(root: Path, dataset_id: str) -> None:
    generator = torch.Generator().manual_seed(0)
    size = 512
    done = torch.zeros(size, 1, dtype=torch.bool)
    truncated = torch.zeros_like(done)
    dataset = TensorDict(
        {
            "observation": torch.randn(size, 17, generator=generator),
            "action": torch.randn(size, 6, generator=generator).tanh(),
            "reward": torch.randn(size, 1, generator=generator),
            "done": done,
            "terminated": done.clone(),
            "truncated": truncated,
            "next": {
                "observation": torch.randn(size, 17, generator=generator),
                "reward": torch.randn(size, 1, generator=generator),
                "done": done.clone(),
                "terminated": done.clone(),
                "truncated": truncated.clone(),
            },
        },
        [size],
    )
    dataset.memmap_(root / ".cache" / "torchrl" / "d4rl" / dataset_id)


# CI sharding: the smoke list runs as SOTA_NUM_SHARDS parallel jobs, each
# selecting an interleaved slice of the sorted command list via SOTA_SHARD
# (1-based). Interleaving keeps the heavy neighbors (dreamer/dreamer_v3) on
# different shards. Both variables unset (the local default) runs everything.
_num_shards = int(os.environ.get("SOTA_NUM_SHARDS", "1"))
_shard = os.environ.get("SOTA_SHARD")
if _num_shards > 1:
    if _shard is None:
        raise RuntimeError("SOTA_NUM_SHARDS is set but SOTA_SHARD is not.")
    _shard_index = int(_shard) - 1
    if not 0 <= _shard_index < _num_shards:
        raise RuntimeError(
            f"SOTA_SHARD={_shard} is out of range for SOTA_NUM_SHARDS={_num_shards}."
        )
    commands = {
        algo: command
        for index, (algo, command) in enumerate(sorted(commands.items()))
        if index % _num_shards == _shard_index
    }


def run_command(command):
    # Get the current coverage settings
    cov_settings = os.environ.get("COVERAGE_PROCESS_START")
    if cov_settings:
        # If coverage is enabled, run the command with coverage
        command = f"coverage run --parallel-mode {command}"
    process = subprocess.Popen(
        command,
        shell=True,
        cwd=Path(__file__).parent.parent.parent.parent.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    while True:
        output = process.stdout.readline()
        if output == "" and process.poll() is not None:
            break
        if output:
            print(output.strip())  # noqa: T201
    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


@pytest.mark.parametrize("algo", list(commands))
def test_commands(algo, monkeypatch, tmp_path):
    dataset_id = _OFFLINE_DATASETS.get(algo)
    if dataset_id is not None:
        monkeypatch.setenv("HOME", str(tmp_path))
        _write_synthetic_d4rl_dataset(tmp_path, dataset_id)
    monkeypatch.setenv("SOTA_LOG_DIR", str(tmp_path))
    run_command(commands[algo])
    if algo == "hil_serl":
        _, recipe = _recipe_utils("hil_serl")
        cfg = OmegaConf.load(tmp_path / "oracle/.hydra/config.yaml")
        replay = recipe.make_replay_buffer(cfg, device="cpu")
        checkpoint = Checkpoint()
        checkpoint.register("replay_buffer", replay)
        checkpoint.load(
            tmp_path / "takeover", components=["replay_buffer"], map_location="cpu"
        )
        demos, online = replay[0][:], replay[1][:]
        copied = demos[demos["collector", "traj_ids"] >= 0]
        corrected = online[online["intervention"].squeeze(-1)]
        assert 0 < corrected.numel() < online.numel()
        assert not torch.equal(corrected["action"], corrected["policy_action"])
        expected = recipe.ScriptedLiftController()(corrected["observation"])
        torch.testing.assert_close(corrected["action"], expected)
        for key in ("observation", "action", "policy_action", ("next", "observation")):
            torch.testing.assert_close(copied[key], corrected[key])
    if algo == "hil_serl_pixels_feedback":
        report = json.loads((tmp_path / "hil_serl/classifier_0.pt.json").read_text())
        for split in ("train", "held_out"):
            assert report[split]["num_positives"] > 0
            assert report[split]["num_negatives"] > 0
        summary = json.loads((tmp_path / "hil_serl/vice_raq/protocol.json").read_text())
        # Two 20-step demos supply refit labels. The online budget is 200 per 1,000 frames.
        assert summary["questions"] == 9
        assert summary["demo_transition_labels"] == 40
    if algo in {"ppo_mujoco", "sac", "fql", "transitive_rl"}:
        scalar_roots = list(tmp_path.rglob("scalars"))
        assert len(scalar_roots) == 1
        scalar_names = {
            path.relative_to(scalar_roots[0]).as_posix()
            for path in scalar_roots[0].rglob("*.csv")
        }
        expected_training_metric = {
            "ppo_mujoco": "training/loss_objective.csv",
            "sac": "training/q_loss.csv",
            "fql": "training/loss_actor.csv",
            "transitive_rl": "training/loss_qvalue.csv",
        }[algo]
        assert expected_training_metric in scalar_names
        expected_evaluation_metric = {
            "fql": "return",
            "transitive_rl": "overall",
        }.get(algo, "reward")
        assert f"evaluation/{expected_evaluation_metric}.csv" in scalar_names
        assert scalar_names
        assert all(
            name.startswith(("training/", "evaluation/", "timing/"))
            for name in scalar_names
        )


def _recipe_utils(name):
    directory = Path(__file__).resolve().parents[4] / "sota-implementations" / name
    spec = importlib.util.spec_from_file_location(
        f"{name}_recipe_utils", directory / "utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return directory, module


@pytest.fixture
def fql_recipe():
    return _recipe_utils("fql")


@pytest.mark.parametrize(("positives", "negatives"), [(0, 4), (4, 0)])
def test_hil_serl_classifier_rejects_single_class(tmp_path, positives, negatives):
    script = (
        Path(__file__).resolve().parents[4]
        / "sota-implementations/hil_serl/train_reward_classifier.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            f"classifier.positives={positives}",
            f"classifier.negatives={negatives}",
            "classifier.train_episodes=1",
            "classifier.held_out_episodes=1",
            "classifier.controller_noise=0",
            "classifier.episode_steps=40",
            "classifier.epochs=1",
            "network.device=cpu",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert f"got {positives} positives and {negatives} negatives" in result.stderr
    assert not (tmp_path / "classifier.pt").exists()


@pytest.mark.parametrize(
    ("path", "error"),
    [
        ("null", "checkpoint.resume requires checkpoint.path"),
        ("missing", "Checkpoint does not exist: missing"),
    ],
)
def test_hil_serl_resume_requires_checkpoint(tmp_path, path, error):
    script = (
        Path(__file__).resolve().parents[4]
        / "sota-implementations/hil_serl/hil_serl.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "checkpoint.resume=true",
            f"checkpoint.path={path}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not (tmp_path / "missing").exists()


def test_hil_serl_resume_rejects_replaced_classifier(tmp_path):
    directory, _ = _recipe_utils("hil_serl")
    artifact = tmp_path / "classifier.pt"
    checkpoint = tmp_path / "checkpoint"
    classifier = torch.nn.Linear(1, 1)
    classifier.in_key = "observation"
    torch.save(classifier, artifact)
    Checkpoint(reward_identity=hashlib.sha256(artifact.read_bytes()).hexdigest()).save(
        checkpoint
    )

    with torch.no_grad():
        classifier.bias.add_(1)
    torch.save(classifier, artifact)
    result = subprocess.run(
        [
            sys.executable,
            str(directory / "hil_serl.py"),
            "method=hil_serl",
            "checkpoint.resume=true",
            f"checkpoint.path={checkpoint}",
            f"reward.classifier_path={artifact}",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "classifier file differs from the checkpoint" in result.stderr


@pytest.mark.parametrize("terminal_only, expected", [(False, 3), (True, 5)])
def test_hil_serl_temporal_confirmation_resets_and_matches_demos(
    terminal_only, expected
):
    directory, recipe = _recipe_utils("hil_serl")
    cfg = OmegaConf.load(directory / "config.yaml")
    cfg.env.observation_key = ["observation", "state"]
    cfg.env.max_steps = 5
    cfg.reward.terminal_only = terminal_only
    cfg.reward.confirmation_steps = 3
    cfg.demos.cut = "classifier"
    classifier = recipe.SuccessClassifier(4, threshold=0.0)
    env = recipe.make_env(
        cfg,
        classifier,
        env_factory=lambda: ToyVLAEnv(action_dim=2, state_dim=4, success_steps=20),
    )
    try:
        env.rollout(2)
        trajectory = env.rollout(6)
        assert trajectory["next", "reward"].flatten().tolist() == [0] * (
            expected - 1
        ) + [1]
        assert trajectory["next", "terminated"].flatten().tolist() == [False] * (
            expected - 1
        ) + [True]
        demo = recipe.make_demos(cfg, classifier, episodes=trajectory, env=env)
        torch.testing.assert_close(demo["next", "reward"], trajectory["next", "reward"])
    finally:
        env.close()
    cfg.reward_model.refit_every = 2
    with pytest.raises(ValueError, match="Frame-wise"):
        recipe.make_demos(cfg, classifier, episodes=trajectory)


def test_hil_serl_lift_verification_rejects_unmatched_motion():
    directory, recipe = _recipe_utils("hil_serl")
    cfg = OmegaConf.load(directory / "config.yaml")
    cfg.demos.cut = "classifier"
    cfg.reward.confirmation_steps = 2
    cfg.reward.verify_lift = True
    classifier = recipe.SuccessClassifier(19, threshold=0.0)
    x = torch.zeros(8, 19)
    x[1:, 2] = 0.03
    x[3:, 12] = 0.02
    x[4, 7] = 0.1
    episode = TensorDict(
        {
            "observation": x,
            "action": torch.zeros(8, 7),
            ("next", "observation"): x,
            ("next", "success"): torch.ones(8, 1, dtype=torch.bool),
        },
        [8],
    )
    result = recipe.make_demos(cfg, classifier, episodes=episode)
    assert result["next", "reward"].flatten().tolist() == [0] * 6 + [1]
    assert result["next", "terminated"].flatten().tolist() == [False] * 6 + [True]
    cfg.reward.terminal_only = True
    cfg.env.max_steps = len(x)
    x[-1, 2] = 0
    dropped = recipe.make_demos(cfg, classifier, episodes=episode)
    assert not dropped["next", "reward"].any()
    assert dropped["next", "truncated"][-1].item()


def test_hil_serl_trusted_demos_keep_supplied_rewards():
    directory, recipe = _recipe_utils("hil_serl")
    cfg = OmegaConf.load(directory / "config.yaml")
    cfg.demos.trust_success = True
    classifier = recipe.SuccessClassifier(4, threshold=0.0)
    episode = TensorDict(
        {
            "observation": torch.zeros(2, 4),
            "action": torch.zeros(2, 2),
            ("next", "observation"): torch.zeros(2, 4),
            ("next", "success"): torch.tensor([[False], [True]]),
        },
        [2],
    )
    demos = recipe.make_demos(cfg, classifier, episodes=episode)
    assert demos["next", "reward"].flatten().tolist() == [0.0, 1.0]
    assert demos["next", "terminated"].flatten().tolist() == [False, True]
    assert demos["label", "checked"].all()
    assert ("next", "reward") not in episode.keys(True)
    cfg.demos.cut = "classifier"
    with pytest.raises(ValueError, match="demos.cut=simulator"):
        recipe.make_demos(cfg, classifier, episodes=episode)


def test_hil_serl_custom_environment_and_demos(tmp_path):
    directory, recipe = _recipe_utils("hil_serl")
    cfg = OmegaConf.load(directory / "config.yaml")
    cfg.env.observation_key = ["observation", "state"]
    cfg.env.action_key = "command"
    cfg.env.success_key = "reached"
    cfg.intervention.enabled = False

    def factory():
        return TransformedEnv(
            ToyVLAEnv(action_dim=2, state_dim=4, success_steps=2),
            RenameTransform(["success"], ["reached"], ["action"], ["command"]),
        )

    env = recipe.make_env(cfg, env_factory=factory)
    try:
        actor = TensorDictModule(lambda obs: obs[..., 2:], ["observation"], ["action"])
        trajectory = env.rollout(5, policy=recipe.make_policy(actor, cfg))
        torch.testing.assert_close(
            trajectory["next", "reward"], torch.tensor([[0.0], [1.0]])
        )
        torch.testing.assert_close(
            trajectory["next", "observation"][:, :2], trajectory["action"]
        )
        assert not trajectory["intervention"].any()
        demo = recipe.make_demos(cfg, episodes=trajectory, env=env)
        torch.testing.assert_close(demo["next", "reward"], trajectory["next", "reward"])
        cfg.demos.format = "tensordict"
        cfg.demos.path = str(tmp_path / "episodes")
        demo.select(
            "observation", "action", ("next", "observation"), ("next", "success")
        ).memmap(cfg.demos.path)
        restored = recipe.make_demos(cfg, env=env)
        torch.testing.assert_close(restored["action"], trajectory["action"])
        trajectory["action"][0, 0] = 2
        with pytest.raises(ValueError, match="outside"):
            recipe.make_demos(cfg, episodes=trajectory, env=env)
    finally:
        env.close()


@pytest.mark.parametrize("fmt,suffix", [("torch_export", ".pt2"), ("onnx", ".onnx")])
def test_hil_serl_export_deterministic_actor(tmp_path, fmt, suffix):
    if fmt == "onnx":
        pytest.importorskip("onnxscript")
        runtime = pytest.importorskip("onnxruntime")
    directory, recipe = _recipe_utils("hil_serl")
    cfg = OmegaConf.load(directory / "config.yaml")
    cfg.env.factory = {
        "_target_": "torchrl.envs.ToyVLAEnv",
        "action_dim": 2,
        "state_dim": 4,
        "success_steps": 2,
    }
    cfg.env.observation_key = ["observation", "state"]
    env = recipe.make_env(cfg)
    try:
        actor, _ = recipe.make_sac_agent(cfg, env, "cpu")
        path = tmp_path / ("policy" + suffix)
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            obs = env.reset()["observation"]
            expected = actor(TensorDict(observation=obs, batch_size=[]))["action"]
        recipe._export_actor(actor, env, "cpu", path, fmt)
        if fmt == "onnx":
            session = runtime.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            action = torch.from_numpy(
                session.run(["action"], {"observation": obs.numpy()})[0]
            )
        else:
            action = torch.export.load(path).module()(observation=obs)
        torch.testing.assert_close(action, expected, atol=1e-5, rtol=1e-5)
        specs = json.loads(path.with_suffix(suffix + ".json").read_text())
        assert specs["observation"]["shape"] == [4]
        assert specs["action"]["low"] == [-1.0, -1.0]
        assert actor.training
    finally:
        env.close()


def test_hil_serl_async_collector_seed():
    directory, recipe = _recipe_utils("hil_serl")
    cfg = OmegaConf.load(directory / "config.yaml")
    cfg.collector.async_collection = True
    cfg.collector.total_frames = cfg.collector.frames_per_batch = 4

    def actions(seed):
        cfg.env.seed = seed
        collector = recipe.make_collector(cfg, policy=None, device="cpu")
        try:
            return next(iter(collector))["action"].clone()
        finally:
            collector.shutdown()

    first = actions(7)
    torch.testing.assert_close(first, actions(7))
    assert not torch.equal(first, actions(8))


def test_hil_serl_recorded_transition(tmp_path):
    h5py = pytest.importorskip("h5py")
    directory, recipe = _recipe_utils("hil_serl")
    cfg = OmegaConf.load(directory / "config.yaml")
    action = torch.tensor([[0.1, -0.2, 0.3, 0.5, -0.6, 0.7, -1.0]])
    env = recipe.make_env(cfg)
    try:
        start = env.reset()
        following = env.step(start.clone().set("action", action[0]))["next"]
    finally:
        env.close()
    path = tmp_path / "lift.hdf5"
    with h5py.File(path, "w") as f:
        demo = f.create_group("data/demo_0")
        for name, td in (("obs", start), ("next_obs", following)):
            parts = td["observation"].split([10, 3, 4, 2])
            for key, observation in zip(recipe.DEMO_OBS_KEYS, parts):
                demo[f"{name}/{key}"] = observation[None].numpy()
        demo["actions"] = action.numpy()
        demo["rewards"] = following["success"].numpy()
    recorded = recipe.load_demos(path, 1)
    replay_env = recipe.make_env(cfg)
    try:
        reset = replay_env.reset()
        torch.testing.assert_close(reset["observation"], recorded["observation"][0])
        result = replay_env.step(reset.set("action", recorded["action"][0]))
        torch.testing.assert_close(
            result["next", "observation"], recorded["next", "observation"][0]
        )
    finally:
        replay_env.close()


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("obs/object", torch.full((2, 10), torch.nan)),
        ("next_obs/robot0_eef_pos", torch.zeros(2, 4)),
        ("actions", torch.zeros(1, 7)),
        ("actions", torch.full((2, 7), 1.01)),
        ("actions", torch.full((2, 7), torch.nan)),
        ("rewards", torch.tensor([1.0, -1.0])),
        ("rewards", torch.tensor([1.0, torch.nan])),
    ],
)
def test_hil_serl_rejects_invalid_demos(tmp_path, key, invalid):
    h5py = pytest.importorskip("h5py")
    _, recipe = _recipe_utils("hil_serl")
    path = tmp_path / "invalid.hdf5"
    with h5py.File(path, "w") as f:
        demo = f.create_group("data/demo_0")
        for name, width in zip(recipe.DEMO_OBS_KEYS, (10, 3, 4, 2)):
            for group in ("obs", "next_obs"):
                demo[f"{group}/{name}"] = torch.zeros(2, width).numpy()
        demo["actions"] = torch.zeros(2, 7).numpy()
        demo["rewards"] = [1.0, 0.0]
        del demo[key]
        demo[key] = invalid.numpy()
    with pytest.raises(ValueError, match=key):
        recipe.load_demos(path, 1)


def test_hil_serl_evaluation_distinguishes_early_claims_and_drops():
    _, recipe = _recipe_utils("hil_serl")
    # An early claim before a sustained lift and drop, a short lift at
    # the horizon, a missed lift, and a false claim without a lift.
    truth = torch.tensor(
        [[0] + [1] * 10 + [0], [0] * 3 + [1] * 9, [0] * 11 + [1], [0] * 12],
        dtype=torch.bool,
    )
    predicted = truth.clone()
    predicted[0, 0] = True
    predicted[2, -1] = False
    predicted[3, -1] = True
    episodes = TensorDict(
        {
            ("next", "success"): truth.unsqueeze(-1),
            ("next", "observation"): predicted.unsqueeze(-1),
        },
        [4, 12],
    )

    class RecordedClaims:
        in_key = "observation"

        def __call__(self, observation):
            return observation.float(), observation

    rollouts = iter(episodes)
    env = SimpleNamespace(rollout=lambda *args, **kwargs: next(rollouts))
    result = recipe.evaluate(env, None, 4, 12, classifier=RecordedClaims())
    assert result.to_dict() == pytest.approx(
        {
            "success": 0.75,
            "length": 7.5,
            "predicted_success": 0.75,
            "success_at_first_claim": 0.25,
            "premature_termination": 0.5,
            "sustained_success": 0.25,
            "terminal_success": 0.5,
            "lost_after_claim": 0.0,
        }
    )


def test_hil_serl_interruption_skips_final_evaluation(tmp_path):
    directory, _ = _recipe_utils("hil_serl")
    # Interrupt the real trainer after setup so its shutdown hooks run.
    script = """
import runpy
from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer
train = OfflineToOnlineTrainer.train

def interrupt(batch):
    raise KeyboardInterrupt("interrupted batch")

def interrupted_train(self):
    self.register_op("batch_process", interrupt)
    train(self)

OfflineToOnlineTrainer.train = interrupted_train
runpy.run_path("hil_serl.py", run_name="__main__")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "method=oracle",
            "network.device=cpu",
            "compile.compile=false",
            "env.max_steps=2",
            "demos.num_demos=1",
            "collector.total_frames=2",
            "collector.frames_per_batch=2",
            "replay.demo_capacity=8",
            "replay.online_capacity=8",
            "logger.final_eval_episodes=1",
            f"logger.log_dir={tmp_path}",
            f"hydra.run.dir={tmp_path}/hydra",
        ],
        cwd=directory,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "interrupted batch" in result.stderr
    assert not list(tmp_path.rglob("final/success.csv"))


def test_hil_serl_demo_boundaries(tmp_path):
    h5py = pytest.importorskip("h5py")
    _, recipe = _recipe_utils("hil_serl")
    path = tmp_path / "mixed.hdf5"
    with h5py.File(path, "w") as f:
        for i, success in enumerate(([0, 1, 0], [0, 0, 0])):
            demo = f.create_group(f"data/demo_{i}")
            for key, width in zip(recipe.DEMO_OBS_KEYS, (10, 3, 4, 2)):
                for group in ("obs", "next_obs"):
                    demo[f"{group}/{key}"] = torch.zeros(3, width).numpy()
            demo["actions"] = torch.zeros(3, 7).numpy()
            demo["rewards"] = success

    oracle = recipe.load_demos(path, 2)["next"]
    assert oracle["terminated"].flatten().tolist() == [False, True, False, False, False]
    assert oracle["truncated"].flatten().tolist() == [False, False, False, False, True]
    assert oracle["done"].flatten().tolist() == [False, True, False, False, True]

    # The simulator still cuts the first demo, even if the reward model misses the lift.
    classifier = recipe.SuccessClassifier(19, threshold=1.0)
    missed = recipe.load_demos(path, 2, classifier=classifier)["next"]
    assert not missed["terminated"].any()
    torch.testing.assert_close(missed["truncated"], oracle["done"])
    torch.testing.assert_close(missed["done"], oracle["done"])

    # A false success inside a retained demo must be reversible at the next refit.
    early = recipe.load_demos(
        path, 2, classifier=recipe.SuccessClassifier(19, threshold=0.0)
    )
    assert early["next", "terminated"].all()
    torch.testing.assert_close(early["label", "boundary"], oracle["done"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_fql_evaluation(fql_recipe, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    directory, recipe = fql_recipe
    cfg = OmegaConf.load(directory / "config.yaml")
    cfg.device = device
    cfg.dataset.name = None
    cfg.dataset.random_frames = 8
    cfg.env.max_episode_steps = 4
    cfg.evaluation.episodes = 2
    cfg.network.width = 8
    cfg.network.depth = 1
    _, env, eval_env = recipe.make_data_and_envs(cfg)
    policy, _, _ = recipe.make_agent(cfg, env, torch.device(device))
    try:
        eval_env.set_seed(12)
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
        expected = torch.stack(
            [
                eval_env.rollout(4, policy, auto_cast_to_device=True)[
                    "next", "reward"
                ].sum()
                for _ in range(2)
            ]
        ).mean()
        eval_env.set_seed(12)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)
        metrics = recipe.evaluate(policy, eval_env, cfg)
        torch.testing.assert_close(metrics["evaluation/return"], expected)
        assert torch.equal(torch.get_rng_state(), cpu_state)
        if cuda_state is not None:
            assert torch.equal(torch.cuda.get_rng_state(), cuda_state)
        stop = SimpleNamespace(requested=False)

        def request_stop(module, args, result):
            stop.requested = True

        handle = policy.register_forward_hook(request_stop)
        try:
            assert not recipe.evaluate(policy, eval_env, cfg, stop=stop).keys()
        finally:
            handle.remove()
    finally:
        env.close()
        eval_env.close()


def fql_command(directory, output, *overrides):
    return [
        sys.executable,
        str(directory / "fql.py"),
        "device=cpu",
        "dataset.name=null",
        "dataset.random_frames=16",
        "network.width=8",
        "network.depth=1",
        "optim.batch_size=4",
        "optim.offline_steps=3",
        "evaluation.interval=3",
        "evaluation.episodes=1",
        "env.max_episode_steps=2",
        "log_interval=1",
        f"hydra.run.dir={output}",
        *overrides,
    ]


def test_fql_checkpoint_resume(fql_recipe, tmp_path):
    directory, _ = fql_recipe
    uninterrupted, resumed = tmp_path / "full", tmp_path / "resumed"
    for output, overrides in (
        (uninterrupted, ()),
        (resumed, ("optim.offline_steps=1",)),
        (resumed, (f"resume={resumed / 'checkpoints'}",)),
    ):
        result = subprocess.run(
            fql_command(directory, output, *overrides),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    full_path = resolve_checkpoint_path(uninterrupted / "checkpoints")
    resumed_path = resolve_checkpoint_path(resumed / "checkpoints")
    for path in (full_path, resumed_path):
        assert Checkpoint.manifest(path)["metadata"]["optim_steps"] == 3
        optimizer = Checkpoint.read_component(path, "optimizer")
        assert {int(state["step"]) for state in optimizer["state"].values()} == {3}
    full_weights = TensorDict(Checkpoint.read_component(full_path, "loss_module"), [])
    resumed_weights = TensorDict(
        Checkpoint.read_component(resumed_path, "loss_module"), []
    )
    torch.testing.assert_close(full_weights, resumed_weights, rtol=0, atol=0)
    steps = [
        int(line.split(",")[0])
        for line in (resumed / "fql/scalars/training/loss_actor.csv")
        .read_text()
        .splitlines()
    ]
    assert steps == [1, 2, 3]


def test_fql_interruption_checkpoint(fql_recipe, tmp_path):
    directory, _ = fql_recipe
    output = tmp_path / "interrupted"
    with (tmp_path / "recipe.log").open("w") as log:
        process = subprocess.Popen(
            fql_command(directory, output, "optim.offline_steps=100000"),
            stdout=log,
            stderr=log,
        )
        try:
            scalar = output / "fql/scalars/training/loss_actor.csv"
            deadline = time.monotonic() + 30
            while not scalar.exists():
                assert process.poll() is None, (tmp_path / "recipe.log").read_text()
                assert time.monotonic() < deadline, "Training produced no scalar logs"
                time.sleep(0.05)
            process.terminate()
            assert process.wait(timeout=30) == 130, (
                tmp_path / "recipe.log"
            ).read_text()
            checkpoint = resolve_checkpoint_path(output / "checkpoints")
            step = Checkpoint.manifest(checkpoint)["metadata"]["optim_steps"]
            assert 0 < step < 100000
            optimizer = Checkpoint.read_component(checkpoint, "optimizer")
            assert {int(state["step"]) for state in optimizer["state"].values()} == {
                step
            }
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
