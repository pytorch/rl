# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import copy
import importlib.util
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
from torchrl.data import Bounded, Unbounded
from torchrl.envs import GymEnv
from torchrl.envs.libs.gym import set_gym_backend
from torchrl.modules.models.decision_transformer import (
    _DecoupledDT,
    DecisionTransformer,
)
from torchrl.objectives import DTLoss

# Check that we're using the new behavior
assert (
    not composite_lp_aggregate()
), "Composite LP must be set to False. Run this test with COMPOSITE_LP_AGGREGATE=0"

_has_transformers = importlib.util.find_spec("transformers") is not None

commands = {
    "ddt": """python sota-implementations/decision_transformer/ddt.py checkpoint=$SOTA_LOG_DIR/policy.pt hydra.run.dir=$SOTA_LOG_DIR/ddt""",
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
    if algo == "ddt" and not _has_transformers:
        pytest.skip("DDT requires transformers")
    dataset_id = _OFFLINE_DATASETS.get(algo)
    if dataset_id is not None:
        monkeypatch.setenv("HOME", str(tmp_path))
        _write_synthetic_d4rl_dataset(tmp_path, dataset_id)
    if algo in {"ddt", "ppo_mujoco", "sac", "fql", "transitive_rl"}:
        monkeypatch.setenv("SOTA_LOG_DIR", str(tmp_path))
    run_command(commands[algo])
    if algo == "ddt":
        state = torch.load(tmp_path / "policy.pt", weights_only=True)
        assert state["updates"] == state["scheduler_steps"] == 2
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


@pytest.fixture
def ddt_recipe():
    if not _has_transformers:
        pytest.skip("DDT requires transformers")
    directory = (
        Path(__file__).resolve().parents[4]
        / "sota-implementations"
        / "decision_transformer"
    )
    spec = importlib.util.spec_from_file_location(
        "ddt_utils", directory / "ddt_utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return directory, module


@pytest.fixture
def ddt_windows():
    torch.manual_seed(184)
    obs = torch.randn(4, 6, 3)
    valid = torch.ones(4, 6, 1, dtype=torch.bool)
    valid[0] = False
    valid[1, :2] = False
    return TensorDict(
        {
            "observation_cat": obs,
            "action_cat": obs[..., :1].tanh(),
            "return_to_go_cat": obs[..., 1:2],
            "is_init": torch.zeros_like(valid),
            ("collector", "mask"): valid,
        },
        [4, 6],
    )


def test_ddt_empty_update(ddt_recipe, ddt_windows):
    _, recipe = ddt_recipe
    batch = ddt_windows
    assert recipe._valid_windows(batch).shape == (3, 6)
    actor = TensorDictModule(
        _DecoupledDT(
            3,
            1,
            DecisionTransformer.DTConfig(n_embd=16, n_head=2, n_layer=1, n_inner=32),
        ),
        [
            "observation_cat",
            "action_cat",
            "return_to_go_cat",
            ("collector", "mask"),
            "is_init",
        ],
        ["action"],
    ).train()
    loss = DTLoss(actor, loss_function="l2")
    loss.set_keys(action_target="action_cat")
    optimizer = torch.optim.Adam(loss.parameters(), lr=0.001, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
    torch.manual_seed(123)
    valid = batch["collector", "mask"].squeeze(-1)
    expected = (
        (actor(batch.copy())["action"][valid] - batch["action_cat"][valid])
        .square()
        .mean()
    )
    batch["shifted_valid"] = valid.clone()
    torch.manual_seed(123)
    value = recipe._update(batch, loss, optimizer, schedule, 0.25)
    torch.testing.assert_close(value, expected)
    assert schedule.last_epoch == 1 and optimizer.state
    assert any(state["exp_avg"].abs().sum() > 0 for state in optimizer.state.values())
    before = copy.deepcopy(
        (actor.state_dict(), optimizer.state_dict(), schedule.state_dict())
    )
    conflict = batch.clone()
    conflict["shifted_valid"] = torch.zeros_like(batch["is_init"])
    with pytest.raises(ValueError, match="shifted_valid"):
        recipe._update(conflict, loss, optimizer, schedule, 0.25)
    assert recipe._update(batch[:1], loss, optimizer, schedule, 0.25) is None
    torch.testing.assert_close(
        (actor.state_dict(), optimizer.state_dict(), schedule.state_dict()),
        before,
        rtol=0,
        atol=0,
    )


def test_ddt_invalid_windows(ddt_recipe, ddt_windows):
    _, recipe = ddt_recipe
    for key, value, reason in [
        ("shifted_valid", torch.zeros(4, 6, 1, dtype=torch.bool), "shifted_valid"),
        ("shifted_valid", ddt_windows["collector", "mask"].float(), "shifted_valid"),
        (
            "shifted_valid",
            ddt_windows["collector", "mask"].expand(4, 6, 2),
            "shifted_valid",
        ),
        ("action_cat", torch.full((4, 6, 1), float("nan")), "finite"),
        ("action_cat", torch.full((4, 6, 1), 2.0), "Normalize"),
        ("return_to_go_cat", torch.ones(4, 6, 2), "one return"),
        (("collector", "mask"), torch.ones(4, 6, 1), "boolean"),
        ("is_init", torch.ones(4, 6, 1, dtype=torch.bool), "valid step"),
    ]:
        data = ddt_windows.clone()
        data[key] = value
        with pytest.raises(ValueError, match=reason):
            recipe._valid_windows(data)


def test_ddt_saturated_actions(ddt_recipe):
    _, recipe = ddt_recipe
    spec = Bounded(torch.tensor([0.1, -0.3]), torch.tensor([0.3, -0.1]), shape=(2,))

    class Saturated(torch.nn.Module):
        def forward(self, observation, action, target, valid, starts):
            return observation

    prefix = recipe._Prefix(
        Saturated(), {"loc": 0.0, "scale": 1.0, "return_scale": 1.0}, spec
    )
    prediction = torch.tensor([[-1.0, 1.0]])
    args = (torch.zeros_like(prediction), torch.ones(1, 1), torch.zeros(1))
    action = prefix(prediction, *args)
    assert spec.is_in(action)
    torch.testing.assert_close(
        action, torch.stack([spec.low[0], spec.high[1]]), rtol=0, atol=0
    )
    for value in (torch.inf, -torch.inf, torch.nan):
        with pytest.raises(FloatingPointError, match="Non-finite DDT action"):
            prefix(prediction.fill_(value), *args)


def test_ddt_quantized_history(ddt_recipe):
    _, recipe = ddt_recipe
    step = torch.finfo(torch.float32).eps
    low = torch.tensor([1, -1 - step, 1, -1, -1e20, 0.1])
    high = torch.tensor([1 + step, -1, 1 + 3 * step, 1, 0.1, 1e20])
    spec = Bounded(low, high, shape=low.shape)

    class Echo(torch.nn.Module):
        def forward(self, observation, action, target, valid, starts):
            self.history = action
            return observation

    model = Echo()
    prefix = recipe._Prefix(
        model, {"loc": 0.0, "scale": 1.0, "return_scale": 1.0}, spec
    )
    previous = torch.stack([low, low, high])
    for value, expected in [(-1, low), (1, high)]:
        action = prefix(
            torch.full_like(previous, value),
            previous,
            torch.zeros(3, 1),
            torch.tensor([2]),
        )
        torch.testing.assert_close(action, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.history[0], -torch.ones_like(low))
        torch.testing.assert_close(model.history[1], torch.ones_like(low))
        assert not model.history[-1].any()

    # The first two dimensions have no representable interior action.
    prediction = torch.full_like(previous, 0.25)
    action = prefix(prediction, previous, torch.zeros(3, 1), torch.tensor([2]))
    expected = (low.double() * 0.375 + high.double() * 0.625).float()
    torch.testing.assert_close(action, expected, atol=0, rtol=0)
    previous[-1] = action
    prefix(prediction, previous, torch.zeros(3, 1), torch.tensor([1]))
    reference = 2 * (action.double() - low) / (high.double() - low) - 1
    torch.testing.assert_close(model.history[1], reference.float(), atol=0, rtol=0)
    assert not model.history[[0, 2]].any()


def test_ddt_episode_windows(ddt_recipe):
    _, recipe = ddt_recipe
    steps = torch.arange(5, dtype=torch.float32)[:, None]
    episode = TensorDict(
        {
            "observation": steps,
            "action": -steps / 4,
            ("next", "reward"): steps + 1,
            ("next", "done"): steps == 4,
        },
        [5],
    )
    windows = recipe._episode_windows(episode, context=2, return_scale=0.5)
    assert windows["return_to_go_cat"].flatten().tolist() == [7.5, 7, 6, 4.5]
    assert windows["is_init"].flatten().tolist() == [True, False, False, False]
    assert windows["collector", "mask"].all()
    torch.testing.assert_close(windows["observation_cat"].flatten(), steps[:4, 0])
    torch.testing.assert_close(windows["action_cat"].flatten(), -steps[:4, 0] / 4)
    for index in (1, 4):
        broken = episode.clone()
        broken["next", "done"][index].logical_not_()
        with pytest.raises(ValueError, match="last transition"):
            recipe._episode_windows(broken, context=2, return_scale=0.5)


def test_ddt_offline_rollout(ddt_recipe, ddt_windows, tmp_path):
    directory, recipe = ddt_recipe
    checkpoint = tmp_path / "ddt.pt"
    args = [
        sys.executable,
        str(directory / "ddt.py"),
        f"checkpoint={checkpoint}",
        f"hydra.run.dir={tmp_path}",
        "normalization.loc=[1,2,3]",
        "normalization.scale=[2,3,4]",
        "normalization.return_scale=2.0",
        "loss.loss_function=l1",
    ]
    ddt_windows[:1].clone().memmap_(tmp_path / "empty")
    failed = subprocess.run(
        [*args, f"windows={tmp_path}/empty"], capture_output=True, text=True
    )
    assert (
        failed.returncode
        and "No valid steps" in failed.stderr
        and not checkpoint.exists()
    )
    ddt_windows.memmap_(tmp_path / "mixed")
    trained = subprocess.run(
        [*args, f"windows={tmp_path}/mixed"], capture_output=True, text=True, check=True
    )
    assert "Update 2, l1" in trained.stdout + trained.stderr
    state = torch.load(checkpoint, weights_only=True)
    assert state["updates"] == state["scheduler_steps"] == 2
    for obs_dtype, act_dtype, key in [
        (torch.float32, torch.float64, "action"),
        (torch.float32, torch.int64, "action"),
        (torch.float64, torch.float32, "observation"),
    ]:
        incompatible = SimpleNamespace(
            observation_spec_unbatched={"observation": Unbounded(3, dtype=obs_dtype)},
            action_spec_unbatched=Bounded(-2, 2, (1,), dtype=act_dtype),
        )
        with pytest.raises(TypeError, match=f"float32 {key}"):
            recipe._restore(checkpoint, incompatible, target=9.0, context=3)
    reference = _DecoupledDT(3, 1, state["config"]).eval()
    reference.load_state_dict(state["weights"])
    with set_gym_backend("gymnasium"):
        base = GymEnv("Pendulum-v1", max_episode_steps=5, device="cpu")
    # The last two finite targets exceed the reset and scaled ranges respectively.
    for target in (float("nan"), float("inf"), -float("inf"), 3.4028235e38, 2e38):
        with pytest.raises(ValueError, match="target.*float32"):
            recipe._restore(checkpoint, base, target=target, context=3)
    env, policy = recipe._restore(checkpoint, base, target=9.0, context=3)
    env.set_seed(62)
    try:
        with torch.no_grad():
            traj = env.rollout(9, policy, break_when_any_done=False)
            invalid = env.reset()
            invalid["targets"].fill_(float("nan"))
            with pytest.raises(FloatingPointError, match="Non-finite DDT action"):
                policy(invalid)
    finally:
        env.close()
    assert traj["ddt_step"].flatten().tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3]
    assert traj["next", "reward"].abs().sum() > 0
    for t in range(9):
        reset = 0 if t < 5 else 5
        start = max(reset, t - 2)
        obs = traj["observation"][start : t + 1]
        torch.testing.assert_close(traj["obs_history"][t, -len(obs) :], obs)
        history = traj["action"][start:t] / 2
        if t > start:
            torch.testing.assert_close(
                traj["previous_actions"][t, -len(history) :], 2 * history
            )
        acts = torch.cat((history, history.new_zeros(1, 1)))
        rewards = traj["next", "reward"][reset:t]
        targets = (
            9 - torch.cat((rewards.new_zeros(1, 1), rewards.cumsum(0)))[start - reset :]
        )
        torch.testing.assert_close(traj["targets"][t, -len(obs) :], targets)
        valid = torch.ones(len(obs), dtype=torch.bool)
        expected = reference(
            (obs - torch.tensor([1, 2, 3])) / torch.tensor([2, 3, 4]),
            acts,
            targets * 2.0,
            valid,
            ~valid,
        )
        torch.testing.assert_close(
            traj["action"][t], 2 * expected[-1], atol=2e-6, rtol=0
        )


@pytest.fixture
def fql_recipe():
    directory = Path(__file__).resolve().parents[4] / "sota-implementations" / "fql"
    spec = importlib.util.spec_from_file_location(
        "fql_recipe_utils", directory / "utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return directory, module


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
