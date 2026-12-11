# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Measure completed Pendulum collection or DDPG iterations in a fresh process.

For the same initial policy on both devices, use --save-weights on the first
CUDA run and pass --load-weights on MPS. Weight fitting is outside the timer.

    python benchmarks/ad_hoc/bench_compiled_pendulum.py graph --device cuda:0 --save-weights actor.pt
    python benchmarks/ad_hoc/bench_compiled_pendulum.py rollout --device mps --load-weights actor.pt --buffer-limit 24 --ddpg
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from pathlib import Path

import torch
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl import timeit
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.envs import (
    CatTensors,
    Compose,
    EnvBase,
    PendulumEnv,
    TransformedEnv,
    UnsqueezeTransform,
)
from torchrl.modules import MLP, ValueOperator
from torchrl.objectives import DDPGLoss, SoftUpdate


class TimedPendulum(EnvBase):
    """Run native autoresets every 32 to 63 steps, depending on the lane."""

    def __init__(self, device, lanes):
        super().__init__(device=device, batch_size=[lanes])
        base = PendulumEnv(seed=0, device=device)
        self.observation_spec = base.full_observation_spec.expand(lanes).clone()
        self.state_spec = self.observation_spec.clone()
        self.action_spec = base.full_action_spec.expand(lanes).clone()
        self.reward_spec = base.full_reward_spec.expand(lanes).clone()
        lane = torch.arange(lanes, device=device)
        self.register_buffer("limit", 32 + lane.remainder(32))
        self.register_buffer("elapsed", torch.zeros_like(lane))
        self.register_buffer("initial_angle", (lane + 0.5) * (6.0 / lanes) - 3.0)

    def _set_seed(self, seed):
        return seed

    def _reset(self, tensordict=None, **kwargs):
        self.elapsed.zero_()
        td = PendulumEnv.gen_params(
            batch_size=self.batch_size, device=self.initial_angle.device
        )
        td["th"] = self.initial_angle.clone()
        td["thdot"] = torch.zeros_like(self.initial_angle)
        return td

    def _step(self, td):
        successor = PendulumEnv._step(td)
        elapsed = self.elapsed + 1
        end = elapsed == self.limit
        self.elapsed.copy_(torch.where(end, 0, elapsed))
        successor["done"] = successor["terminated"] = end.unsqueeze(-1)
        successor["th"] = torch.where(end, self.initial_angle, successor["th"])
        successor["thdot"] = torch.where(end, 0.0, successor["thdot"])
        return successor


def make_policy(args):
    torch.manual_seed(237)
    with torch.device(args.device):
        model = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Hardtanh(-2, 2),
        )
    if args.load_weights:
        model.load_state_dict(
            torch.load(args.load_weights, map_location=args.device, weights_only=True)
        )
    else:
        x = torch.rand((1024, 2), device=args.device) * 2 - 1
        x[:, 0] *= torch.pi
        x[:, 1] *= 8
        y = (-x[:, 0].sin() - 0.25 * x[:, 1]).clamp(-2, 2).unsqueeze(-1)
        opt = torch.optim.Adam(model.parameters(), lr=0.005)
        for _ in range(64):
            opt.zero_grad()
            (model(x) - y).square().mean().backward()
            opt.step()
    if args.save_weights:
        torch.save(model.state_dict(), args.save_weights)
    return TensorDictModule(model.eval(), ["observation"], ["action"])


def run(args):
    device = args.device
    frames = 256 * 16
    policy = make_policy(args)
    replay = None
    if args.ddpg:
        critic = ValueOperator(
            MLP(3, 1, num_cells=[64, 64], device=device),
            in_keys=["observation", "action"],
        )
        collector_policy = copy.deepcopy(policy)
        objective = DDPGLoss(policy, critic)
        updater = SoftUpdate(objective, eps=0.995)
        optimizer = torch.optim.Adam(objective.parameters(), lr=1e-4)
        replay = ReplayBuffer(
            storage=LazyTensorStorage(frames * 8, ndim=2, device=device), batch_size=256
        )
    else:
        collector_policy = policy
    env = TransformedEnv(
        TimedPendulum(device, 256),
        Compose(
            UnsqueezeTransform(
                -1, in_keys=["th", "thdot"], out_keys=["angle", "velocity"]
            ),
            CatTensors(in_keys=["angle", "velocity"], out_key="observation"),
        ),
    )
    env._torchrl_native_autoreset = True
    options = {}
    if device.type == "cuda":
        options["triton.cudagraphs"] = args.mode == "graph"
    if args.buffer_limit is not None:
        options["max_fusion_unique_io_buffers"] = args.buffer_limit
    if args.mode == "separate":
        env.compile(warmup=1 if args.ddpg else None, fullgraph=True, options=options)
    collector = Collector(
        env,
        collector_policy,
        device=device,
        frames_per_batch=frames,
        total_frames=-1,
        trust_policy=True,
        auto_register_policy_transforms=False,
        compile_policy={"options": options} if args.mode == "separate" else False,
        compile_rollout=(
            {"chunk_size": args.chunk_size, "fullgraph": True, "options": options}
            if args.mode in ("graph", "rollout")
            else False
        ),
        replay_buffer=replay,
        replay_write_mode="rollout" if args.ddpg else None,
    )
    samples = []
    try:
        iterator = iter(collector)
        torch.accelerator.synchronize(device)
        for index in range(8 + args.batches):
            if index == 8:
                window = timeit("steady state").start()
            timer = timeit("batch").start()
            next(iterator)
            if args.ddpg:
                sample = replay.sample()
                # Native autoreset omits terminal observations. TD(0) masks the
                # bootstrap at termination, but the critic still needs finite inputs.
                sample["next", "observation"] = torch.where(
                    sample["next", "terminated"], 0.0, sample["next", "observation"]
                )
                losses = objective(sample)
                optimizer.zero_grad()
                (losses["loss_actor"] + losses["loss_value"]).backward()
                optimizer.step()
                updater.step()
                collector.update_policy_weights_(objective.actor_network_params)
            torch.accelerator.synchronize(device)
            elapsed = timer.elapsed()
            if index == 0:
                first = elapsed
            if index >= 8:
                samples.append(elapsed)
        duration = window.elapsed()
    finally:
        collector.shutdown()
    quantiles = statistics.quantiles(samples, n=100, method="inclusive")
    return {
        "device": str(device),
        "mode": args.mode,
        "ddpg": args.ddpg,
        "frames_per_batch": frames,
        "first_s": first,
        "median_s": statistics.median(samples),
        "p95_s": quantiles[94],
        "p99_s": quantiles[98],
        "transitions_per_second": frames * len(samples) / duration,
        "samples_s": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["eager", "separate", "rollout", "graph"])
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--ddpg", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=300)
    parser.add_argument("--buffer-limit", type=int)
    parser.add_argument("--load-weights", type=Path)
    parser.add_argument("--save-weights", type=Path)
    args = parser.parse_args()
    if args.batches < 2 or args.device.type not in ("cuda", "mps"):
        parser.error("specify at least two measured batches and a CUDA or MPS device")
    if args.mode == "graph" and args.device.type != "cuda":
        parser.error("graph mode requires CUDA")
    print(json.dumps(run(args), indent=2))
