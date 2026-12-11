# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Check compiled collection, replay wraparound and repeated learner weight updates.

Run from a TorchRL checkout with its dependencies installed. For example:

    python benchmarks/ad_hoc/bench_collector_rollout_stress.py --device cuda:0 --cudagraphs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl import timeit
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.testing.mocking_classes import _MaskedResetCountingEnv


class CounterPolicy(nn.Module):
    """A trainable threshold policy whose binary action increments the environment."""

    def __init__(self, device):
        super().__init__()
        self.bias = nn.Parameter(torch.ones((), device=device))

    def score(self, observation):
        return observation.float() / 32 + self.bias

    def forward(self, observation):
        return self.score(observation) > 0


def make_collector(
    device, lanes, steps, batches, *, compile_rollout=False, replay=None
):
    limits = torch.arange(lanes, device=device).remainder(7).add(2).unsqueeze(-1)
    return Collector(
        _MaskedResetCountingEnv(max_steps=limits, batch_size=[lanes], device=device),
        TensorDictModule(CounterPolicy(device), ["observation"], ["action"]),
        device=device,
        frames_per_batch=lanes * steps,
        total_frames=lanes * steps * batches,
        replay_buffer=replay,
        replay_write_mode="rollout" if replay is not None else None,
        compile_rollout=compile_rollout,
        trust_policy=True,
        auto_register_policy_transforms=False,
    )


def run(args):
    torch.manual_seed(237)
    batch_size = args.lanes * args.steps
    replay = ReplayBuffer(
        storage=LazyTensorStorage(
            batch_size * args.ring_batches, ndim=2, device=args.device
        ),
        batch_size=64,
    )
    options = {}
    if args.device.type == "cuda":
        options["triton.cudagraphs"] = args.cudagraphs
    if args.buffer_limit is not None:
        options["max_fusion_unique_io_buffers"] = args.buffer_limit
    learner = TensorDictModule(CounterPolicy(args.device), ["observation"], ["action"])
    optimizer = torch.optim.SGD(learner.parameters(), lr=0.5)
    reference = make_collector("cpu", args.lanes, args.steps, args.batches)
    ends = 0
    try:
        compiled = make_collector(
            args.device,
            args.lanes,
            args.steps,
            args.batches,
            compile_rollout={
                "fullgraph": True,
                "chunk_size": args.chunk_size,
                "options": options,
            },
            replay=replay,
        )
        try:
            timer = timeit("collector stress").start()
            count = 0
            for index, (written, expected) in enumerate(
                zip(compiled, reference, strict=True)
            ):
                assert written is None
                start = (index % args.ring_batches) * args.steps
                # ReplayBuffer exposes its two-dimensional contents as [lane, time].
                actual = replay[:, start : start + args.steps].cpu()
                assert actual.batch_size == expected.batch_size
                actual_keys = set(actual.keys(True, True))
                expected_keys = set(expected.keys(True, True))
                assert actual_keys == expected_keys, actual_keys ^ expected_keys
                for key in expected.keys(True, True):
                    torch.testing.assert_close(
                        actual[key], expected[key], atol=0, rtol=0
                    )
                # Independent check: the preceding SGD step flips the action in every lane.
                assert (actual["action"] == (index % 2 == 0)).all()
                ends += actual["next", "done"].sum().item()
                count += actual.numel()
                assert len(replay) == min(index + 1, args.ring_batches) * batch_size
                if index + 1 < args.batches:
                    observation = replay.sample()["observation"]
                    target = -1 if index % 2 == 0 else 1
                    loss = (learner.module.score(observation) - target).square().mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    weights = TensorDict.from_module(learner)
                    compiled.update_policy_weights_(weights)
                    reference.update_policy_weights_(weights.cpu())
            duration = timer.elapsed()
        finally:
            compiled.shutdown()
    finally:
        reference.shutdown()
    assert count == batch_size * args.batches
    periods = 3 + torch.arange(args.lanes).remainder(7)
    active_steps = ((args.batches + 1) // 2) * args.steps
    assert ends == (active_steps // periods).sum().item()
    return {
        "device": str(args.device),
        "torch_version": torch.__version__,
        "chunk_size": args.chunk_size,
        "lanes": args.lanes,
        "steps": args.steps,
        "batches": args.batches,
        "checked_transitions": count,
        "checked_episode_ends": ends,
        "replay_capacity": len(replay),
        "updates": args.batches - 1,
        "elapsed_with_eager_oracle_s": duration,
        "compiler_options": options,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--lanes", type=int, default=256)
    parser.add_argument(
        "--steps", type=int, default=17, help="Steps per lane per batch."
    )
    parser.add_argument("--batches", type=int, default=256)
    parser.add_argument("--ring-batches", type=int, default=4)
    parser.add_argument("--cudagraphs", action="store_true")
    parser.add_argument(
        "--buffer-limit", type=int, help="Inductor fusion buffer limit."
    )
    parser.add_argument("--output", type=Path, help="Write results as JSON.")
    args = parser.parse_args()
    if (
        min(args.chunk_size, args.lanes, args.steps, args.batches, args.ring_batches)
        < 1
    ):
        parser.error("sizes and counts must be positive")
    if args.cudagraphs and args.device.type != "cuda":
        parser.error("--cudagraphs requires a CUDA device")
    result = json.dumps(run(args), indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)
