# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import gc
import importlib.util

import time

import pytest
import torch
from tensordict import set_list_to_stack
from tensordict.nn import TensorDictModuleBase
from torchrl import logger as torchrl_logger
from torchrl.collectors.llm import LLMCollector
from torchrl.collectors.llm.weight_update.vllm import vLLMUpdater
from torchrl.data import LazyStackStorage, ReplayBuffer
from torchrl.data.llm.history import History
from torchrl.envs import AsyncEnvPool, StepCounter
from torchrl.envs.llm import RetrieveKL
from torchrl.envs.llm.chat import ChatEnv
from torchrl.modules.llm import TransformersWrapper, vLLMWrapper
from torchrl.modules.llm.backends import make_vllm_worker
from torchrl.testing import DummyStrDataLoader
from torchrl.testing.mocking_classes import CountingEnv

_has_ray = importlib.util.find_spec("ray") is not None

_has_transformers = importlib.util.find_spec("transformers") is not None
_has_vllm = importlib.util.find_spec("vllm") is not None


@pytest.fixture(scope="module", autouse=True)
def set_list_to_stack_fixture():
    with set_list_to_stack(True):
        yield


@pytest.mark.skipif(not _has_transformers, reason="missing transformers dependencies")
@pytest.mark.skipif(not _has_vllm, reason="missing vllm dependencies")
class TestLLMCollector:
    @pytest.fixture(scope="module")
    def vllm_instance(self):
        try:
            import vllm
        except ImportError:
            pytest.skip(reason="missing vllm")

        llm_model = vllm.LLM("Qwen/Qwen2.5-0.5B", gpu_memory_utilization=0.4)
        tokenizer = llm_model.get_tokenizer()
        tokenizer.pad_token = tokenizer.eos_token
        yield llm_model
        # Cleanup
        del llm_model
        gc.collect()
        torch.cuda.empty_cache()

    @pytest.fixture(scope="module")
    def vllm_instance_opt(self):
        try:
            import vllm
        except ImportError:
            pytest.skip(reason="missing vllm")

        llm_model = vllm.LLM("Qwen/Qwen2.5-0.5B", gpu_memory_utilization=0.4)
        tokenizer = llm_model.get_tokenizer()
        tokenizer.pad_token = tokenizer.eos_token
        yield llm_model
        # Cleanup
        del llm_model
        gc.collect()
        torch.cuda.empty_cache()

    @pytest.fixture(scope="module")
    def transformers_instance(self):
        from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model = GPT2LMHeadModel(GPT2Config()).eval()
        # tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        # model = OPTModel(OPTConfig("facebook/opt-125m"))
        # tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        # model = OPTForCausalLM(OPTConfig())

        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        return model, tokenizer

    @pytest.mark.slow
    @pytest.mark.skip_if_nightly
    @pytest.mark.timeout(660)
    @pytest.mark.parametrize("rb,queue", [[True, False], [False, True], [False, False]])
    @pytest.mark.parametrize("total_steps", [1, 10, 20])
    def test_llm_collector_with_vllm(self, rb, queue, total_steps, vllm_instance):
        # NOTE: if VLLM fails with CUDA multiprocessing, try setting
        # `export VLLM_WORKER_MULTIPROC_METHOD=spawn`
        policy = vLLMWrapper(
            vllm_instance, generate_kwargs={"max_new_tokens": 20, "ignore_eos": True}
        )
        tokenizer = vllm_instance.get_tokenizer()
        self._run_collector_test(total_steps, rb, queue, policy, tokenizer)

    @pytest.mark.slow
    @pytest.mark.parametrize("rb,queue", [[True, False], [False, True], [False, False]])
    @pytest.mark.parametrize("total_steps", [1, 10, 20])
    def test_llm_collector_with_transformers(
        self, rb, queue, total_steps, transformers_instance
    ):
        model, tokenizer = transformers_instance
        policy = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            return_log_probs=True,
        )
        self._run_collector_test(total_steps, rb, queue, policy, tokenizer)

    def _run_collector_test(self, total_steps, rb, queue, policy, tokenizer):
        bsz = 4
        dataloader = DummyStrDataLoader(bsz)

        env = ChatEnv.from_dataloader(
            dataloader=dataloader,
            batch_size=bsz,
            group_repeats=True,
            input_mode="history",
        )
        queue = None
        if rb:
            rb = ReplayBuffer(storage=LazyStackStorage(max_size=total_steps * 2))
        elif queue:
            queue = queue.Queue(max_size=total_steps * 2)
        else:
            rb = None
        collector = LLMCollector(
            env=env,
            policy_factory=lambda: policy,
            dialog_turns_per_batch=env.batch_size[0],
            replay_buffer=rb,
            total_dialog_turns=total_steps,
            queue=queue,
        )

        stack = []
        for data in collector:
            # Should be moved to replay buffer
            if rb is not None:
                assert data is None
            else:
                stack.append(data)

        if rb is not None:
            # Now check the buffer
            assert len(rb) >= total_steps
            sample = rb.sample(4)
            assert sample.shape == (4,)
            assert not sample._has_exclusive_keys
            # Should match length
            assert len(sample["text", "prompt"]) == 4
            # assert len(sample["text"][0]) == 10, sample["text"][0]
            # Should be non-empty
            assert sample["text", "response"] is not None
            for i in range(4):
                # Check that there are more chars in the next step
                assert len(sample["history", "prompt"][i]) < len(
                    sample["next", "history", "prompt"][i]
                )
        else:
            stack = torch.cat(stack)
            assert not stack._has_exclusive_keys
            assert stack.numel() == max(-(total_steps // -4) * 4, 4)
            stack = stack.view(-1)
            for i in range(stack.numel()):
                # Check that there are more chars in the next step
                assert len(stack["history", "prompt"][i]) < len(
                    stack["next", "history", "prompt"][i]
                )
        assert collector._frames >= total_steps

    @pytest.mark.slow
    @pytest.mark.skip_if_nightly
    @pytest.mark.timeout(660)
    def test_llm_collector_start(self, vllm_instance):
        total_steps = 20
        policy = vLLMWrapper(
            vllm_instance, generate_kwargs={"max_new_tokens": 20, "ignore_eos": True}
        )
        vllm_instance.get_tokenizer()
        bsz = 4
        dataloader = DummyStrDataLoader(bsz)

        env = ChatEnv.from_dataloader(
            dataloader=dataloader,
            batch_size=bsz,
            group_repeats=True,
            input_mode="history",
        )

        rb = ReplayBuffer(storage=LazyStackStorage(max_size=total_steps * 2))
        collector = LLMCollector(
            env=env,
            policy_factory=lambda: policy,
            dialog_turns_per_batch=env.batch_size[0],
            replay_buffer=rb,
            total_dialog_turns=total_steps,
        )
        torchrl_logger.info("starting")
        try:
            collector.start()

            j = 0
            while True:
                if not len(rb):
                    time.sleep(1)  # Use asyncio.sleep instead of time.sleep
                sample = rb.sample(10)
                assert sample.ndim == 1
                for i in range(10):
                    # Check that there are more chars in the next step
                    assert len(sample["history", "prompt"][i]) < len(
                        sample["next", "history", "prompt"][i]
                    )
                assert not sample._has_exclusive_keys, sample
                j += 1
                if rb.write_count >= total_steps:
                    break
            assert collector._frames >= total_steps
        finally:
            collector.async_shutdown(timeout=10)

    @pytest.mark.slow
    @pytest.mark.parametrize("rb", [False, True], ids=["rb_false", "rb_true"])
    @pytest.mark.parametrize(
        "yield_only_last_steps",
        [False, True],
        ids=["yield_only_last_steps_false", "yield_only_last_steps_true"],
    )
    @pytest.mark.parametrize(
        "dialog_turns_per_batch",
        [4, None],
        ids=["dialog_turns_per_batch_4", "dialog_turns_per_batch_none"],
    )
    def test_llm_collector_completed(
        self, vllm_instance_opt, rb, yield_only_last_steps, dialog_turns_per_batch
    ):
        torch.manual_seed(0)
        policy = vLLMWrapper(
            vllm_instance_opt,
            generate_kwargs={"max_new_tokens": 20, "ignore_eos": True},
        )
        vllm_instance_opt.get_tokenizer()
        bsz = 4
        total_steps = 20
        max_steps = 20
        dataloader = DummyStrDataLoader(bsz)

        env = ChatEnv.from_dataloader(
            dataloader=dataloader,
            input_mode="history",
            batch_size=bsz,
            group_repeats=True,
        )
        # To make sure the env breaks at some point
        env = env.append_transform(StepCounter(max_steps=max_steps))

        if rb:
            rb = ReplayBuffer(storage=LazyStackStorage(max_size=total_steps * 2))
        else:
            rb = None

        kwargs = (
            {"dialog_turns_per_batch": dialog_turns_per_batch}
            if dialog_turns_per_batch is not None
            else {}
        )
        collector = LLMCollector(
            env=env,
            policy_factory=lambda: policy,
            replay_buffer=rb,
            total_dialog_turns=total_steps,
            yield_completed_trajectories=True,
            yield_only_last_steps=yield_only_last_steps,
            **kwargs,
        )
        if not dialog_turns_per_batch:
            assert collector.dialog_turns_per_batch == bsz
        assert collector.yield_completed_trajectories
        assert collector.yield_only_last_steps is yield_only_last_steps

        cur_total_steps = 0
        has_found_one_with_more_steps = False
        for data in collector:
            if rb is None:
                assert data.ndim == 1
                # assert (data["next", "step_count"] < max_steps-1).all()
                cur_total_steps += data.numel()
                for i in range(data.numel()):
                    if data[i]["next", "step_count"] == max_steps:
                        continue
                    # Check that there are more chars in the next step
                    assert len(data["history", "prompt"][i]) < len(
                        data["next", "history", "prompt"][i]
                    ), (
                        i,
                        data[i]["next", "step_count"],
                        data[i]["next", "done"],
                        data[i]["text_response"],
                    )

                expected_shape = (
                    collector.dialog_turns_per_batch
                    if collector.dialog_turns_per_batch
                    else 1
                )
                # since we want only completed trajs, either we have all the steps (and hence the number of elements is
                # bigger than dialog_turns_per_batch) or we have all the last steps in number strictly equal to dialog_turns_per_batch
                if yield_only_last_steps:
                    assert data.numel() == expected_shape, (data.shape, expected_shape)
                else:
                    assert data.numel() >= expected_shape, (data.shape, expected_shape)
                has_found_one_with_more_steps |= data.numel() > 1
            else:
                assert data is None
                sample = rb.sample(5)
                for i in range(sample.numel()):
                    if sample[i]["next", "step_count"] == max_steps:
                        continue
                    # Check that there are more chars in the next step
                    assert len(sample["history", "prompt"][i]) < len(
                        sample["next", "history", "prompt"][i]
                    ), (
                        i,
                        sample[i]["next", "step_count"],
                        sample[i]["next", "done"],
                        sample[i]["text_response"],
                    )

                assert sample.ndim == 1
                assert sample.shape == (5,)
                assert (sample["next", "step_count"] < 99).all()
                cur_total_steps += 1
            assert collector._frames >= cur_total_steps
        if rb is None and not yield_only_last_steps:
            assert has_found_one_with_more_steps
        assert collector._frames >= total_steps

    @pytest.mark.slow
    @pytest.mark.parametrize("rb", [False, True])
    @pytest.mark.parametrize("yield_only_last_steps", [False, True])
    def test_llm_collector_completed_async(
        self, vllm_instance_opt, rb, yield_only_last_steps
    ):
        torch.manual_seed(0)
        policy = vLLMWrapper(
            vllm_instance_opt,
            generate_kwargs={"max_new_tokens": 20, "ignore_eos": True},
        )
        vllm_instance_opt.get_tokenizer()
        bsz = 4
        total_steps = 20
        max_steps = 20
        dataloader = DummyStrDataLoader(bsz)

        def env_maker():
            env = ChatEnv.from_dataloader(
                dataloader=dataloader,
                input_mode="history",
                batch_size=(1,),
                group_repeats=True,
            )
            # To make sure the env breaks at some point
            env = env.append_transform(StepCounter(max_steps=max_steps))
            return env

        env = AsyncEnvPool([env_maker] * bsz, backend="threading", stack="lazy")

        if rb:
            rb = ReplayBuffer(storage=LazyStackStorage(max_size=total_steps * 2))
        else:
            rb = None
        collector = LLMCollector(
            env=env,
            policy_factory=lambda: policy,
            dialog_turns_per_batch=env.batch_size[0],
            replay_buffer=rb,
            total_dialog_turns=total_steps,
            yield_completed_trajectories=True,
            yield_only_last_steps=yield_only_last_steps,
        )
        assert collector.yield_completed_trajectories
        assert collector.yield_only_last_steps is yield_only_last_steps

        cur_total_steps = 0
        has_found_one_with_more_steps = False
        for data in collector:
            if rb is None:
                assert data.ndim == 1
                # assert (data["next", "step_count"] < max_steps-1).all()
                cur_total_steps += data.numel()
                for i in range(data.numel()):
                    if data[i]["next", "step_count"] == max_steps:
                        continue
                    # Check that there are more chars in the next step
                    assert len(data["history", "prompt"][i]) < len(
                        data["next", "history", "prompt"][i]
                    ), (
                        i,
                        data[i]["next", "step_count"],
                        data[i]["next", "done"],
                        data[i]["text_response"],
                    )

                if yield_only_last_steps:
                    assert data.shape == (1,)
                else:
                    has_found_one_with_more_steps |= data.numel() > 1
            else:
                assert data is None
                sample = rb.sample(5)
                for i in range(sample.numel()):
                    if sample[i]["next", "step_count"] == max_steps:
                        continue
                    # Check that there are more chars in the next step
                    assert len(sample["history", "prompt"][i]) < len(
                        sample["next", "history", "prompt"][i]
                    ), (
                        i,
                        sample[i]["next", "step_count"],
                        sample[i]["next", "done"],
                        sample[i]["text_response"],
                    )

                assert sample.ndim == 1
                assert sample.shape == (5,)
                assert (sample["next", "step_count"] < 99).all()
                cur_total_steps += 1
            assert collector._frames >= cur_total_steps
        if rb is None and not yield_only_last_steps:
            assert has_found_one_with_more_steps
        assert collector._frames >= total_steps


class TestAsyncEnvPoolSpecs:
    """Tests for AsyncEnvPool spec propagation (no vLLM/GPU required)."""

    def test_async_env_pool_spec_propagation(self):
        """Test that AsyncEnvPool properly propagates full_action_spec from child envs.

        This was the original bug: full_action_spec was returning an empty Composite
        because StackedComposite.get() was losing nested keys during clone().
        """
        bsz = 4
        dataloader = DummyStrDataLoader(bsz)

        def env_maker():
            env = ChatEnv.from_dataloader(
                dataloader=dataloader,
                input_mode="history",
                batch_size=(1,),
                group_repeats=True,
            )
            env = env.append_transform(StepCounter(max_steps=5))
            return env

        env = AsyncEnvPool([env_maker] * bsz, backend="threading", stack="lazy")

        # Verify batch_size includes child env dimensions
        assert env.batch_size == torch.Size(
            [bsz, 1]
        ), f"Expected (4, 1), got {env.batch_size}"

        # Verify full_action_spec is properly populated (the main bug fix)
        full_action_spec = env.full_action_spec
        assert full_action_spec is not None
        assert len(full_action_spec.keys()) > 0, "full_action_spec should not be empty"

        # Verify action_keys returns the expected keys
        action_keys = env.action_keys
        assert len(action_keys) > 0, "action_keys should not be empty"

        # Verify other specs also work
        assert len(env.full_observation_spec.keys()) > 0
        assert len(env.full_done_spec.keys()) > 0

        # Verify basic operations work
        td = env.reset()
        assert td.shape == env.batch_size

        env.close()

    def test_async_env_pool_with_unbatched_child_envs(self):
        """Test AsyncEnvPool with child envs that have batch_size=()."""

        def env_maker():
            return CountingEnv()

        env = AsyncEnvPool([env_maker] * 4, backend="threading", stack="lazy")

        # With unbatched child envs, pool batch_size should be (num_envs,)
        assert env.batch_size == torch.Size([4])

        # Verify specs work
        assert len(env.action_keys) > 0
        assert "action" in env.action_keys

        # Verify basic operations
        td = env.reset()
        assert td.shape == torch.Size([4])

        td["action"] = torch.ones(4, dtype=torch.int8)
        td_next = env.step(td)
        assert td_next.shape == torch.Size([4])

        env.close()


class _DummyAssistantPolicy(TensorDictModuleBase):
    """Appends a fixed assistant turn so ChatEnv can step without an LLM."""

    in_keys = [("history", "prompt")]
    out_keys = [("history", "full")]

    def forward(self, tensordict):
        # Match the lazy batches returned by LLM wrappers, including env indices.
        tensordict = tensordict.to_lazystack(0)
        prompt = tensordict.get(("history", "prompt"))
        response = History(content="ok", role="assistant")
        env_batch = prompt.batch_size[:-1]
        for _ in env_batch:
            response = response.unsqueeze(0)
        if env_batch:
            response = response.expand(*env_batch)
        response = response.unsqueeze(-1)
        tensordict.set(("history", "full"), prompt.extend(response, dim=-1))
        return tensordict


class _ConstantLogProb(TensorDictModuleBase):
    in_keys = [("history", "full")]
    out_keys = [("log_probs", "full")]
    input_mode = "history"
    log_probs_key = "log_probs"
    generate = False
    pad_output = True

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, td):
        td["log_probs", "full"] = torch.full((*td.shape, 1), self.value)
        return td


class _ScoringAssistant(_DummyAssistantPolicy):
    def get_new_version(self, **kwargs):
        return _ConstantLogProb(-1.0)


def test_retrieve_kl_from_collector():
    env = ChatEnv.from_dataloader(
        dataloader=DummyStrDataLoader(1), input_mode="history", batch_size=1
    )
    env = env.append_transform(
        RetrieveKL(
            "from_collector",
            _ConstantLogProb(-3.0),
            assistant_only=False,
            add_to_reward=False,
        )
    )
    collector = LLMCollector(
        env=env,
        policy_factory=_ScoringAssistant,
        dialog_turns_per_batch=1,
        total_dialog_turns=1,
    )
    (batch,) = list(collector)
    assert batch["next", "kl_penalty"].item() == 2.0


class TestLLMCollectorLastStepFrames:
    """CPU-only frame accounting for yield_only_last_steps."""

    @pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
    def test_yield_only_last_steps_counts_env_turns(self, use_async):
        # A 3-turn dialog with total_dialog_turns=3 must complete one
        # trajectory (one last-step row), not three last-steps.
        max_turns = 3

        def env_maker():
            env = ChatEnv.from_dataloader(
                dataloader=DummyStrDataLoader(1),
                input_mode="history",
                batch_size=1,
                group_repeats=True,
            )
            return env.append_transform(StepCounter(max_steps=max_turns))

        env = (
            AsyncEnvPool([env_maker], backend="threading", stack="lazy")
            if use_async
            else env_maker()
        )
        collector = LLMCollector(
            env=env,
            policy=_DummyAssistantPolicy(),
            dialog_turns_per_batch=1,
            total_dialog_turns=max_turns,
            yield_only_last_steps=True,
        )

        batches = list(collector)

        assert len(batches) == 1
        last_step = batches[0]
        assert last_step.numel() == 1
        assert last_step["next", "done"].any()
        assert int(last_step["next", "step_count"].max()) == max_turns
        assert collector._frames == max_turns

    def test_async_multi_env_does_not_overshoot_last_step_budget(self):
        # In-progress (not-yet-done) queues must count toward the remaining
        # budget so a second env cannot complete another 3-turn dialog.
        max_turns = 3
        num_envs = 2

        def env_maker():
            env = ChatEnv.from_dataloader(
                dataloader=DummyStrDataLoader(1),
                input_mode="history",
                batch_size=1,
                group_repeats=True,
            )
            return env.append_transform(StepCounter(max_steps=max_turns))

        env = AsyncEnvPool([env_maker] * num_envs, backend="threading", stack="lazy")
        collector = LLMCollector(
            env=env,
            policy=_DummyAssistantPolicy(),
            dialog_turns_per_batch=1,
            total_dialog_turns=max_turns,
            yield_only_last_steps=True,
        )

        batches = list(collector)

        assert len(batches) == 1
        last_step = batches[0]
        assert last_step.numel() == 1
        assert last_step["next", "done"].any()
        assert int(last_step["next", "step_count"].max()) == max_turns
        assert collector._frames == max_turns


class TestUpdate:
    @pytest.mark.xfail(
        torch.cuda.device_count() < 2,
        reason="requires 2 GPUs",
        strict=False,
    )
    def test_vllm_update(self):
        import ray

        ray.init()

        collector = None
        try:
            from torchrl.envs.llm import GSM8KEnv
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_name = "Qwen/Qwen2.5-3B"
            # TODO: Simple model errors
            # model_name = "facebook/opt-125m"

            # Create train model
            train_model = AutoModelForCausalLM.from_pretrained(
                model_name, device_map="cuda:0"
            )
            train_tokenizer = AutoTokenizer.from_pretrained(model_name)

            # Wrap
            policy_training = TransformersWrapper(
                train_model,
                # train_model.eval(),
                tokenizer=train_tokenizer,
                # We have the tokens, let's just use them
                from_text=False,
                generate=False,
                return_log_probs=True,
            )

            # Create environment
            env = GSM8KEnv(repeats=4, tokenizer=train_tokenizer, num_envs=4)

            # Get metadata
            # TODO: Simplify this: can be done by the updater if the training policy is passed
            model_metadata = {
                k: (v.dtype, v.shape)
                for k, v in policy_training.model.state_dict().items()
            }

            # Get inference server
            inference_server = make_vllm_worker(
                model_name,
                gpu_memory_utilization=0.5,
                devices=[1],
                make_ray_worker=True,
            )

            # Wrap
            policy = vLLMWrapper(
                inference_server,
                input_mode="history",
                return_log_probs=True,
                generate_kwargs={
                    "max_tokens": 1024,
                    "include_stop_str_in_output": True,
                    "temperature": 0.8,
                },
            )

            # Make updater
            # TODO: Could use the transformer model directly?
            updater = vLLMUpdater(
                master_address=None,
                master_port=None,
                model_metadata=model_metadata,
            )
            collector = LLMCollector(
                env,
                policy=policy,
                dialog_turns_per_batch=4,
                total_dialog_turns=1_000_000,
                weight_updater=updater,
            )
            torchrl_logger.info("Created collector")
            torchrl_logger.info("init group")

            # TODO: Could we ask the collector to do this? Or maybe automate it within the registering of
            #  the collector
            updater.maybe_init_group()
            torchrl_logger.info("Update weights")

            # TODO: If the policy training is passed to the updater, we can cache a ref to the weights
            collector.update_policy_weights_(
                policy_training.model.state_dict(), worker_ids=[0]
            )

            torchrl_logger.info("Iterate")
            for _ in collector:
                break

            torchrl_logger.info("Second update")
            collector.update_policy_weights_(
                policy_training.model.state_dict(), worker_ids=[0]
            )
        finally:
            # Cleanup: shutdown collector, Ray, and GPU memory
            torchrl_logger.info("Shutdown")
            if collector is not None:
                collector.shutdown()
            ray.shutdown()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
