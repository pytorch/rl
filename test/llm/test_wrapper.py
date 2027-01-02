# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib.util
import math
import socket
import sys
import threading
import time
import types
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import partial
from itertools import islice
from typing import Any, TYPE_CHECKING

import pytest
import torch

import torchrl.modules.llm as llm_mod
from tensordict import assert_close, lazy_stack, set_list_to_stack, TensorDict
from torch.nn.utils.rnn import pad_sequence
from torchrl import logger as torchrl_logger
from torchrl.data import ListStorage, ReplayBuffer
from torchrl.data.llm import History
from torchrl.envs.llm import ChatEnv
from torchrl.envs.llm.transforms.kl import KLComputation, RetrieveKL, RetrieveLogProb
from torchrl.modules.distributions import LLMMaskedCategorical
from torchrl.modules.llm import AsyncVLLM
from torchrl.modules.llm.backends.vllm import vllm_async
from torchrl.modules.llm.policies import RemoteTransformersWrapper
from torchrl.modules.llm.policies.common import (
    _batching,
    ChatHistory,
    LogProbDistribution,
    LogProbs,
    Masks,
    Text,
    Tokens,
)
from torchrl.modules.llm.policies.transformers_wrapper import TransformersWrapper
from torchrl.modules.llm.policies.vllm_wrapper import (
    _assemble_generate_full_logprobs,
    _completion_output_to_tc,
    _has_usable_prompt_logprobs,
    _RequestOutput_tc,
    _warn_missing_vllm_prompt_logprobs,
    vLLMWrapper,
)
from torchrl.modules.llm.trl_interop import HFRewardModelWrapper, TorchRLBufferDataset
from torchrl.objectives.llm.grpo import GRPOLoss

_has_datasets = importlib.util.find_spec("datasets") is not None
_has_transformers = importlib.util.find_spec("transformers") is not None
_has_trl = importlib.util.find_spec("trl") is not None
_has_vllm = importlib.util.find_spec("vllm") is not None
_has_ray = importlib.util.find_spec("ray") is not None
# _has_datasets = importlib.util.find_spec("datasets") is not None

TransformersWrapperMaxTokens = partial(
    TransformersWrapper, generate_kwargs={"max_new_tokens": 10, "do_sample": True}
)

if TYPE_CHECKING:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM


@pytest.fixture(scope="function", autouse=True)
def set_seed():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    yield


@pytest.fixture(scope="module", autouse=True)
def set_list_to_stack_fixture():
    with set_list_to_stack(True):
        yield


@pytest.fixture(scope="module")
def vllm_instance() -> tuple[LLM, AutoTokenizer]:  # noqa # type: ignore
    """Create vLLM model and tokenizer for testing."""
    if not _has_vllm:
        pytest.skip("vllm not available")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    import vllm.envs as envs
    from vllm import LLM

    envs.VLLM_HOST_IP = "0.0.0.0" or "127.0.0.1"

    model = LLM(
        "Qwen/Qwen2.5-0.5B",
        # Exercise the same worker that TorchRL launches through Ray.
        worker_cls="torchrl.modules.llm.backends.vllm.vllm_sync._vLLMWorker",
        max_num_batched_tokens=32768,  # Match max_model_len
        max_model_len=32768,
        gpu_memory_utilization=0.3,  # Limit to 30% GPU memory to avoid OOM with multiple engines
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@pytest.fixture(scope="module")
def async_vllm_instance() -> (
    tuple[Any, AutoTokenizer]  # noqa # type: ignore
):  # noqa # type: ignore
    """Create async vLLM engine and tokenizer for testing."""
    if not _has_vllm:
        pytest.skip("vllm not available")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    import vllm.envs as envs

    envs.VLLM_HOST_IP = "0.0.0.0" or "127.0.0.1"

    # Create async vLLM engine with same parameters as sync version.
    async_engine = AsyncVLLM.from_pretrained(
        model_name="Qwen/Qwen2.5-0.5B",
        num_devices=1,
        num_replicas=1,
        max_model_len=32768,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.3,  # Limit to 30% GPU memory to avoid OOM with multiple engines
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    tokenizer.pad_token = tokenizer.eos_token
    return async_engine, tokenizer


@pytest.fixture(scope="module")
def transformers_instance() -> (
    tuple[AutoModelForCausalLM, AutoTokenizer]  # noqa # type: ignore
):  # noqa # type: ignore
    """Create transformers model and tokenizer for testing."""
    if not _has_transformers:
        pytest.skip("transformers not available")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@pytest.fixture
def sample_history():
    """Create sample conversation history for testing."""
    chats = [
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Are you happy? Say yes or no."},
        ],
        [
            {
                "role": "system",
                "content": "You are a very helpful assistant, but more handsome.",
            },
            {
                "role": "user",
                "content": "Explain the difference between a cat and a dog. Be very detailed.",
            },
        ],
    ]
    return History.from_chats(chats)


@pytest.fixture
def sample_history_assistant():
    """Create sample conversation history for testing."""
    chats = [
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Are you happy? Say yes or no."},
            {"role": "assistant", "content": "Yes."},
        ],
        [
            {
                "role": "system",
                "content": "You are a very helpful assistant, but more handsome.",
            },
            {
                "role": "user",
                "content": "Explain the difference between a cat and a dog. Be very detailed.",
            },
            {
                "role": "assistant",
                "content": "A cat is a small animal that meows, while a dog is a larger animal that barks.",
            },
        ],
    ]
    return History.from_chats(chats)


def test_async_vllm_prefix_caching_defaults_to_false(monkeypatch):
    """AsyncVLLM should not reuse prompt KV caches across online weight updates."""

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_vllm = types.SimpleNamespace(
        AsyncEngineArgs=FakeAsyncEngineArgs,
        # Version dispatch caches its first resolution; preserve the real backend.
        __version__=getattr(vllm_async.vllm, "__version__", "0.32.0"),
    )
    captured = {}

    def fake_launch(engine_args, num_replicas):
        captured["engine_args"] = engine_args
        captured["num_replicas"] = num_replicas
        return object()

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(vllm_async, "_has_vllm", True)
    monkeypatch.setattr(vllm_async.AsyncVLLM, "launch", staticmethod(fake_launch))

    vllm_async.make_async_vllm_engine(model_name="Qwen/Qwen2.5-0.5B", verbose=False)
    assert captured["engine_args"].enable_prefix_caching is False

    vllm_async.make_async_vllm_engine(
        model_name="Qwen/Qwen2.5-0.5B",
        enable_prefix_caching=True,
        verbose=False,
    )
    assert captured["engine_args"].enable_prefix_caching is True


@pytest.mark.skipif(not _has_vllm, reason="vllm not available")
@pytest.mark.parametrize("compile", [False, True])
def test_async_vllm_compilation_config(monkeypatch, compile):
    """Validate compilation options with the installed backend without a GPU."""
    monkeypatch.setattr(
        AsyncVLLM,
        "launch",
        staticmethod(lambda engine_args, num_replicas: engine_args),
    )
    engine_args = AsyncVLLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", compile=compile, verbose=False
    )
    config = engine_args.compilation_config
    mode = getattr(config, "mode", getattr(config, "level", None))
    assert mode == (3 if compile else 0)


def test_async_vllm_constructor_respects_engine_args_prefix_caching(monkeypatch):
    """AsyncVLLM.__init__ must not clobber an explicit enable_prefix_caching value."""

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setattr(vllm_async, "_has_vllm", True)
    actor_class = object()

    # Opt-in carried by engine_args survives construction.
    engine_args = FakeAsyncEngineArgs(enable_prefix_caching=True)
    service = vllm_async.AsyncVLLM(engine_args, actor_class=actor_class)
    assert service.engine_args.enable_prefix_caching is True

    # Unset engine args fall back to the conservative default.
    engine_args = FakeAsyncEngineArgs(enable_prefix_caching=None)
    vllm_async.AsyncVLLM(engine_args, actor_class=actor_class)
    assert engine_args.enable_prefix_caching is False

    # An explicit constructor argument wins over engine_args.
    engine_args = FakeAsyncEngineArgs(enable_prefix_caching=True)
    vllm_async.AsyncVLLM(
        engine_args, actor_class=actor_class, enable_prefix_caching=False
    )
    assert engine_args.enable_prefix_caching is False


def test_async_vllm_launch_preserves_prefix_caching(monkeypatch):
    """AsyncVLLM.launch must forward the engine_args prefix-caching opt-in."""

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setattr(vllm_async, "_has_vllm", True)
    monkeypatch.setattr(
        vllm_async,
        "_get_ray",
        lambda: types.SimpleNamespace(remote=lambda **kwargs: (lambda cls: cls)),
    )
    monkeypatch.setattr(vllm_async.AsyncVLLM, "_launch", lambda self: None)
    monkeypatch.setattr(
        vllm_async.AsyncVLLM, "create_load_balancer", lambda self, *a, **kw: None
    )

    engine_args = FakeAsyncEngineArgs(enable_prefix_caching=True)
    service = vllm_async.AsyncVLLM.launch(engine_args, num_replicas=2)
    assert service.engine_args.enable_prefix_caching is True


class _FakeActorMethod:
    """Records invocations of a remote actor method and returns a canned result."""

    def __init__(self, name: str, events: list[str], result=None):
        self._name = name
        self._events = events
        self._result = result

    def remote(self, *args, **kwargs):
        self._events.append(self._name)
        return self._result


class _FakeVLLMActor:
    def __init__(self, events: list[str], reset_result=True):
        self.sleep = _FakeActorMethod("sleep", events)
        self.update_weights_native = _FakeActorMethod("update_weights_native", events)
        self.reset_prefix_cache = _FakeActorMethod(
            "reset_prefix_cache", events, reset_result
        )
        self.wake_up = _FakeActorMethod("wake_up", events)


def _make_offline_async_vllm(monkeypatch, *, enable_prefix_caching, events):
    """Build an AsyncVLLM wired to fake actors, ray and vllm modules."""

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    @dataclasses.dataclass
    class FakeInitInfo:
        master_address: str
        master_port: int
        rank_offset: int
        world_size: int

    @dataclasses.dataclass
    class FakeUpdateInfo:
        names: list
        dtype_names: list
        shapes: list
        packed: bool

    @dataclasses.dataclass
    class FakeSendArgs:
        group: Any
        packed: bool

    fake_transfer_base = types.SimpleNamespace(
        ParamMeta=types.SimpleNamespace,
        WeightTransferInitRequest=types.SimpleNamespace,
        WeightTransferUpdateRequest=lambda **kwargs: kwargs,
    )
    fake_transfer_nccl = types.SimpleNamespace(
        NCCLWeightTransferInitInfo=FakeInitInfo,
        NCCLTrainerSendWeightsArgs=FakeSendArgs,
        NCCLWeightTransferEngine=types.SimpleNamespace(
            trainer_send_weights=lambda **kwargs: None
        ),
        NCCLWeightTransferUpdateInfo=FakeUpdateInfo,
    )
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.weight_transfer.base", fake_transfer_base
    )
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.weight_transfer.nccl_engine", fake_transfer_nccl
    )
    monkeypatch.setattr(vllm_async, "_has_vllm", True)
    monkeypatch.setattr(
        vllm_async,
        "_get_ray",
        lambda: types.SimpleNamespace(get=lambda refs, **kwargs: refs),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    service = vllm_async.AsyncVLLM(
        FakeAsyncEngineArgs(enable_prefix_caching=enable_prefix_caching),
        actor_class=object(),
    )
    service._launched = True
    service._trainer_nccl_group = object()
    service.actors = [_FakeVLLMActor(events)]
    return service


def test_async_vllm_master_port_per_service(monkeypatch):
    first = _make_offline_async_vllm(
        monkeypatch, enable_prefix_caching=False, events=[]
    )
    second = _make_offline_async_vllm(
        monkeypatch, enable_prefix_caching=False, events=[]
    )
    with socket.socket() as listener:
        port = first.get_master_port()
        listener.bind((first.get_master_address(), port))
        assert first.get_master_port() == port
        assert second.get_master_port() != port


def test_async_vllm_trainer_error_before_worker_timeout(monkeypatch):
    service = _make_offline_async_vllm(
        monkeypatch, enable_prefix_caching=False, events=[]
    )
    service.engine_args.tensor_parallel_size = 1
    monkeypatch.setattr(vllm_async, "_weight_source_type", lambda: None)
    pending = Future()
    ref = types.SimpleNamespace(future=lambda: pending)
    service.actors[0].init_weight_transfer_engine = _FakeActorMethod("init", [], ref)
    ray = types.SimpleNamespace(get=lambda refs: refs[0].future().result(timeout=0.1))
    monkeypatch.setattr(vllm_async, "_get_ray", lambda: ray)

    def fail_trainer():
        raise RuntimeError("trainer initialization failed")

    monkeypatch.setattr(service, "_setup_nccl_master_group", fail_trainer)
    with pytest.raises(RuntimeError, match="trainer initialization failed"):
        service.init_weight_update_group()
    assert not pending.done()


@pytest.mark.parametrize(
    "source_type",
    [vllm_async._TrainerWeights, vllm_async._FullWeights],
    ids=["vllm-0.28", "vllm-0.33"],
)
def test_async_vllm_nccl_trainer_updates(monkeypatch, source_type):
    events, ranks, updates = [], [], []
    full_weights = source_type is vllm_async._FullWeights
    service = _make_offline_async_vllm(
        monkeypatch, enable_prefix_caching=True, events=events
    )
    service.num_replicas = 2
    service.engine_args.tensor_parallel_size = 2
    service.actors.append(_FakeVLLMActor(events))

    def rpc(method, timeout, args, kwargs):
        events.append(method)
        if method == "update_weights":
            updates.append(kwargs["update_info"])

    for actor in service.actors:
        actor.init_weight_transfer_engine = types.SimpleNamespace(
            remote=lambda request: ranks.append(request.init_info["rank_offset"])
        )
        actor.collective_rpc_v1 = types.SimpleNamespace(remote=rpc)

    class Trainer(types.SimpleNamespace):
        @classmethod
        def trainer_init(cls, info, *, client, source):
            assert (info.rank, info.world_size) == (0, 5)
            if full_weights:
                assert source.implements_iter_full()
                assert source.metadata == []
            client.init_weight_transfer_engine({"rank_offset": 1})
            return cls(client=client, source=source)

        def send_weights(self):
            if full_weights:
                meta, pairs = self.source.metadata, self.source.iter_full()
            else:
                meta, pairs = self.source.metadata(), iter(self.source)
            self.client.start_weight_update()
            self.client.update_weights({"names": [m.name for m in meta]})
            for item, (key, value) in zip(meta, pairs, strict=True):
                assert (item.name, item.shape, item.dtype) == (
                    key,
                    value.shape,
                    value.dtype,
                )
                torch.testing.assert_close(value, expected[key])
            self.client.finish_weight_update()

    monkeypatch.setattr(vllm_async, "_weight_source_type", lambda: source_type)
    vllm = types.SimpleNamespace(envs=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.weight_transfer.nccl_engine",
        types.SimpleNamespace(
            NCCLTrainerInitInfo=types.SimpleNamespace,
            NCCLTrainerWeightTransferEngine=Trainer,
        ),
    )
    service.init_weight_update_group()
    assert ranks == [1, 3]
    expected = {"weight": torch.ones(2), "bias": torch.zeros(1)}
    for name, tensor in expected.items():
        monkeypatch.setattr(tensor, "to", lambda device, non_blocking, t=tensor: t)
        service.update_weights(iter([(name, tensor)]))
    assert updates == [{"names": ["weight"]}] * 2 + [{"names": ["bias"]}] * 2
    steps = [
        "sleep",
        "start_weight_update",
        "update_weights",
        "finish_weight_update",
        "reset_prefix_cache",
        "wake_up",
    ]
    assert events == [step for step in steps for _ in range(2)] * 2


def test_async_vllm_update_weights_resets_prefix_cache(monkeypatch):
    """Weight updates must invalidate the prefix cache before scheduling resumes."""
    events = []
    service = _make_offline_async_vllm(
        monkeypatch, enable_prefix_caching=True, events=events
    )
    service.update_weights(iter([("weight", torch.zeros(2))]))
    assert events == ["sleep", "update_weights_native", "reset_prefix_cache", "wake_up"]


def test_async_vllm_update_weights_skips_reset_when_caching_disabled(monkeypatch):
    events = []
    service = _make_offline_async_vllm(
        monkeypatch, enable_prefix_caching=False, events=events
    )
    service.update_weights(iter([("weight", torch.zeros(2))]))
    assert events == ["sleep", "update_weights_native", "wake_up"]


def test_async_vllm_reset_prefix_cache_fanout(monkeypatch):
    """reset_prefix_cache hits every replica and warns when a reset is refused."""

    class FakeAsyncEngineArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setattr(vllm_async, "_has_vllm", True)
    monkeypatch.setattr(
        vllm_async,
        "_get_ray",
        lambda: types.SimpleNamespace(get=lambda refs, **kwargs: refs),
    )
    warnings_seen = []
    monkeypatch.setattr(
        vllm_async.torchrl_logger,
        "warning",
        lambda msg, *a, **kw: warnings_seen.append(msg),
    )

    service = vllm_async.AsyncVLLM(
        FakeAsyncEngineArgs(enable_prefix_caching=True), actor_class=object()
    )
    events = []
    service.actors = [
        _FakeVLLMActor(events),
        _FakeVLLMActor(events, reset_result=False),
        _FakeVLLMActor(events),
    ]
    service.reset_prefix_cache()
    assert events == ["reset_prefix_cache"] * 3
    assert len(warnings_seen) == 1

    # A replica refusing the reset is only a warning, never an error; with all
    # replicas succeeding no warning is emitted.
    warnings_seen.clear()
    events.clear()
    service.actors = [_FakeVLLMActor(events), _FakeVLLMActor(events)]
    service.reset_prefix_cache()
    assert events == ["reset_prefix_cache"] * 2
    assert not warnings_seen


@pytest.fixture
def sample_text():
    """Create sample text for testing."""
    return [
        "Are you happy? Say yes or no.",
        "Explain the difference between a cat and a dog. Be very detailed.",
    ]


@pytest.fixture
def sample_tokens(vllm_instance):
    """Create sample tokens for testing."""
    model, tokenizer = vllm_instance
    text = [
        "Are you happy? Say yes or no.",
        "Explain the difference between a cat and a dog. Be very detailed.",
    ]
    tokenized = tokenizer(text, return_tensors="pt", padding=True, padding_side="left")
    return tokenized["input_ids"], tokenized["attention_mask"]


@pytest.fixture
def sample_tokens_unpadded(vllm_instance):
    """Create sample tokens for testing."""
    model, tokenizer = vllm_instance
    text = [
        "Are you happy? Say yes or no.",
        "Explain the difference between a cat and a dog. Be very detailed.",
    ]
    tokenized = tokenizer(text, padding=False)
    return torch.nested.nested_tensor(
        [torch.tensor(t) for t in tokenized["input_ids"]], layout=torch.jagged
    ), torch.nested.nested_tensor(
        [torch.tensor(t) for t in tokenized["attention_mask"]], layout=torch.jagged
    )


def check_output_shapes(out, pad_output, requested_log_probs=False):
    if pad_output or not out.ndim:
        # We can get all tensors or they are none
        log_probs = out.get("log_probs")
        masks = out.get("masks")
        tokens = out.get("tokens")
        text = out.get("text")
        history = out.get("history")

        # Test the all_ tensors
        if log_probs is not None:
            assert isinstance(log_probs, LogProbs)
            all_logprobs = log_probs.full
        else:
            all_logprobs = None
        if masks is not None:
            assert isinstance(masks, Masks)
            all_attention_masks = masks.all_attention_mask
            all_assistant_masks = masks.all_assistant_mask
        else:
            all_attention_masks = None
            all_assistant_masks = None
        if tokens is not None:
            assert isinstance(tokens, Tokens)
            all_tokens = tokens.full
        else:
            all_tokens = None
        if text is not None:
            assert isinstance(text, Text)
            text.full
        else:
            pass
        if history is not None:
            assert isinstance(history, ChatHistory)
            history.full
        else:
            pass

        shapes = set()
        if all_logprobs is not None:
            shapes.add(all_logprobs.shape)
        if all_attention_masks is not None:
            shapes.add(all_attention_masks.shape)
        if all_assistant_masks is not None:
            shapes.add(all_assistant_masks.shape)
        if all_tokens is not None:
            shapes.add(all_tokens.shape)
        assert len(shapes) <= 1, ("all_tensors shapes differ", out)

        # Check the response tensors
        shapes = set()
        if log_probs is not None and log_probs.response is not None:
            shapes.add(log_probs.response.shape)
        if tokens is not None and tokens.response is not None:
            shapes.add(tokens.response.shape)
        assert len(shapes) <= 1, (shapes, out)

        # Check the prompt tensors
        shapes = set()
        if log_probs is not None and log_probs.prompt is not None:
            shapes.add(log_probs.prompt.shape)
        if tokens is not None and tokens.prompt is not None:
            shapes.add(tokens.prompt.shape)

        if (
            log_probs is not None
            and log_probs.response is not None
            and log_probs.prompt is not None
        ):
            assert (
                log_probs.response.shape[-1] + log_probs.prompt.shape[-1]
                == log_probs.full.shape[-1]
            )
        if (
            tokens is not None
            and tokens.response is not None
            and tokens.prompt is not None
        ):
            assert (
                tokens.response.shape[-1] + tokens.prompt.shape[-1]
                == tokens.full.shape[-1]
            )

        assert len(shapes) <= 1, shapes

        # Check that if 'full' is defined, either both 'prompt' and 'response' must be set or neither of them
        if requested_log_probs:
            for obj_name, obj in [
                ("log_probs", log_probs),
                ("tokens", tokens),
                ("text", text),
            ]:
                if obj is not None and obj.get("full", as_list=True) is not None:
                    has_prompt = obj.get("prompt", as_list=True) is not None
                    has_response = obj.get("response", as_list=True) is not None
                    assert (has_prompt and has_response) or (
                        not has_prompt and not has_response
                    ), (
                        f"{obj_name}: if 'full' is defined, either both 'prompt' and 'response' must be set or neither of them. "
                        f"prompt={has_prompt}, response={has_response}, full={obj.full is not None}"
                    )


def create_batching_test_wrapper(
    wrapper_class,
    vllm_instance,
    transformers_instance,
    async_vllm_instance=None,
    use_async=False,
    **kwargs,
):
    """Helper function to create a wrapper for batching tests with proper error handling."""
    # Handle the case where vLLM is not available
    if wrapper_class == vLLMWrapper:
        try:
            if use_async and async_vllm_instance is not None:
                model, tokenizer = async_vllm_instance
            else:
                model, tokenizer = vllm_instance
        except Exception as e:
            if "vLLM compatibility issue" in str(e):
                pytest.skip("vLLM not available due to compatibility issues")
            raise
    else:
        model, tokenizer = transformers_instance

    return wrapper_class(
        model,
        tokenizer=tokenizer,
        input_mode="text",
        generate=True,
        return_log_probs=True,
        **kwargs,
    )


@pytest.fixture
def monkey_patch_forward_for_timing():
    """Fixture to monkey patch the forward method to add timing and batch size tracking."""
    # Track processing times and batch sizes
    processing_times = []
    batch_sizes = []
    processing_lock = threading.Lock()

    vllm_original_forward = vLLMWrapper.forward
    while hasattr(vllm_original_forward, "__wrapped__"):
        vllm_original_forward = vllm_original_forward.__wrapped__
    vLLMWrapper._original_forward_unwrapped = vllm_original_forward
    transformers_original_forward = TransformersWrapper.forward
    while hasattr(transformers_original_forward, "__wrapped__"):
        transformers_original_forward = transformers_original_forward.__wrapped__
    TransformersWrapper._original_forward_unwrapped = transformers_original_forward

    def slow_forward(self, td_input, **kwargs):
        """Slow version of forward to make batching observable."""
        start_time = time.time()

        # Simulate slow processing
        time.sleep(0.1)  # Fixed duration for consistency

        with processing_lock:
            batch_size = td_input.batch_size[0] if td_input.batch_dims > 0 else 1
            batch_sizes.append(batch_size)
            processing_times.append(time.time() - start_time)

        # Call the original forward method
        result = self._original_forward_unwrapped(td_input, **kwargs)
        return result

    # Patch the classes directly
    vLLMWrapper.slow_forward = _batching(slow_forward)
    TransformersWrapper.slow_forward = _batching(slow_forward)

    # Yield the tracking data
    yield {
        "processing_times": processing_times,
        "batch_sizes": batch_sizes,
        "processing_lock": processing_lock,
    }

    delattr(vLLMWrapper, "slow_forward")
    delattr(TransformersWrapper, "slow_forward")
    # delattr(vLLMWrapper, "_original_forward_unwrapped")
    # delattr(TransformersWrapper, "_original_forward_unwrapped")


@pytest.fixture
def monkey_patch_forward_for_instrumentation():
    """Fixture to monkey patch the forward method to add detailed processing event tracking."""

    # Track processing events
    processing_events = []
    processing_lock = threading.Lock()

    vllm_original_forward = vLLMWrapper.forward.__wrapped__
    while hasattr(vllm_original_forward, "__wrapped__"):
        vllm_original_forward = vllm_original_forward.__wrapped__
    vLLMWrapper._original_forward_unwrapped = vllm_original_forward
    transformers_original_forward = TransformersWrapper.forward
    while hasattr(transformers_original_forward, "__wrapped__"):
        transformers_original_forward = transformers_original_forward.__wrapped__
    TransformersWrapper._original_forward_unwrapped = transformers_original_forward

    def instrumented_forward(self, td_input, **kwargs):
        """Instrumented forward to track processing."""
        with processing_lock:
            processing_events.append(
                {
                    "timestamp": time.time(),
                    "batch_size": (
                        td_input.batch_size[0] if td_input.batch_dims > 0 else 1
                    ),
                    "thread_id": threading.current_thread().ident,
                }
            )

        # Call the original forward method
        return self._original_forward_unwrapped(td_input, **kwargs)

    # Patch the classes directly
    vLLMWrapper.instrumented_forward = _batching(instrumented_forward)
    TransformersWrapper.instrumented_forward = _batching(instrumented_forward)

    # Yield the tracking data
    yield {"processing_events": processing_events, "processing_lock": processing_lock}

    # Restore original methods
    delattr(vLLMWrapper, "instrumented_forward")
    delattr(TransformersWrapper, "instrumented_forward")
    # delattr(vLLMWrapper, "_original_forward_unwrapped")
    # delattr(TransformersWrapper, "_original_forward_unwrapped")


@pytest.mark.skipif(not _has_vllm, reason="vllm not available")
class TestWrappers:
    """Comprehensive tests for vLLMWrapper and TransformersWrapper covering all modalities and configurations."""

    # ================================================
    # Parameter name compatibility tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class,engine_instance",
        [
            (vLLMWrapper, "vllm_instance"),
            (vLLMWrapper, "async_vllm_instance"),
            (TransformersWrapperMaxTokens, "transformers_instance"),
        ],
        ids=["vllm_sync", "vllm_async", "transformers"],
    )
    def test_legacy_parameter_names(
        self,
        wrapper_class,
        engine_instance,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
    ):
        """Test that legacy parameter names are automatically converted to standardized names."""
        if engine_instance == "vllm_instance":
            model, tokenizer = vllm_instance
        elif engine_instance == "async_vllm_instance":
            model, tokenizer = async_vllm_instance
        else:  # transformers_instance
            model, tokenizer = transformers_instance

        # Test with legacy parameter names
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            generate_kwargs={
                "max_tokens": 10,  # Legacy vLLM name
                "n": 1,  # Legacy vLLM name
                "temperature": 0.7,
            },
        )

        # Test that the wrapper was created successfully
        assert wrapper is not None

        # Test that the parameters were properly converted
        if wrapper_class == vLLMWrapper:
            # Check that legacy names were converted to vLLM format
            assert (
                wrapper.sampling_params.max_tokens == 10
            )  # max_tokens -> max_tokens (no change)
            assert wrapper.sampling_params.n == 1  # n -> n (no change)
            assert wrapper.sampling_params.temperature == 0.7
        else:
            # Check that legacy names were converted to Transformers format
            assert (
                wrapper.generate_kwargs["max_new_tokens"] == 10
            )  # max_tokens -> max_new_tokens
            assert (
                wrapper.generate_kwargs["num_return_sequences"] == 1
            )  # n -> num_return_sequences
            assert wrapper.generate_kwargs["temperature"] == 0.7

    @pytest.mark.parametrize(
        "wrapper_class,engine_instance",
        [
            (vLLMWrapper, "vllm_instance"),
            (vLLMWrapper, "async_vllm_instance"),
            (TransformersWrapperMaxTokens, "transformers_instance"),
        ],
        ids=["vllm_sync", "vllm_async", "transformers"],
    )
    def test_parameter_conflict_resolution(
        self,
        wrapper_class,
        engine_instance,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
    ):
        """Test that parameter conflicts are resolved correctly when both legacy and standardized names are used."""
        if engine_instance == "vllm_instance":
            model, tokenizer = vllm_instance
        elif engine_instance == "async_vllm_instance":
            model, tokenizer = async_vllm_instance
        else:  # transformers_instance
            model, tokenizer = transformers_instance

        # Test with conflicting parameters - legacy name should win
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            generate_kwargs={
                "max_tokens": 20,  # Legacy name
                "max_new_tokens": 10,  # Standardized name
                "n": 2,  # Legacy name
                "num_return_sequences": 1,  # Standardized name
                "temperature": 0.7,
            },
        )

        # Test that the wrapper was created successfully
        assert wrapper is not None

        # Test that the parameters were properly resolved
        if wrapper_class == vLLMWrapper:
            # Legacy names should win
            assert wrapper.sampling_params.max_tokens == 20  # max_tokens wins
            assert wrapper.sampling_params.n == 2  # n wins
            assert wrapper.sampling_params.temperature == 0.7
        else:
            # Legacy names should be converted to standardized names
            assert (
                wrapper.generate_kwargs["max_new_tokens"] == 20
            )  # max_tokens -> max_new_tokens
            assert (
                wrapper.generate_kwargs["num_return_sequences"] == 2
            )  # n -> num_return_sequences
            assert wrapper.generate_kwargs["temperature"] == 0.7

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize(
        "vllm_backend", ["sync", "async"], ids=["sync_vllm", "async_vllm"]
    )
    def test_parameter_validation(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        vllm_backend,
    ):
        """Test that parameter validation works correctly."""
        if wrapper_class == vLLMWrapper:
            if vllm_backend == "async":
                model, tokenizer = async_vllm_instance
            else:
                model, tokenizer = vllm_instance
        else:
            # For transformers, vllm_backend parameter is ignored
            model, tokenizer = transformers_instance

        # Test invalid temperature
        with pytest.raises(ValueError, match="Temperature must be non-negative"):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                input_mode="text",
                generate=True,
                generate_kwargs={"temperature": -0.1},
            )

        # Test invalid top_p
        with pytest.raises(ValueError, match="top_p must be between 0 and 1"):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                input_mode="text",
                generate=True,
                generate_kwargs={"top_p": 1.5},
            )

        # Test invalid top_k
        with pytest.raises(ValueError, match="top_k must be positive"):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                input_mode="text",
                generate=True,
                generate_kwargs={"top_k": 0},
            )

        # Test invalid repetition_penalty
        with pytest.raises(ValueError, match="repetition_penalty must be positive"):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                input_mode="text",
                generate=True,
                generate_kwargs={"repetition_penalty": 0.0},
            )

        # Test conflicting do_sample and temperature
        with pytest.raises(
            ValueError, match="When do_sample=False.*temperature must be 0"
        ):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                input_mode="text",
                generate=True,
                generate_kwargs={"do_sample": False, "temperature": 0.7},
            )

    # ================================================
    # History Input Mode Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize(
        "vllm_backend", ["sync", "async"], ids=["sync_vllm", "async_vllm"]
    )
    @pytest.mark.parametrize("generate", [True, False], ids=["generate", "no_generate"])
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_history_input_mode(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        vllm_backend,
        sample_history,
        sample_history_assistant,
        generate,
        pad_output,
        batch_size,
    ):
        """Test history input mode with various configurations."""

        if wrapper_class == vLLMWrapper:
            if vllm_backend == "async":
                model, tokenizer = async_vllm_instance
            else:
                model, tokenizer = vllm_instance
        else:
            # For transformers, vllm_backend parameter is ignored
            model, tokenizer = transformers_instance
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=generate,
            pad_output=pad_output,
        )

        # Check input keys
        assert (
            wrapper.in_keys == [("history", "prompt")]
            if generate
            else [("history", "full")]
        )

        # Check output keys - always return everything
        expected_out_keys = ["text", "masks", "tokens", "log_probs", "history"]
        assert wrapper.out_keys == expected_out_keys

        # Create input data
        if generate:
            data = TensorDict(
                history=ChatHistory(prompt=sample_history),
                batch_size=(2,),
            )
        else:
            data = TensorDict(
                history=ChatHistory(full=sample_history_assistant),
                batch_size=(2,),
            )
        if batch_size == "null":
            data = data[0]

        # Run wrapper
        result = wrapper(data)
        check_output_shapes(result, pad_output, requested_log_probs=not generate)

        # Check output structure
        for key in expected_out_keys:
            assert key in result
            assert hasattr(result[key], "__class__")

        # Check specific outputs - always check everything
        text_obj = result["text"]
        assert hasattr(text_obj, "prompt")
        assert hasattr(text_obj, "response")
        assert hasattr(text_obj, "full")

        if generate:
            assert text_obj.response is not None
            if batch_size == "null":
                assert isinstance(text_obj.response, str)
            else:
                assert isinstance(text_obj.response, list)

            assert isinstance(text_obj.response[0], str)

        tokens_obj = result["tokens"]
        if pad_output:
            assert hasattr(tokens_obj, "prompt")
            assert hasattr(tokens_obj, "response")
            assert hasattr(tokens_obj, "full")
            assert hasattr(tokens_obj, "padded")
        padded = tokens_obj.padded
        if isinstance(padded, bool):
            assert padded == pad_output
        else:
            assert all(pad == pad_output for pad in padded)

        if generate:
            if pad_output:
                assert tokens_obj.response is not None
            else:
                assert tokens_obj.get("response", as_list=True) is not None
            if not pad_output:
                response_tokens = result["tokens"].get("response", as_list=True)
                if batch_size == "null":
                    assert isinstance(response_tokens, torch.Tensor)
                else:
                    assert isinstance(response_tokens, list)
            else:
                assert isinstance(tokens_obj.response, torch.Tensor)

        masks_obj = result["masks"]
        if pad_output:
            assert hasattr(masks_obj, "all_attention_mask")
            assert hasattr(masks_obj, "all_assistant_mask")
            assert hasattr(masks_obj, "padded")
        padded = masks_obj.padded
        if isinstance(padded, bool):
            assert padded == pad_output
        else:
            assert all(pad == pad_output for pad in padded)

        log_probs_obj = result["log_probs"]
        if pad_output:
            assert hasattr(log_probs_obj, "prompt")
            assert hasattr(log_probs_obj, "response")
            assert hasattr(log_probs_obj, "full")
            assert hasattr(log_probs_obj, "padded")
        padded = log_probs_obj.padded
        if isinstance(padded, bool):
            assert padded == pad_output
        else:
            assert all(pad == pad_output for pad in padded)

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize(
        "vllm_backend", ["sync", "async"], ids=["sync_vllm", "async_vllm"]
    )
    def test_single_history_item_unsqueeze(
        self,
        sample_history,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        vllm_backend,
    ):
        """Test that the wrapper can handle a single history item."""
        pad_output = False
        generate = True
        if wrapper_class == vLLMWrapper:
            if vllm_backend == "async":
                model, tokenizer = async_vllm_instance
            else:
                model, tokenizer = vllm_instance
        else:
            # For transformers, vllm_backend parameter is ignored
            model, tokenizer = transformers_instance
        wrapper = wrapper_class(model, tokenizer=tokenizer, input_mode="history")

        data = TensorDict(
            history=ChatHistory(prompt=sample_history[:, 0], batch_size=(2,)),
            batch_size=(2,),
        )
        result = wrapper(data)
        check_output_shapes(result, pad_output, requested_log_probs=not generate)

    # ================================================
    # Text Input Mode Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize(
        "vllm_backend", ["sync", "async"], ids=["sync_vllm", "async_vllm"]
    )
    @pytest.mark.parametrize("generate", [True, False], ids=["generate", "no_generate"])
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_text_input_mode(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        vllm_backend,
        sample_text,
        generate,
        pad_output,
        batch_size,
    ):
        """Test text input mode with various configurations."""
        if wrapper_class == vLLMWrapper:
            if vllm_backend == "async":
                model, tokenizer = async_vllm_instance
            else:
                model, tokenizer = vllm_instance
        else:
            # For transformers, vllm_backend parameter is ignored
            model, tokenizer = transformers_instance
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=generate,
            pad_output=pad_output,
        )

        # Check input keys
        if generate:
            assert wrapper.in_keys == [("text", "prompt")]
        else:
            assert wrapper.in_keys == [("text", "full")]

        # Create input data
        if generate:
            data = TensorDict(text=Text(prompt=sample_text), batch_size=(2,))
        else:
            data = TensorDict(text=Text(full=sample_text), batch_size=(2,))
        if batch_size == "null":
            data = data[0]

        # Run wrapper
        result = wrapper(data)
        check_output_shapes(result, pad_output, requested_log_probs=not generate)

        # Check output structure - always return everything
        expected_keys = ["text", "masks", "tokens", "log_probs"]
        for key in expected_keys:
            assert key in result

        # Check text output
        text_obj = result["text"]
        if generate:
            if batch_size == "null":
                assert text_obj.prompt == sample_text[0]
            else:
                assert text_obj.prompt == sample_text
        else:
            if batch_size == "null":
                assert text_obj.full == sample_text[0]
            else:
                assert text_obj.full == sample_text
        if generate:
            assert text_obj.response is not None

        # Check tokens output
        tokens_obj = result["tokens"]
        if generate:
            if not pad_output:
                response_tokens = tokens_obj.get("response", as_list=True)
                if batch_size == "null":
                    assert isinstance(response_tokens, torch.Tensor)
                else:
                    assert isinstance(response_tokens, list)
            else:
                assert isinstance(tokens_obj.response, torch.Tensor)

    # ================================================
    # Tokens Input Mode Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class,engine_instance",
        [
            (vLLMWrapper, "vllm_instance"),
            (vLLMWrapper, "async_vllm_instance"),
            (TransformersWrapperMaxTokens, "transformers_instance"),
        ],
        ids=["vllm_sync", "vllm_async", "transformers"],
    )
    @pytest.mark.parametrize("generate", [True, False], ids=["generate", "no_generate"])
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_tokens_input_mode(
        self,
        wrapper_class,
        engine_instance,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        sample_tokens,
        generate,
        pad_output,
        batch_size,
    ):
        """Test tokens input mode with various configurations."""
        if engine_instance == "vllm_instance":
            model, tokenizer = vllm_instance
        elif engine_instance == "async_vllm_instance":
            model, tokenizer = async_vllm_instance
        else:  # transformers_instance
            model, tokenizer = transformers_instance

        input_ids, attention_mask = sample_tokens

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="tokens",
            attention_mask_key="attention_mask",
            generate=generate,
            pad_output=pad_output,
        )

        # Check input keys
        assert (
            wrapper.in_keys == [("tokens", "prompt")]
            if generate
            else [("tokens", "full")]
        )

        # Create input data
        data = TensorDict(
            tokens=Tokens(prompt=input_ids) if generate else Tokens(full=input_ids),
            attention_mask=attention_mask,
            batch_size=(2,),
        )
        if batch_size == "null":
            data = data[0]

        # Run wrapper
        result = wrapper(data)
        check_output_shapes(result, pad_output, requested_log_probs=not generate)

        # Check output structure
        expected_keys = ["masks", "tokens", "log_probs"]
        for key in expected_keys:
            assert key in result

        # Check tokens output
        tokens_obj = result["tokens"]
        if generate:
            if not pad_output:
                response_tokens = result["tokens"].get("response", as_list=True)
                if batch_size == "null":
                    assert isinstance(response_tokens, torch.Tensor)
                else:
                    assert isinstance(response_tokens, list)
            else:
                assert isinstance(tokens_obj.response, torch.Tensor)

    # ================================================
    # Error Handling Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize(
        "vllm_backend", ["sync", "async"], ids=["sync_vllm", "async_vllm"]
    )
    def test_invalid_input_mode(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        vllm_backend,
    ):
        """Test that invalid input_mode raises an error."""
        if wrapper_class == vLLMWrapper:
            if vllm_backend == "async":
                model, tokenizer = async_vllm_instance
            else:
                model, tokenizer = vllm_instance
        else:
            # For transformers, vllm_backend parameter is ignored
            model, tokenizer = transformers_instance

        with pytest.raises(ValueError, match="input_mode must be one of"):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                input_mode="invalid_mode",
            )

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    def test_missing_input_key(
        self, wrapper_class, vllm_instance, transformers_instance, sample_history
    ):
        """Test that missing input key raises an error."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            input_key="history",
        )

        # Create data without the required key
        data = TensorDict(batch_size=(2,))

        with pytest.raises(ValueError, match="Expected 'history' key"):
            wrapper(data)

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    def test_invalid_history_type(
        self, wrapper_class, vllm_instance, transformers_instance
    ):
        """Test that invalid history type raises an error."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
        )

        # Create data with wrong type
        data = TensorDict(
            history=ChatHistory(prompt="not a history object"), batch_size=(2,)
        )

        with pytest.raises(TypeError, match="Expected History object"):
            wrapper(data)

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_generate_false_without_log_probs(
        self, wrapper_class, vllm_instance, transformers_instance, batch_size
    ):
        """Test that generate=False without return_log_probs=True raises an error."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        with pytest.raises(ValueError, match="return_log_probs must be True"):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                generate=False,
                return_log_probs=False,
            )

    # ================================================
    # Batch Size Tests
    # ================================================

    @pytest.mark.parametrize(
        "batch_size", [1, 2, 3], ids=["batch_size_1", "batch_size_2", "batch_size_3"]
    )
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    def test_batch_sizes(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        batch_size,
        pad_output,
    ):
        """Test wrapper with different batch sizes."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        # Create history with specified batch size
        chats = [
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Question {i}?"},
            ]
            for i in range(batch_size)
        ]
        history = History.from_chats(chats)

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            return_log_probs=True,
            pad_output=pad_output,
        )

        data = TensorDict(history=ChatHistory(prompt=history), batch_size=(batch_size,))
        result = wrapper(data)
        check_output_shapes(
            result, pad_output=wrapper.pad_output, requested_log_probs=False
        )

        # Check that all expected keys are present
        expected_keys = ["text", "masks", "tokens", "log_probs"]
        for key in expected_keys:
            assert key in result

        # Check batch size consistency
        if pad_output:
            # For padded output, tensors should have the correct batch dimension
            assert len(result["text"].response) == batch_size
            assert len(result["tokens"].response) == batch_size
        else:
            # For unpadded output, use as_list=True to get lists
            response_text = result["text"].get("response", as_list=True)
            response_tokens = result["tokens"].get("response", as_list=True)
            assert len(response_text) == batch_size
            assert len(response_tokens) == batch_size

    # ================================================
    # Custom Input Key Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_custom_input_key(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        sample_history,
        batch_size,
    ):
        """Test wrapper with custom input key."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            input_key=("custom_history_key", "prompt"),
            generate=True,
            return_log_probs=True,
        )

        # Check input keys
        assert wrapper.in_keys == [("custom_history_key", "prompt")]

        # Create data with custom key
        data = TensorDict(
            custom_history_key=ChatHistory(prompt=sample_history), batch_size=(2,)
        )
        if batch_size == "null":
            data = data[0]
        result = wrapper(data)
        check_output_shapes(
            result, pad_output=wrapper.pad_output, requested_log_probs=False
        )

        # Check that wrapper works correctly
        expected_keys = ["text", "masks", "tokens", "log_probs"]
        for key in expected_keys:
            assert key in result

    # ================================================
    # Selective Output Tests
    # ================================================

    @pytest.mark.parametrize(
        "return_log_probs", [True, False], ids=["log_probs", "no_log_probs"]
    )
    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_selective_outputs(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        sample_history,
        return_log_probs,
        batch_size,
    ):
        """Test wrapper with selective output configurations."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            return_log_probs=return_log_probs,
        )

        # Check output keys
        expected_out_keys = []
        if wrapper.return_text:
            expected_out_keys.append("text")
        if wrapper.return_masks:
            expected_out_keys.append("masks")
        if wrapper.return_tokens:
            expected_out_keys.append("tokens")
        if return_log_probs:
            expected_out_keys.append("log_probs")
        if wrapper.return_history:
            expected_out_keys.append("history")

        assert wrapper.out_keys == expected_out_keys

        # Run wrapper
        data = TensorDict(history=ChatHistory(prompt=sample_history), batch_size=(2,))
        if batch_size == "null":
            data = data[0]
        result = wrapper(data)
        check_output_shapes(
            result, pad_output=wrapper.pad_output, requested_log_probs=False
        )

        # Check that only expected keys are present
        for key in expected_out_keys:
            assert key in result

        # Check that unexpected keys are not present
        all_possible_keys = ["text", "masks", "tokens", "log_probs"]
        for key in all_possible_keys:
            if key not in expected_out_keys:
                assert key not in result

    # ================================================
    # Log-probs Only Mode Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_log_probs_only_mode(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        sample_history_assistant,
        batch_size,
    ):
        """Test wrapper in log-probs only mode (generate=False)."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,  # Only compute log-probs
            return_log_probs=True,  # Must be True when generate=False
        )

        data = TensorDict(
            history=ChatHistory(full=sample_history_assistant), batch_size=(2,)
        )
        if batch_size == "null":
            data = data[0]
        result = wrapper(data)
        check_output_shapes(
            result, pad_output=wrapper.pad_output, requested_log_probs=True
        )

        # Check that log_probs are present
        assert "log_probs" in result

        # Check that response_text is None (no generation)
        assert result["text"].response is None

        # Check that prompt_logprobs are present
        log_probs_obj = result["log_probs"]
        assert log_probs_obj.get("full", as_list=True) is not None

    # ================================================
    # TensorClass Structure Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_tensorclass_structure(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        sample_history,
        batch_size,
    ):
        """Test that TensorClass objects have the correct structure."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance
        pad_output = False

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            return_log_probs=True,
        )

        data = TensorDict(history=ChatHistory(prompt=sample_history), batch_size=(2,))
        if batch_size == "null":
            data = data[0]
        result = wrapper(data)

        # Test Text TensorClass
        text_obj = result["text"]
        assert hasattr(text_obj, "prompt")
        assert hasattr(text_obj, "response")
        assert hasattr(text_obj, "full")

        # Test Tokens TensorClass
        tokens_obj = result["tokens"]
        if pad_output:
            # if not padded, we will fail to stack
            assert hasattr(tokens_obj, "prompt")
            assert hasattr(tokens_obj, "response")
            assert hasattr(tokens_obj, "full")
            assert hasattr(tokens_obj, "padded")
        else:
            assert (
                tokens_obj.get("response", as_list=True) is not None
            )  # if not padded, we will fail to stack

        # Test LogProbs TensorClass
        log_probs_obj = result["log_probs"]
        if pad_output:
            # if not padded, we will fail to stack
            assert hasattr(log_probs_obj, "prompt")
            assert hasattr(log_probs_obj, "response")
            assert hasattr(log_probs_obj, "full")
            assert hasattr(log_probs_obj, "padded")
        else:
            assert (
                log_probs_obj.get("response", as_list=True) is not None
            )  # if not padded, we will fail to stack

        # Test Masks TensorClass
        masks_obj = result["masks"]
        if pad_output:
            # if not padded, we will fail to stack
            assert hasattr(masks_obj, "all_attention_mask")
            assert hasattr(masks_obj, "all_assistant_mask")
            assert hasattr(masks_obj, "padded")

    # ================================================
    # Unpadded Output Tests (with as_list=True)
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_unpadded_output_with_as_list(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        sample_history,
        batch_size,
    ):
        """Test unpadded output using as_list=True to avoid stacking issues."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            return_log_probs=True,
            pad_output=False,  # Unpadded output
        )

        data = TensorDict(history=ChatHistory(prompt=sample_history), batch_size=(2,))
        if batch_size == "null":
            data = data[0]
        result = wrapper(data)
        check_output_shapes(
            result, pad_output=wrapper.pad_output, requested_log_probs=False
        )

        # Use as_list=True to get lists instead of trying to stack
        text_list = result.get("text", as_list=True)
        tokens_list = result.get("tokens", as_list=True)
        log_probs_list = result.get("log_probs", as_list=True)

        # Check that we get lists
        if batch_size == "null":
            assert isinstance(text_list.response, str)
            assert isinstance(tokens_list.get("response", as_list=True), torch.Tensor)
            assert isinstance(
                log_probs_list.get("response", as_list=True), torch.Tensor
            )
        else:
            assert isinstance(text_list.response, list)
            assert isinstance(tokens_list.get("response", as_list=True), list)
            assert isinstance(log_probs_list.get("response", as_list=True), list)

            # Check list lengths
            assert len(text_list.response) == 2
            assert len(tokens_list.get("response", as_list=True)) == 2
            assert len(log_probs_list.get("response", as_list=True)) == 2

            # Check that individual elements are tensors
            assert isinstance(text_list.response[0], str)
            assert isinstance(
                tokens_list.get("response", as_list=True)[0], torch.Tensor
            )
            assert isinstance(
                log_probs_list.get("response", as_list=True)[0], torch.Tensor
            )

    @pytest.mark.parametrize("num_samples", [2], ids=["num_samples_2"])
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize(
        "return_log_probs", [True, False], ids=["log_probs", "no_log_probs"]
    )
    @pytest.mark.parametrize(
        "input_mode", ["history", "text", "tokens"], ids=["history", "text", "tokens"]
    )
    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize("batch_size", ["null", 2])
    def test_num_samples(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        sample_history,
        sample_text,
        sample_tokens,
        num_samples,
        pad_output,
        return_log_probs,
        input_mode,
        batch_size,
    ):
        """Test wrapper with num_samples."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=True,
            return_log_probs=return_log_probs,
            pad_output=pad_output,
            num_samples=num_samples,
        )
        if input_mode == "history":
            data = TensorDict(
                history=ChatHistory(prompt=sample_history), batch_size=(2,)
            )
        elif input_mode == "text":
            data = TensorDict(text=Text(prompt=sample_text), batch_size=(2,))
        elif input_mode == "tokens":
            data = TensorDict(tokens=Tokens(prompt=sample_tokens[0]), batch_size=(2,))
        else:
            raise ValueError(f"Invalid input mode: {input_mode}")
        if batch_size == "null":
            data = data[0]
        result = wrapper(data)
        if batch_size == "null":
            assert result.batch_size == (num_samples,)
        else:
            assert result.batch_size == (2, num_samples)
        check_output_shapes(
            result, pad_output=wrapper.pad_output, requested_log_probs=False
        )


class TestKLTransforms:
    """Comprehensive tests for KL-related transforms with different input modes and configurations."""

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize(
        "assistant_only", [True, False], ids=["assistant_only", "all_tokens"]
    )
    @pytest.mark.parametrize(
        "input_mode", ["history", "text", "tokens"], ids=["history", "text", "tokens"]
    )
    def test_retrieve_log_prob_input_modes(
        self,
        transformers_instance,
        sample_history_assistant,
        sample_text,
        sample_tokens,
        pad_output,
        assistant_only,
        input_mode,
    ):
        """Test RetrieveLogProb with different input modes and assistant_only settings."""
        model, tokenizer = transformers_instance

        # Skip invalid combinations
        if assistant_only and input_mode != "history":
            pytest.skip("assistant_only=True requires input_mode='history'")

        # Create test data based on input mode
        if input_mode == "history":
            history = sample_history_assistant
            data = TensorDict(history=ChatHistory(full=history), batch_size=(2,))
        elif input_mode == "text":
            history = None  # Not used in text mode
            prompts = sample_text
            data = TensorDict(text=Text(full=prompts), batch_size=(2,))
        elif input_mode == "tokens":
            history = None  # Not used in tokens mode
            prompts = sample_tokens
            data = TensorDict(
                tokens=Tokens(full=prompts[0]),
                masks=Masks(all_attention_mask=prompts[1]),
                batch_size=(2,),
            )
        else:
            raise ValueError(f"Invalid input_mode: {input_mode}")

        # Create reference model with appropriate input mode
        ref_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=False,
            pad_output=pad_output,
        )

        # Create RetrieveLogProb transform
        transform = RetrieveLogProb(
            ref_model,
            assistant_only=assistant_only,
            tokenizer=tokenizer,
        )

        # Apply transform
        result = transform(data)

        # The log-probs key should be based on the model's log_probs_key
        log_probs_key = (ref_model.log_probs_key, "full")
        assert log_probs_key in result

        # Check log-probs structure
        if pad_output:
            log_probs = result.get(log_probs_key)
            assert isinstance(log_probs, torch.Tensor)
            assert log_probs.shape[0] == 2  # batch size
        else:
            # For unpadded output, we get a list of tensors
            log_probs = result.get(log_probs_key, as_list=True)
            assert isinstance(log_probs, list)
            assert len(log_probs) == 2  # batch size

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize(
        "assistant_only", [True, False], ids=["assistant_only", "all_tokens"]
    )
    @pytest.mark.parametrize(
        "input_mode", ["history", "text", "tokens"], ids=["history", "text", "tokens"]
    )
    def test_retrieve_kl_input_modes(
        self,
        transformers_instance,
        sample_history_assistant,
        sample_text,
        sample_tokens,
        pad_output,
        assistant_only,
        input_mode,
    ):
        """Test RetrieveKL with different input modes and assistant_only settings."""
        model, tokenizer = transformers_instance

        # Skip invalid combinations
        if assistant_only and input_mode != "history":
            pytest.skip("assistant_only=True requires input_mode='history'")

        # Create test data based on input mode
        if input_mode == "history":
            history = sample_history_assistant
            data = TensorDict(history=ChatHistory(full=history), batch_size=(2,))
        elif input_mode == "text":
            history = None  # Not used in text mode
            prompts = sample_text
            data = TensorDict(text=Text(full=prompts), batch_size=(2,))
        elif input_mode == "tokens":
            history = None  # Not used in tokens mode
            prompts = sample_tokens
            data = TensorDict(
                tokens=Tokens(full=prompts[0]),
                masks=Masks(all_attention_mask=prompts[1]),
                batch_size=(2,),
            )
        else:
            raise ValueError(f"Invalid input_mode: {input_mode}")

        # Create generation and reference models with appropriate input mode
        gen_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=False,
            pad_output=pad_output,
            log_probs_key="gen_log_probs",
        )

        ref_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=False,
            pad_output=pad_output,
            log_probs_key="ref_log_probs",
        )

        # Create RetrieveKL transform
        transform = RetrieveKL(
            gen_model=gen_model,
            ref_model=ref_model,
            assistant_only=assistant_only,
            tokenizer=tokenizer,
            gen_log_probs_full_key=("gen_log_probs", "full"),
            ref_log_probs_full_key=("ref_log_probs", "full"),
        )

        # Apply transform
        data = data.to_lazystack(0)
        result = transform(data)

        # Check that KL is present
        # Check that both log-probs and KL are present
        assert ("gen_log_probs", "full") in result
        assert ("ref_log_probs", "full") in result
        assert "kl_penalty" in result

        # Check KL structure
        if pad_output:
            kl = result.get("kl_penalty")
            assert isinstance(kl, torch.Tensor)
            assert kl.shape[0] == 2  # batch size
        else:
            kl = result.get("kl_penalty", as_list=True)
            # For unpadded output, we get a list of tensors
            assert isinstance(kl, list)
            assert len(kl) == 2  # batch size

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    def test_retrieve_log_prob_assistant_only_validation(
        self, transformers_instance, sample_text
    ):
        """Test that assistant_only=True with non-history input_mode raises an error."""
        model, tokenizer = transformers_instance

        # Create reference model with text input mode
        ref_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=False,
            return_log_probs=True,
            pad_output=True,
        )

        # This should raise an error
        with pytest.raises(
            ValueError, match="The model must have `input_mode='history'` when"
        ):
            RetrieveLogProb(
                ref_model,
                assistant_only=True,  # This should fail with text input_mode
                tokenizer=tokenizer,
            )

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    def test_retrieve_kl_assistant_only_validation(
        self, transformers_instance, sample_text
    ):
        """Test that assistant_only=True with non-history input_mode raises an error."""
        model, tokenizer = transformers_instance

        # Create models with text input mode
        gen_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=False,
            return_log_probs=True,
            pad_output=True,
            log_probs_key="gen_log_probs",
        )

        ref_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=False,
            return_log_probs=True,
            pad_output=True,
            log_probs_key="ref_log_probs",
        )

        # This should raise an error
        with pytest.raises(
            ValueError, match="The model must have `input_mode='history'` when"
        ):
            RetrieveKL(
                gen_model=gen_model,
                ref_model=ref_model,
                assistant_only=True,  # This should fail with text input_mode
                tokenizer=tokenizer,
            )

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    def test_retrieve_kl_pad_output_consistency(
        self, transformers_instance, sample_history_assistant, pad_output
    ):
        """Test that RetrieveKL enforces pad_output consistency between models."""
        model, tokenizer = transformers_instance

        # Create models with different pad_output settings
        gen_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            log_probs_key="gen_log_probs",
        )

        ref_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
            pad_output=not pad_output,  # Different pad_output setting
            log_probs_key="ref_log_probs",
        )

        # This should raise an error
        with pytest.raises(ValueError, match="pad_output mismatch"):
            RetrieveKL(
                gen_model=gen_model,
                ref_model=ref_model,
                assistant_only=False,
                tokenizer=tokenizer,
            )

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    def test_kl_computation_transform(
        self, transformers_instance, sample_history_assistant, pad_output
    ):
        """Test the KLComputation transform directly."""
        model, tokenizer = transformers_instance

        # Create models
        gen_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            log_probs_key="gen_log_probs",
        )

        ref_model = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            log_probs_key="ref_log_probs",
        )

        # Create data
        data = TensorDict(
            history=ChatHistory(full=sample_history_assistant), batch_size=(2,)
        )

        # Get log-probs from both models
        data = data.to_lazystack(0)
        gen_result = gen_model(data)
        ref_result = ref_model(data)

        # Create next tensordict with log-probs and reward
        next_td = TensorDict(batch_size=(2,)).to_lazystack(0)
        next_td.update(gen_result, keys_to_update=[("gen_log_probs", "full")])
        next_td.update(ref_result, keys_to_update=[("ref_log_probs", "full")])
        next_td.update({"reward": torch.randn(2, 1, 1)})

        # Create KLComputation transform
        kl_transform = KLComputation(
            gen_log_probs_full_key=("gen_log_probs", "full"),
            ref_log_probs_full_key=("ref_log_probs", "full"),
            kl_key="kl",
            add_to_reward=True,
            coeff=1.0,
        )

        # Apply transform
        result = kl_transform(data.set("next", next_td))

        # Check that KL is computed
        result = result["next"]
        assert "kl" in result

        if pad_output:
            kl = result.get("kl")
            assert isinstance(kl, torch.Tensor)
            assert kl.shape[0] == 2  # batch size
        else:
            kl = result.get("kl", as_list=True)
            assert isinstance(kl, list)
            assert len(kl) == 2  # batch size

        # Check that reward is modified
        assert "reward" in result
        reward = result.get("reward", as_list=True)
        assert reward is not None


@pytest.mark.gpu
class TestLogProbsComparison:
    """Test log-probability consistency between vLLM and Transformers wrappers."""

    @staticmethod
    def _get_padded(result, key, padding_value):
        value = result.get(
            key,
            as_padded_tensor=True,
            padding_side="left",
            padding_value=padding_value,
        )
        if value is not None:
            return value
        value = result.get(key, as_list=True)
        if value is None:
            return None
        return pad_sequence(
            [
                item if isinstance(item, torch.Tensor) else torch.tensor(item)
                for item in value
            ],
            batch_first=True,
            padding_value=padding_value,
            padding_side="left",
        )

    @classmethod
    def _padded_tokens_log_probs_and_masks(cls, result, pad_token_id):
        tokens = cls._get_padded(result, ("tokens", "full"), pad_token_id)
        log_probs = cls._get_padded(result, ("log_probs", "full"), 0.0)
        attention_mask = cls._get_padded(result, ("masks", "all_attention_mask"), 0)
        assistant_mask = cls._get_padded(result, ("masks", "all_assistant_mask"), 0)
        assert tokens is not None
        assert log_probs is not None
        assert attention_mask is not None
        attention_mask = attention_mask.bool()
        if assistant_mask is not None:
            assistant_mask = assistant_mask.bool()
        assert tokens.shape == log_probs.shape == attention_mask.shape
        if assistant_mask is not None:
            assert assistant_mask.shape == tokens.shape
        return tokens, log_probs, attention_mask, assistant_mask

    @staticmethod
    def _response_token_list(result, pad_token_id):
        response = result.get(
            ("tokens", "response"),
            as_padded_tensor=True,
            padding_side="right",
            padding_value=pad_token_id,
        )
        if response is not None:
            return [row[row != pad_token_id].long() for row in response]
        response = result.get(("tokens", "response"), as_list=True)
        assert response is not None
        return [tokens.long() for tokens in response]

    @staticmethod
    def _suffix_token_mask(tokens, attention_mask, response_tokens):
        mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        for i, response in enumerate(response_tokens):
            assert response.numel()
            attended = attention_mask[i].nonzero(as_tuple=False).squeeze(-1)
            full_tokens = tokens[i, attended].long()
            assert response.numel() <= full_tokens.numel()
            torch.testing.assert_close(full_tokens[-response.numel() :], response)
            mask[i, attended[-response.numel() :]] = True
        return mask

    @classmethod
    def _assert_backend_log_probs_match(
        cls,
        backend_result,
        transformers_result,
        response_tokens,
        pad_token_id,
        *,
        use_assistant_mask,
    ):
        (
            backend_tokens,
            backend_log_probs,
            backend_attention_mask,
            backend_assistant_mask,
        ) = cls._padded_tokens_log_probs_and_masks(backend_result, pad_token_id)
        (
            transformers_tokens,
            transformers_log_probs,
            transformers_attention_mask,
            transformers_assistant_mask,
        ) = cls._padded_tokens_log_probs_and_masks(transformers_result, pad_token_id)

        torch.testing.assert_close(backend_attention_mask, transformers_attention_mask)
        torch.testing.assert_close(
            backend_tokens[backend_attention_mask].long(),
            transformers_tokens[transformers_attention_mask].long(),
        )

        if use_assistant_mask:
            assert backend_assistant_mask is not None
            assert transformers_assistant_mask is not None
            torch.testing.assert_close(
                backend_assistant_mask, transformers_assistant_mask
            )
            for i, response in enumerate(response_tokens):
                selected = backend_tokens[i, backend_assistant_mask[i]].long()
                torch.testing.assert_close(selected, response)
            comparison_mask = backend_assistant_mask
        else:
            response_mask = cls._suffix_token_mask(
                backend_tokens, backend_attention_mask, response_tokens
            )
            comparison_mask = response_mask

        assert comparison_mask.any()
        backend_selected = backend_log_probs[comparison_mask].float()
        transformers_selected = transformers_log_probs[comparison_mask].float()
        assert torch.isfinite(backend_selected).all()
        assert torch.isfinite(transformers_selected).all()
        torch.testing.assert_close(
            backend_selected, transformers_selected, atol=3e-1, rtol=1e-1
        )
        delta = backend_selected - transformers_selected
        abs_delta = delta.abs()
        mse = delta.square().mean().item()
        max_abs = abs_delta.max().item()
        mean_abs = abs_delta.mean().item()
        importance_weights = torch.exp(delta.double())
        ess = importance_weights.sum().square() / (
            importance_weights.square().sum() * importance_weights.numel()
        )
        ess = ess.item()
        assert ess > 0.99, (
            "Backend and Transformers log-probs diverged: "
            f"{ess=:.6f}, {mse=:.6f}, {mean_abs=:.6f}, {max_abs=:.6f}"
        )

    @pytest.mark.skipif(not _has_vllm, reason="vllm not available")
    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize(
        "input_mode", ["history", "text", "tokens"], ids=["history", "text", "tokens"]
    )
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    def test_log_probs_consistency(
        self,
        vllm_instance,
        transformers_instance,
        input_mode,
        pad_output,
        sample_history,
        sample_text,
        sample_tokens,
    ):
        """Test that log-probabilities are consistent between vLLM and Transformers wrappers."""
        vllm_model, vllm_tokenizer = vllm_instance
        tf_model, tf_tokenizer = transformers_instance

        # Create test data based on input mode
        if input_mode == "history":
            history = sample_history
            data = TensorDict(history=history, batch_size=(2,))
            input_key = "history"
        elif input_mode == "text":
            history = None  # Not used in text mode
            prompts = sample_text
            data = TensorDict(text=prompts, batch_size=(2,))
            input_key = "text"
        elif input_mode == "tokens":
            history = None  # Not used in tokens mode
            prompts = sample_tokens
            data = TensorDict(
                input_ids=prompts[0],
                attention_mask=prompts[1],
                batch_size=(2,),
            )
            input_key = "input_ids"
        else:
            raise ValueError(f"Invalid input_mode: {input_mode}")

        # Create vLLM wrapper for generation
        vllm_gen_wrapper = vLLMWrapper(
            vllm_model,
            tokenizer=vllm_tokenizer,
            input_mode=input_mode,
            input_key=input_key,
            generate=True,
            pad_output=pad_output,
            return_log_probs=False,
            generate_kwargs={
                "max_tokens": 5,
                "temperature": 0.0,
                "ignore_eos": True,
            },  # Deterministic fixed-length response
        )

        # Step 1: Generate the canonical response tokens with vLLM.
        vllm_gen_result = vllm_gen_wrapper(data.copy())
        response_tokens = self._response_token_list(
            vllm_gen_result, vllm_tokenizer.pad_token_id
        )

        # Step 2: Extract generated tokens and create new input for log-probs computation
        if input_mode == "history":
            # For history mode, we need to create new history with generated responses
            generated_texts = vllm_gen_result["text"].response
            new_chats = []
            assert history is not None  # Type assertion for linter
            for chat, gen_text in zip(history.unbind(0), generated_texts, strict=True):
                new_chat = chat.copy().append(
                    History(role="assistant", content=gen_text)
                )
                new_chats.append(new_chat)
            new_history = lazy_stack(new_chats)
            new_data = TensorDict(history=new_history, batch_size=(2,))
        elif input_mode == "text":
            # For text mode, concatenate original text with generated text
            original_texts = data["text"]
            generated_texts = vllm_gen_result["text"].response
            new_texts = [
                orig + gen for orig, gen in zip(original_texts, generated_texts)
            ]
            new_data = TensorDict(text=new_texts, batch_size=(2,))
        elif input_mode == "tokens":
            # For tokens mode, concatenate original tokens with generated tokens
            original_tokens = data["input_ids"]
            generated_tokens = vllm_gen_result["tokens"].response
            if pad_output:
                # Remove padding from generated tokens
                mask = generated_tokens != vllm_tokenizer.pad_token_id
                new_tokens = []
                for i in range(len(original_tokens)):
                    valid_tokens = generated_tokens[i][mask[i]]
                    combined = torch.cat([original_tokens[i], valid_tokens])
                    new_tokens.append(combined)
                new_tokens = torch.stack(new_tokens)
            else:
                new_tokens = []
                for i in range(len(original_tokens)):
                    combined = torch.cat([original_tokens[i], generated_tokens[i]])
                    new_tokens.append(combined)
            new_data = TensorDict(input_ids=new_tokens, batch_size=(2,))
        else:
            raise ValueError(f"Invalid input_mode: {input_mode}")

        # Step 3: Create log-probs only wrappers
        vllm_lp_wrapper = vLLMWrapper(
            vllm_model,
            tokenizer=vllm_tokenizer,
            input_mode=input_mode,
            input_key=input_key,
            generate=False,
            pad_output=pad_output,
        )

        tf_lp_wrapper = TransformersWrapper(
            tf_model,
            tokenizer=tf_tokenizer,
            input_mode=input_mode,
            input_key=input_key,
            generate=False,
            pad_output=pad_output,
        )

        # Step 4: Compute log-probs for the full sequence (original + generated)
        vllm_lp_result = vllm_lp_wrapper(new_data.copy())
        with torch.inference_mode():
            tf_lp_result = tf_lp_wrapper(new_data.copy())
        check_output_shapes(vllm_lp_result, pad_output, requested_log_probs=True)
        check_output_shapes(tf_lp_result, pad_output, requested_log_probs=True)

        self._assert_backend_log_probs_match(
            vllm_lp_result,
            tf_lp_result,
            response_tokens,
            vllm_tokenizer.pad_token_id,
            use_assistant_mask=input_mode == "history",
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not _has_vllm, reason="vllm not available")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_sync_async_vllm_strict_equivalence(
        self, vllm_instance, async_vllm_instance
    ):
        """Test strict equivalence between sync vLLM.LLM and async engine in real-world setting."""
        sync_model, sync_tokenizer = vllm_instance
        async_model, async_tokenizer = async_vllm_instance

        # Test prompts
        test_prompts = [
            "Hello, how are you?",
            "What is the capital of France?",
            "Explain quantum computing in simple terms.",
        ]

        for prompt in test_prompts:
            # Create wrappers for both engines with deterministic settings
            sync_wrapper = vLLMWrapper(
                sync_model,
                tokenizer=sync_tokenizer,
                input_mode="text",
                generate=True,
                return_log_probs=True,
                generate_kwargs={
                    "temperature": 0.0,  # Deterministic
                    "max_new_tokens": 50,
                    "top_p": 1.0,
                    "top_k": 1,
                },
            )

            async_wrapper = vLLMWrapper(
                async_model,
                tokenizer=async_tokenizer,
                input_mode="text",
                generate=True,
                return_log_probs=True,
                generate_kwargs={
                    "temperature": 0.0,  # Deterministic
                    "max_new_tokens": 50,
                    "top_p": 1.0,
                    "top_k": 1,
                },
            )

            # Create input tensordict
            input_text = Text(prompt=prompt)
            input_td = TensorDict({"text": input_text}, batch_size=[1])

            # Generate with sync engine
            sync_result = sync_wrapper(input_td)
            sync_response = sync_result["text"].response[0]
            sync_tokens = sync_result["tokens"].response[0]

            # Generate with async engine
            async_result = async_wrapper(input_td)
            async_response = async_result["text"].response[0]
            async_tokens = async_result["tokens"].response[0]

            # Verify exact equivalence
            assert (
                sync_response == async_response
            ), f"Text mismatch for prompt '{prompt}': sync='{sync_response}' vs async='{async_response}'"

            # Convert tokens to lists for comparison (in case they're tensors)
            if hasattr(sync_tokens, "tolist"):
                sync_tokens_list = sync_tokens.tolist()
            else:
                sync_tokens_list = sync_tokens

            if hasattr(async_tokens, "tolist"):
                async_tokens_list = async_tokens.tolist()
            else:
                async_tokens_list = async_tokens

            assert (
                sync_tokens_list == async_tokens_list
            ), f"Token mismatch for prompt '{prompt}': sync={sync_tokens_list} vs async={async_tokens_list}"

            # Verify log probabilities are close (allowing for small numerical differences)
            if (
                sync_result.get("log_probs") is not None
                and async_result.get("log_probs") is not None
            ):
                sync_logprobs = sync_result["log_probs"].response[0]
                async_logprobs = async_result["log_probs"].response[0]

                # Convert to tensors for comparison
                if hasattr(sync_logprobs, "flatten"):
                    sync_logprobs_flat = sync_logprobs.flatten()
                else:
                    sync_logprobs_flat = torch.tensor(sync_logprobs).flatten()

                if hasattr(async_logprobs, "flatten"):
                    async_logprobs_flat = async_logprobs.flatten()
                else:
                    async_logprobs_flat = torch.tensor(async_logprobs).flatten()

                # Allow small numerical differences (1e-6 tolerance)
                torch.testing.assert_close(
                    sync_logprobs_flat,
                    async_logprobs_flat,
                    rtol=1e-6,
                    atol=1e-6,
                    msg=f"Log probabilities mismatch for prompt '{prompt}'",
                )


class TestDistributionMethods:
    """Test the new distribution methods and masking strategies."""

    @pytest.mark.skipif(not _has_vllm, reason="vllm not available")
    @pytest.mark.parametrize("masking_strategy", ["sft", "rlhf", "generic"])
    def test_vllm_distribution_methods(
        self, vllm_instance, sample_history_assistant, sample_tokens, masking_strategy
    ):
        """Test that vLLM wrapper distribution methods work correctly."""
        model, tokenizer = vllm_instance

        # vLLM doesn't support get_dist methods
        wrapper = vLLMWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
        )

        # Create test data
        td = TensorDict({"history": sample_history_assistant}, batch_size=(2,))

        # Test that all distribution methods raise NotImplementedError
        with pytest.raises(NotImplementedError, match="vLLM does not return logits"):
            wrapper.get_dist(td)

        with pytest.raises(NotImplementedError, match="vLLM does not return logits"):
            wrapper._get_sft_dist(td)

        with pytest.raises(NotImplementedError, match="vLLM does not return logits"):
            wrapper._get_rlhf_dist(td)

        with pytest.raises(NotImplementedError, match="vLLM does not return logits"):
            wrapper._get_generic_dist(td)

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("masking_strategy", ["sft", "rlhf", "generic"])
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    def test_transformers_distribution_methods(
        self,
        transformers_instance,
        sample_history_assistant,
        sample_tokens,
        masking_strategy,
        pad_output,
    ):
        """Test that Transformers wrapper distribution methods work correctly."""
        model, tokenizer = transformers_instance

        # Use tokens input mode for SFT, history for RLHF/generic
        if masking_strategy == "sft":
            input_mode = "tokens"
            input_ids, attention_mask = sample_tokens
            assistant_mask = attention_mask.bool().clone()
            assistant_mask[:, : attention_mask.shape[-1] // 2] = False
            input_data = {
                "tokens": Tokens(full=input_ids),
                "masks": Masks(
                    all_attention_mask=attention_mask.bool(),
                    all_assistant_mask=assistant_mask,
                ),
            }

            # Create test data with correct batch size
            td = TensorDict(input_data, batch_size=(2,)).to_lazystack(0)
            if not pad_output:
                for _td in td.unbind(0):
                    _td["tokens"].full = _td["tokens"].full[
                        _td["masks"].all_attention_mask
                    ]
                    _td["masks"].all_assistant_mask = _td["masks"].all_assistant_mask[
                        _td["masks"].all_attention_mask
                    ]
                    _td["masks"].all_attention_mask = _td["masks"].all_attention_mask[
                        _td["masks"].all_attention_mask
                    ]
        else:
            input_mode = "history"
            input_data = {"history": ChatHistory(full=sample_history_assistant)}

            # Create test data with correct batch size
            td = TensorDict(input_data, batch_size=(2,)).to_lazystack(0)

        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=False,
            pad_output=pad_output,
        )

        # Test the appropriate distribution method
        if masking_strategy == "sft":
            dist = wrapper._get_sft_dist(td)
        elif masking_strategy == "rlhf":
            dist = wrapper._get_rlhf_dist(td)
        elif masking_strategy == "generic":
            dist = wrapper._get_generic_dist(td)

        # Verify that we get a distribution
        assert dist is not None
        assert hasattr(dist, "log_prob")
        assert hasattr(dist, "sample")

        # Test that logits are available in the output
        td_out = wrapper(td.copy())

        # Test log_prob computation
        if masking_strategy == "sft":
            # For SFT, we need tokens to compute log_prob
            tokens = td_out.get(
                ("tokens", "full"),
                as_padded_tensor=True,
                padding_side="left",
                padding_value=tokenizer.pad_token_id,
            )
            if tokens is not None:
                log_probs = dist.log_prob(tokens.long())
                assert log_probs.shape == tokens.shape
        else:
            # For RLHF/generic, we can test with dummy tokens
            logits = td_out.get("logits")
            if logits is not None:
                dummy_tokens = torch.randint(0, logits.shape[-1], logits.shape[:-1])
                log_probs = dist.log_prob(dummy_tokens)
                assert log_probs.shape == dummy_tokens.shape

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    def test_transformers_custom_masking(
        self, transformers_instance, sample_history_assistant
    ):
        """Test custom masking functionality."""
        model, tokenizer = transformers_instance

        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
            pad_output=True,
        )

        td = TensorDict(
            {"history": ChatHistory(full=sample_history_assistant)}, batch_size=(2,)
        )

        # Get the actual logits shape from the wrapper
        result = wrapper(td)
        lp = result["log_probs"].get("full")

        # Create a custom mask matching the logits shape
        custom_mask = torch.zeros_like(lp, dtype=torch.bool)
        custom_mask[:, :5] = True  # Only first 5 tokens

        dist = wrapper._get_dist_with_custom_mask(td, custom_mask)

        assert dist is not None
        assert hasattr(dist, "log_prob")


@pytest.mark.skipif(not _has_transformers, reason="transformers not available")
@pytest.mark.parametrize("pad_output", [False, True])
class TestPacking:
    def test_packing_history(
        self, transformers_instance, sample_history_assistant, pad_output
    ):
        model, tokenizer = transformers_instance

        wrapper_packed = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            pad_model_input=False,
        )
        wrapped_padded = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            pad_model_input=True,
        )

        td = TensorDict(
            {"history": ChatHistory(full=sample_history_assistant)}, batch_size=(2,)
        ).to_lazystack(0)

        result_padded = wrapped_padded(td)
        result_packed = wrapper_packed(td)
        assert_close(result_packed["log_probs"], result_padded["log_probs"])

    def test_packing_text(self, transformers_instance, sample_text, pad_output):
        model, tokenizer = transformers_instance
        wrapper_packed = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            pad_model_input=False,
        )
        wrapped_padded = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            pad_model_input=True,
        )
        td = TensorDict({"text": Text(full=sample_text)}, batch_size=(2,))
        result_packed = wrapper_packed(td)
        result_padded = wrapped_padded(td)
        assert_close(result_packed["log_probs"], result_padded["log_probs"])

    def test_packing_tokens(
        self, transformers_instance, sample_tokens_unpadded, pad_output
    ):
        model, tokenizer = transformers_instance
        wrapper_packed = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="tokens",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            pad_model_input=False,
        )
        wrapped_padded = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="tokens",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            pad_model_input=True,
        )
        td = TensorDict(
            {
                "tokens": Tokens(full=sample_tokens_unpadded[0]),
                "masks": Masks(all_attention_mask=sample_tokens_unpadded[1]),
            },
            batch_size=(2,),
        ).to_lazystack(0)
        result_padded = wrapped_padded(td)
        result_packed = wrapper_packed(td)
        assert_close(result_packed["log_probs"], result_padded["log_probs"])


class TestBatching:
    # @pytest.fixture(autouse=True)
    # def setup_teardown(self):
    #     """Setup and teardown for each test.

    #     This ensures we clean up batching resources properly after each test,
    #     including the lock which could otherwise cause the process to hang.
    #     """
    #     yield
    #     # Cleanup after each test
    #     for wrapper_class in [vLLMWrapper, TransformersWrapperMaxTokens]:
    #         if (
    #             hasattr(wrapper_class, "_batching_lock")
    #             and wrapper_class._batching_lock is not None
    #         ):
    #             try:
    #                 wrapper_class._batching_lock.release()
    #             except RuntimeError:
    #                 # Lock was not held, which is fine
    #                 pass
    #         if hasattr(wrapper_class, "_batch_queue"):
    #             wrapper_class._batch_queue = []
    #         if hasattr(wrapper_class, "_futures"):
    #             wrapper_class._futures = []

    # ================================================
    # Batching Tests
    # ================================================

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize(
        "vllm_backend", ["sync", "async"], ids=["sync_vllm", "async_vllm"]
    )
    def test_batching(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        vllm_backend,
    ):
        # Handle the case where vLLM is not available
        if wrapper_class == vLLMWrapper:
            try:
                if vllm_backend == "async":
                    model, tokenizer = async_vllm_instance
                else:
                    model, tokenizer = vllm_instance
            except Exception as e:
                if "vLLM compatibility issue" in str(e):
                    pytest.skip("vLLM not available due to compatibility issues")
                raise
        else:
            # For transformers, vllm_backend parameter is ignored
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            return_log_probs=True,
            min_batch_size=4,
        )
        # Create 2 threads and send inputs
        inputs = [
            TensorDict(
                text=Text(prompt=[f"Question {i}?", f"Question {i + 2}?"]),
                batch_size=(2,),
            )
            for i in range(2)
        ]
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            futures = [pool.submit(wrapper, input) for input in inputs]
            wait(futures)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.parametrize(
        "vllm_backend", ["sync", "async"], ids=["sync_vllm", "async_vllm"]
    )
    def test_batching_uneven(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        async_vllm_instance,
        vllm_backend,
    ):
        if wrapper_class == vLLMWrapper:
            if vllm_backend == "async":
                model, tokenizer = async_vllm_instance
            else:
                model, tokenizer = vllm_instance
        else:
            # For transformers, vllm_backend parameter is ignored
            model, tokenizer = transformers_instance
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            return_log_probs=True,
            min_batch_size=5,
            batching_timeout=5,  # Increased timeout for CI environments
        )
        inputs = [
            TensorDict(text=Text(prompt=["Question 1?"]), batch_size=(1,)),
            TensorDict(
                text=Text(prompt=["Question 2?", "Question 3?", "Question 4?"]),
                batch_size=(3,),
            ),
            TensorDict(
                text=Text(prompt=["Question 5?", "Question 6?"]), batch_size=(2,)
            ),
        ]
        pool = ThreadPoolExecutor(max_workers=3)
        try:
            futures = []
            for input in inputs:
                futures.append(pool.submit(wrapper, input))
                time.sleep(0.05)  # Increased delay for more reliable timing

            # Wait for first two futures with longer timeout
            wait(futures[:2], timeout=3)

            # Check results with more flexible assertions
            result0 = futures[0].result()
            result1 = futures[1].result()

            assert result0["text"].prompt == ["Question 1?"]
            assert result1["text"].prompt == [
                "Question 2?",
                "Question 3?",
                "Question 4?",
            ]

            # The third future may or may not be done depending on timing
            # Wait for it with a reasonable timeout
            wait(futures[2:], timeout=10)
            if not futures[2].done():
                raise RuntimeError("Third future not done")
            result2 = futures[2].result()
            assert result2["text"].prompt == ["Question 5?", "Question 6?"]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            wrapper.cleanup_batching()

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    def test_batching_cleanup(
        self, wrapper_class, vllm_instance, transformers_instance
    ):
        """Test batching cleanup functionality."""
        if wrapper_class == vLLMWrapper:
            model, tokenizer = vllm_instance
        else:
            model, tokenizer = transformers_instance

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            return_log_probs=True,
            min_batch_size=3,
        )

        # Check initial state
        state = wrapper.get_batching_state()
        assert state["batching_enabled"] is True
        assert state["min_batch_size"] == 3
        assert state["queue_size"] == 0
        assert state["pending_futures"] == 0

        # Add some inputs to the queue
        input1 = TensorDict(text=Text(prompt=["Test 1"]), batch_size=(1,))
        input2 = TensorDict(text=Text(prompt=["Test 2"]), batch_size=(1,))

        # Submit inputs (they won't be processed immediately due to batch size)
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            # Submit work
            future1 = pool.submit(wrapper, input1)
            future2 = pool.submit(wrapper, input2)

            # Check state after adding inputs
            state = wrapper.get_batching_state()
            assert state["queue_size"] >= 0  # May be 0 if processed immediately
            assert state["pending_futures"] >= 0

            # Clean up batching
            wrapper.cleanup_batching()

            # Check state after cleanup
            state = wrapper.get_batching_state()
            assert state["queue_size"] == 0
            assert state["pending_futures"] == 0
            assert state["lock_state"] == "unlocked"

            # Cancel any pending work
            future1.cancel()
            future2.cancel()
        finally:
            # Ensure pool is shut down without waiting for threads
            pool.shutdown(wait=False, cancel_futures=True)
            del future1, future2
            del pool
            gc.collect()

    @pytest.mark.skip(reason="This test is flaky and needs to be fixed")
    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    def test_batching_min_batch_size_one_immediate_processing(
        self,
        wrapper_class,
        vllm_instance,
        transformers_instance,
        monkey_patch_forward_for_timing,
    ):
        """Test that with min_batch_size=1, first request is processed immediately and subsequent ones are grouped."""

        # Create wrapper using helper function
        wrapper = create_batching_test_wrapper(
            wrapper_class,
            vllm_instance,
            transformers_instance,
            min_batch_size=1,
            max_batch_size=3,  # Limit batch size to make grouping observable
            batching_timeout=2.0,
        )

        # Monkey patch the forward method using fixture
        processing_times = monkey_patch_forward_for_timing["processing_times"]
        batch_sizes = monkey_patch_forward_for_timing["batch_sizes"]

        # Create inputs with different timestamps
        inputs = [
            TensorDict(text=Text(prompt=[f"Request {i}"]), batch_size=(1,))
            for i in range(5)
        ]

        # Submit requests with small delays to simulate real-world scenario
        futures = []
        pool = ThreadPoolExecutor(max_workers=5)
        try:
            for i, input_td in enumerate(inputs):
                # Small delay between submissions to allow for batching
                if i > 0:
                    time.sleep(0.05)
                future = pool.submit(wrapper.slow_forward, input_td)
                futures.append(future)

            # Wait for all futures to complete
            done, not_done = wait(futures, timeout=30)
            assert len(not_done) == 0, f"Futures not done: {not_done}"

            # Verify all futures completed successfully
            for result in done:
                result = result.result()
                assert "text" in result
                assert result["text"].response is not None

            # Analyze the results
            assert len(processing_times) > 0, "No processing occurred"
            assert len(batch_sizes) > 0, "No batch size tracking"

            # The first request should be processed immediately (batch_size=1)
            assert (
                batch_sizes[0] == 1
            ), f"First request should be processed alone, got batch_size={batch_sizes[0]}"

            # Subsequent requests should be grouped (batch_size > 1)
            if len(batch_sizes) > 1:
                # At least one subsequent batch should have multiple items
                subsequent_batches = batch_sizes[1:]
                assert any(
                    bs > 1 for bs in subsequent_batches
                ), f"Subsequent requests should be grouped, but all batch sizes were 1: {subsequent_batches}"

            # Verify that processing times are reasonable (not too fast, indicating no batching)
            # The first request should take at least the sleep time
            assert (
                processing_times[0] >= 0.09
            ), f"First request processed too quickly: {processing_times[0]}"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    def test_batching_configuration_validation(
        self, wrapper_class, vllm_instance, transformers_instance
    ):
        """Test that batching configuration validation works correctly."""
        # Handle the case where vLLM is not available
        if wrapper_class == vLLMWrapper:
            try:
                model, tokenizer = vllm_instance
            except Exception as e:
                if "vLLM compatibility issue" in str(e):
                    pytest.skip("vLLM not available due to compatibility issues")
                raise
        else:
            model, tokenizer = transformers_instance

        # Test valid configuration: min_batch_size <= max_batch_size
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            batching=True,
            min_batch_size=2,
            max_batch_size=5,
        )
        assert wrapper._min_batch_size == 2
        assert wrapper._max_batch_size == 5

        # Test valid configuration: min_batch_size == max_batch_size
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            batching=True,
            min_batch_size=3,
            max_batch_size=3,
        )
        assert wrapper._min_batch_size == 3
        assert wrapper._max_batch_size == 3

        # Test invalid configuration: min_batch_size > max_batch_size
        with pytest.raises(
            ValueError, match="min_batch_size \\(5\\) must be <= max_batch_size \\(2\\)"
        ):
            wrapper_class(
                model,
                tokenizer=tokenizer,
                input_mode="text",
                generate=True,
                batching=True,
                min_batch_size=5,
                max_batch_size=2,
            )

        # Test that validation only applies when both are specified
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            batching=True,
            min_batch_size=5,
            max_batch_size=None,
        )
        assert wrapper._min_batch_size == 5
        assert wrapper._max_batch_size is None

        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            batching=True,
            min_batch_size=None,
            max_batch_size=2,
        )
        assert wrapper._min_batch_size == 1
        assert wrapper._max_batch_size == 2

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    @pytest.mark.xfail(
        strict=False, reason="vLLM no longer has best_of parameter in SamplingParams"
    )
    def test_standardized_generation_parameters(
        self, wrapper_class, vllm_instance, transformers_instance
    ):
        """Test that standardized generation parameters work across both wrappers."""
        model, tokenizer = (
            vllm_instance if wrapper_class == vLLMWrapper else transformers_instance
        )

        # Test with standardized parameters
        wrapper = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            generate_kwargs={
                "max_new_tokens": 10,  # Standardized name
                "num_return_sequences": 1,  # Standardized name
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 50,
                "repetition_penalty": 1.1,
                "do_sample": True,
                "num_beams": 1,
                "length_penalty": 1.0,
                "early_stopping": False,
                "skip_special_tokens": True,
                "logprobs": True,
            },
        )

        # Test that the wrapper was created successfully
        assert wrapper is not None

        # Test that the parameters were properly converted
        if wrapper_class is vLLMWrapper:
            # Check that vLLM-specific parameters were set
            assert (
                wrapper.sampling_params.max_tokens == 10
            )  # max_new_tokens -> max_tokens
            assert wrapper.sampling_params.n == 1  # num_return_sequences -> n
            assert wrapper.sampling_params.temperature == 0.7
            assert wrapper.sampling_params.top_p == 0.9
            assert wrapper.sampling_params.top_k == 50
            assert wrapper.sampling_params.repetition_penalty == 1.1
            assert wrapper.sampling_params.best_of == 1  # num_beams -> best_of
            # do_sample=True means we use sampling (temperature > 0), not greedy decoding
            assert wrapper.sampling_params.temperature > 0
        else:
            # Check that Transformers parameters were set
            assert wrapper.generate_kwargs["max_new_tokens"] == 10
            assert wrapper.generate_kwargs["num_return_sequences"] == 1
            assert wrapper.generate_kwargs["temperature"] == 0.7
            assert wrapper.generate_kwargs["top_p"] == 0.9
            assert wrapper.generate_kwargs["top_k"] == 50
            assert wrapper.generate_kwargs["repetition_penalty"] == 1.1
            assert wrapper.generate_kwargs["do_sample"] is True

    @pytest.mark.parametrize(
        "wrapper_class",
        [vLLMWrapper, TransformersWrapperMaxTokens],
        ids=["vllm", "transformers"],
    )
    def test_batching_null_dimension(
        self, wrapper_class, vllm_instance, transformers_instance
    ):
        """Test that null dimension inputs (batch_dims=0) work correctly.

        This test specifically verifies the fix for handling TensorDicts with batch_dims=0
        in the batching decorator, ensuring proper squeeze operation and result handling.
        """
        # Handle the case where vLLM is not available
        if wrapper_class == vLLMWrapper:
            try:
                model, tokenizer = vllm_instance
            except Exception as e:
                if "vLLM compatibility issue" in str(e):
                    pytest.skip("vLLM not available due to compatibility issues")
                raise
        else:
            model, tokenizer = transformers_instance

        # Test without batching first to verify basic functionality
        wrapper_no_batch = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            return_log_probs=True,
            # No batching parameters to avoid batching issues
        )

        # Test 1: Single null dimension input should work
        # This is the key test case - a TensorDict without batch dimensions
        null_dim_input = TensorDict(
            text=Text(prompt="Single question without batch dimension?"),
            batch_size=(),  # Empty tuple means no batch dimension
        )

        result_null = wrapper_no_batch(null_dim_input)

        # Verify the result structure
        assert "text" in result_null
        assert "tokens" in result_null
        assert "masks" in result_null
        assert "log_probs" in result_null

        # Verify the result has the expected shape (should maintain null dimension)
        assert result_null.batch_size == ()
        assert isinstance(
            result_null["text"].prompt, str
        )  # Should be a single string, not a list

        # Test 2: Batch input should work normally
        batch_input = TensorDict(
            text=Text(prompt=["Question 1?", "Question 2?"]),
            batch_size=(2,),
        )

        result_batch = wrapper_no_batch(batch_input)
        assert result_batch.batch_size == (2,)
        assert isinstance(result_batch["text"].prompt, list)
        assert len(result_batch["text"].prompt) == 2

        # Test 3: Test with batching enabled but with min_batch_size=1 to avoid complex batching
        wrapper_with_batch = wrapper_class(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=True,
            return_log_probs=True,
            min_batch_size=1,  # Set to 1 to avoid complex batching scenarios
        )

        # Test null dimension with batching enabled
        result_null_batch = wrapper_with_batch(null_dim_input)

        # Verify the result structure
        assert "text" in result_null_batch
        assert "tokens" in result_null_batch
        assert "masks" in result_null_batch
        assert "log_probs" in result_null_batch

        # Verify the result has the expected shape (should maintain null dimension)
        assert result_null_batch.batch_size == ()
        assert isinstance(
            result_null_batch["text"].prompt, str
        )  # Should be a single string, not a list

        # Test 4: Verify that the _batching decorator correctly handles the squeeze logic
        # This tests the specific fix in the _batching decorator
        # Create a simple mock function to test the decorator
        def mock_forward(self, td_input, **kwargs):
            # Return the input as-is for testing
            return td_input

        # Apply the batching decorator
        batched_mock = _batching(mock_forward)

        # Create a mock self object with batching attributes
        class MockSelf:
            batching = True

            def __init__(self):
                self._min_batch_size = 1
                self._max_batch_size = None
                self._batch_queue = []
                self._futures = []
                self._batching_lock = type(
                    "MockLock",
                    (),
                    {
                        "__enter__": lambda self: None,
                        "__exit__": lambda self, *args: None,
                    },
                )()
                self._batching_timeout = 10.0

        mock_self = MockSelf()

        # Test the decorator with null dimension input
        result = batched_mock(mock_self, null_dim_input)

        # The result should be the same as the input since our mock just returns the input
        assert result.batch_size == ()
        assert result["text"].prompt == "Single question without batch dimension?"


class TestRayWrapper:
    @pytest.mark.parametrize("backend", ["transformers"])
    @pytest.mark.skip(reason="Ray wrapper tests hang in CI - needs investigation")
    def test_ray_wrapper(self, sample_text, backend):
        # check that the wrapper is remote
        if backend == "vllm":
            raise ValueError("vllm backend is not supported")
        elif backend == "transformers":
            cls = RemoteTransformersWrapper
        else:
            raise ValueError(f"Invalid backend: {backend}")
        num_gpus = 0 if not torch.cuda.is_available() else 1
        model = cls(
            model="Qwen/Qwen2.5-0.5B",
            generate=True,
            input_mode="text",
            batching=True,
            generate_kwargs={"max_new_tokens": 10},
            num_gpus=num_gpus,
            num_cpus=1,
        )
        try:
            # check batching
            data = TensorDict(
                text=Text(prompt=sample_text[0]),
                batch_size=(),
            )
            with ThreadPoolExecutor(max_workers=10) as executor:
                futures = [executor.submit(model, data) for _ in range(10)]
                torchrl_logger.info(f"Futures: {futures}")
                results = [future.result() for future in futures]
                torchrl_logger.info(f"Results: {results}")
                assert all(result.batch_size == () for result in results)
                assert all(
                    isinstance(result["text"].response, str) for result in results
                )
                torchrl_logger.info("Batching test passed")
        finally:
            del model
            gc.collect()


@pytest.mark.skipif(not _has_ray, reason="Ray not available")
class TestActorSharing:
    """Test actor sharing functionality for Remote wrappers."""

    @pytest.mark.parametrize("backend", ["transformers"])
    @pytest.mark.skip(reason="Ray actor sharing tests hang in CI - needs investigation")
    def test_actor_sharing(self, backend):
        """Test that creating the same wrapper twice uses the same actor."""
        import ray

        # Initialize Ray if not already done
        if not ray.is_initialized():
            ray.init()

        # Choose the wrapper class based on backend
        if backend == "vllm":
            raise ValueError("vllm backend is not supported")
        elif backend == "transformers":
            if not _has_transformers:
                pytest.skip("transformers not available")
            WrapperClass = RemoteTransformersWrapper
        else:
            raise ValueError(f"Invalid backend: {backend}")

        try:
            # Create first wrapper with explicit actor name
            wrapper1 = WrapperClass(
                model="Qwen/Qwen2.5-0.5B",
                generate=True,
                input_mode="text",
                generate_kwargs={"max_new_tokens": 5},
                actor_name="test_shared_actor",
            )

            # Create second wrapper with same actor name
            wrapper2 = WrapperClass(
                model="Qwen/Qwen2.5-0.5B",
                generate=True,
                input_mode="text",
                generate_kwargs={"max_new_tokens": 5},
                actor_name="test_shared_actor",
            )

            # Check that both wrappers use the same actor
            assert (
                wrapper1._remote_wrapper == wrapper2._remote_wrapper
            ), f"Wrappers should share the same actor for backend {backend}"

            # Test that both wrappers work
            test_data = TensorDict(
                text=Text(prompt="Hello, how are you?"),
                batch_size=(),
            )

            result1 = wrapper1(test_data)
            result2 = wrapper2(test_data)

            # Both should produce valid results
            assert "text" in result1
            assert "text" in result2
            assert isinstance(result1["text"].response, str)
            assert isinstance(result2["text"].response, str)

        finally:
            # Cleanup: wrappers, GPU memory, and Ray
            try:
                del wrapper1
                del wrapper2
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                ray.shutdown()
            except Exception:
                pass


@pytest.mark.skipif(not _has_transformers, reason="transformers not available")
class TestPreferTokens:
    """Tests for the token-first LLM wrapper API (prefer_tokens feature).

    These tests use the shared transformers_instance fixture to avoid redundant model downloads.
    """

    def test_transformers_wrapper_prefer_tokens_explicit(self, transformers_instance):
        """Test that TransformersWrapper can be set with prefer_tokens=True."""
        model, tokenizer = transformers_instance

        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            generate_kwargs={"max_new_tokens": 10},
            prefer_tokens=True,
        )

        # Verify prefer_tokens is True when explicitly set
        assert wrapper.prefer_tokens is True

    def test_transformers_wrapper_prefer_tokens_with_chatenv(
        self, transformers_instance
    ):
        """Test that TransformersWrapper uses tokens from ChatEnv(with_tokenizer=True)."""
        model, tokenizer = transformers_instance

        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            generate_kwargs={"max_new_tokens": 10},
            prefer_tokens=True,
        )

        # Create env with token maintenance using with_tokenizer=True
        env = ChatEnv(
            tokenizer=tokenizer,
            batch_size=(1,),
            with_tokenizer=True,
        )

        # Reset and verify tokens are created
        td = TensorDict({"query": "Hello, world!"}, batch_size=(1,))
        result = env.reset(td)
        assert ("tokens", "prompt") in result.keys(True, True)

        # Run through wrapper - it should use the existing tokens
        output = wrapper(result)

        # Verify output has expected keys
        assert ("text", "response") in output.keys(True, True)
        assert ("tokens", "full") in output.keys(True, True)  # Output has full tokens

    def test_transformers_wrapper_prefer_tokens_false(self, transformers_instance):
        """Test that TransformersWrapper ignores tokens when prefer_tokens=False."""
        model, tokenizer = transformers_instance

        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            generate_kwargs={"max_new_tokens": 10},
            prefer_tokens=False,
        )

        assert wrapper.prefer_tokens is False

        # Create env with token maintenance
        env = ChatEnv.with_tokenizer(
            tokenizer=tokenizer,
            batch_size=(1,),
        )

        # Reset
        td = TensorDict({"query": "Hello!"}, batch_size=(1,))
        result = env.reset(td)

        # Run through wrapper - should still work
        output = wrapper(result)
        assert ("text", "response") in output.keys(True, True)

    def test_get_new_version_preserves_prefer_tokens(self, transformers_instance):
        """Test that get_new_version preserves the prefer_tokens setting."""
        model, tokenizer = transformers_instance

        # Create with prefer_tokens=False
        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            prefer_tokens=False,
        )

        # Get new version for log probs
        new_wrapper = wrapper.get_new_version(generate=False)

        # Should preserve prefer_tokens=False
        assert new_wrapper.prefer_tokens is False

        # Get new version with explicit prefer_tokens
        new_wrapper2 = wrapper.get_new_version(prefer_tokens=True)
        assert new_wrapper2.prefer_tokens is True

    def test_multi_turn_conversation_with_tokens(self, transformers_instance):
        """Test that tokens are maintained correctly across multiple turns."""
        model, tokenizer = transformers_instance

        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="history",
            generate=True,
            generate_kwargs={"max_new_tokens": 5},
            prefer_tokens=True,
        )

        env = ChatEnv.with_tokenizer(
            tokenizer=tokenizer,
            batch_size=(1,),
        )

        # Turn 1
        td = TensorDict({"query": "Hi"}, batch_size=(1,))
        result = env.reset(td)
        tokens_after_reset = result.get(("tokens", "prompt"), as_list=True)[0].clone()

        output = wrapper(result)

        # Get the full history for stepping
        action_td = output.clone()
        step_result = env.step(action_td)
        next_td = step_result["next"]

        tokens_after_step = next_td.get(("tokens", "prompt"), as_list=True)[0]

        # Tokens should have grown (we added more messages to the new prompt)
        assert tokens_after_step.numel() > tokens_after_reset.numel()

    def test_token_prefix_stays_consistent(self, transformers_instance):
        """Test that token prefix remains consistent across turns for KV cache."""
        _model, tokenizer = transformers_instance

        env = ChatEnv.with_tokenizer(
            tokenizer=tokenizer,
            batch_size=(1,),
        )

        # Reset
        td = TensorDict({"query": "Hello"}, batch_size=(1,))
        result = env.reset(td)
        initial_tokens = result.get(("tokens", "prompt"), as_list=True)[0].clone()

        # Simulate a response - need proper batch dimensions
        history_prompt = result.get(("history", "prompt"))
        response = History(role="assistant", content="Hi!", batch_size=1).unsqueeze(0)
        history_full = history_prompt.extend(response, inplace=False, dim=-1)

        action_td = result.clone()
        action_td.set(("history", "full"), history_full)

        step_result = env.step(action_td)
        next_td = step_result["next"]
        new_tokens = next_td.get(("tokens", "prompt"), as_list=True)[0]

        # The prefix should be preserved in the new prompt tokens
        prefix_length = initial_tokens.numel()
        assert new_tokens.numel() >= prefix_length

        # Verify the content is preserved by decoding
        initial_decoded = tokenizer.decode(initial_tokens, skip_special_tokens=False)
        new_decoded = tokenizer.decode(new_tokens, skip_special_tokens=False)
        assert initial_decoded in new_decoded or new_decoded.startswith(
            initial_decoded.strip()
        )


@pytest.mark.skipif(not _has_vllm, reason="vllm not available")
class TestRequestOutputConversion:
    """Tests for _RequestOutput_tc, CompletionOutput_tc, and the conversion helpers."""

    @pytest.fixture
    def CompletionOutput_tc(self):
        return vLLMWrapper.CompletionOutput_tc

    @pytest.fixture
    def mock_completion_output(self):
        """Create a mock vLLM CompletionOutput with typical fields."""
        from vllm.outputs import CompletionOutput

        return CompletionOutput(
            index=0,
            text="Hello world",
            token_ids=[1, 2, 3, 4],
            cumulative_logprob=-1.5,
            logprobs=None,
            finish_reason="stop",
            stop_reason=None,
        )

    def test_completion_output_to_tc_basic(
        self, CompletionOutput_tc, mock_completion_output
    ):
        """Test basic conversion of CompletionOutput without logprobs."""
        tc = _completion_output_to_tc(mock_completion_output, CompletionOutput_tc)
        assert tc.index == 0
        assert tc.text == "Hello world"
        assert tc.cumulative_logprob == -1.5
        assert tc.logprobs is None
        assert tc.finish_reason == "stop"
        assert tc.stop_reason is None

    def test_completion_output_to_tc_with_logprobs(self, CompletionOutput_tc):
        """Test conversion of CompletionOutput with logprobs present."""
        from vllm.outputs import CompletionOutput

        logprobs = [
            {1: {"logprob": -0.1, "rank": 1}},
            {2: {"logprob": -0.2, "rank": 1}},
        ]
        output = CompletionOutput(
            index=0,
            text="Hi",
            token_ids=[1, 2],
            cumulative_logprob=-0.3,
            logprobs=logprobs,
            finish_reason="stop",
            stop_reason=None,
        )
        tc = _completion_output_to_tc(output, CompletionOutput_tc)
        # logprobs should be passed through (not None) since they are non-empty
        assert tc.logprobs is not None

    def test_completion_output_to_tc_empty_logprobs_list(self, CompletionOutput_tc):
        """Test conversion when vLLM returns logprobs=[] (vLLM 0.17 V1 behavior).

        This is the case that was crashing with from_dataclass due to
        tensordict's _convert_list_to_stack failing on empty lists.
        """
        from vllm.outputs import CompletionOutput

        output = CompletionOutput(
            index=0,
            text="",
            token_ids=[],
            cumulative_logprob=None,
            logprobs=[],  # vLLM 0.17 V1 returns [] instead of None
            finish_reason=None,
            stop_reason=None,
        )
        tc = _completion_output_to_tc(output, CompletionOutput_tc)
        # Empty logprobs list should be converted to None (falsy)
        assert tc.logprobs is None

    def test_request_output_post_init(self, CompletionOutput_tc):
        """Test that _RequestOutput_tc.__post_init__ correctly processes outputs."""
        from vllm.outputs import CompletionOutput

        outputs = [
            CompletionOutput(
                index=0,
                text="Hello",
                token_ids=[10, 20, 30],
                cumulative_logprob=-1.0,
                logprobs=None,
                finish_reason="stop",
                stop_reason=None,
            ),
        ]
        tc = _RequestOutput_tc(
            request_id="req-1",
            prompt="Say hello",
            prompt_token_ids=torch.tensor([1, 2, 3]),
            prompt_logprobs=torch.tensor([]),
            outputs=outputs,
            finished="true",
            metrics=None,
            lora_request=None,
            encoder_prompt=None,
            encoder_prompt_token_ids=None,
            num_cached_tokens=torch.tensor(0),
        )
        # After __post_init__, outputs should be a CompletionOutput_tc, not a raw list
        assert not isinstance(tc.outputs, list)
        assert tc.outputs.text == "Hello"
        assert tc.outputs.token_ids.dtype == torch.long
        torch.testing.assert_close(
            tc.outputs.token_ids, torch.tensor([10, 20, 30], dtype=torch.long)
        )

    def test_request_output_post_init_empty_logprobs(self, CompletionOutput_tc):
        """Test __post_init__ with empty logprobs list (vLLM 0.17 V1 edge case)."""
        from vllm.outputs import CompletionOutput

        outputs = [
            CompletionOutput(
                index=0,
                text="",
                token_ids=[],
                cumulative_logprob=None,
                logprobs=[],  # vLLM 0.17 V1 behavior
                finish_reason=None,
                stop_reason=None,
            ),
        ]
        # This should not crash (previously crashed with from_dataclass)
        tc = _RequestOutput_tc(
            request_id="req-2",
            prompt="Test",
            prompt_token_ids=torch.tensor([1]),
            prompt_logprobs=torch.tensor([]),
            outputs=outputs,
            finished="false",
            metrics=None,
            lora_request=None,
            encoder_prompt=None,
            encoder_prompt_token_ids=None,
            num_cached_tokens=torch.tensor(0),
        )
        assert not isinstance(tc.outputs, list)

    def test_from_request_output(self):
        """Test from_request_output preserves batch semantics for request lists."""
        from vllm.outputs import CompletionOutput, RequestOutput

        completion = CompletionOutput(
            index=0,
            text="world",
            token_ids=[10, 20],
            cumulative_logprob=-0.5,
            logprobs=None,
            finish_reason="stop",
            stop_reason=None,
        )
        request = RequestOutput(
            request_id="req-3",
            prompt="Hello",
            prompt_token_ids=[1, 2, 3],
            prompt_logprobs=None,
            outputs=[completion],
            finished=True,
        )
        result = _RequestOutput_tc.from_request_output([request])
        assert result.batch_size == torch.Size([1])
        assert result.request_id[0] == "req-3"
        assert result.prompt[0] == "Hello"
        torch.testing.assert_close(result.prompt_token_ids[0], torch.tensor([1, 2, 3]))
        # prompt_logprobs=None should become empty tensor
        assert result.prompt_logprobs[0].numel() == 0


class TestVLLMPromptLogprobsContract:
    """Generate-path prompt log-probs must not be invented (#4226)."""

    def test_missing_none_is_unusable(self):
        assert not _has_usable_prompt_logprobs(None, pad_output=False)
        assert not _has_usable_prompt_logprobs(None, pad_output=True)

    def test_empty_unpadded_is_unusable(self):
        assert not _has_usable_prompt_logprobs([torch.tensor([])], pad_output=False)
        assert not _has_usable_prompt_logprobs(torch.tensor([]), pad_output=False)

    def test_all_zero_padded_is_unusable(self):
        assert not _has_usable_prompt_logprobs(torch.zeros(2, 4), pad_output=True)

    def test_engine_values_are_usable(self):
        assert _has_usable_prompt_logprobs(
            [torch.tensor([-0.1, -0.2])], pad_output=False
        )
        padded = torch.zeros(2, 4)
        padded[0, -1] = -0.3
        assert _has_usable_prompt_logprobs(padded, pad_output=True)

    def test_missing_prompt_logprobs_warns_once(self, monkeypatch):
        import torchrl.modules.llm.policies.vllm_wrapper as vllm_mod

        monkeypatch.setattr(vllm_mod, "_PROMPT_LOGPROBS_MISSING_WARNED", False)
        calls: list[str] = []

        def _capture(message: str, *args: object, **kwargs: object) -> None:
            calls.append(message % args if args else message)

        monkeypatch.setattr(vllm_mod.torchrl_logger, "warning", _capture)
        _warn_missing_vllm_prompt_logprobs()
        _warn_missing_vllm_prompt_logprobs()
        assert len(calls) == 1
        assert "LogProbs.prompt is left unset" in calls[0]
        assert "alignment pad" in calls[0]


class _PromptLogprobsFixedPolicy(torch.nn.Module):
    """Return stored current log-probs via :class:`LogProbDistribution`."""

    in_keys = ()

    def get_dist(self, tensordict, **kwargs):
        return LogProbDistribution(tensordict["current_log_prob"], tensordict["mask"])


class TestVLLMPromptLogprobsConsumers:
    """Generate-path LogProbs.full must stay aligned without inventing scores (#4255)."""

    @staticmethod
    def _three_plus_two_tokens(*, pad_output: bool):
        prompt_tokens = torch.tensor([1, 2, 3], dtype=torch.long)
        response_lp = torch.tensor([-0.5, -0.6], dtype=torch.float32)
        if pad_output:
            return prompt_tokens.unsqueeze(0), response_lp.unsqueeze(0)
        return [prompt_tokens], [response_lp]

    def test_missing_prompt_full_matches_tokens_padded(self):
        prompt_tokens, response_lp = self._three_plus_two_tokens(pad_output=True)
        full = _assemble_generate_full_logprobs(None, response_lp, prompt_tokens)
        assert full.shape == (1, 5)
        assert not torch.isfinite(full[..., :3]).any()
        torch.testing.assert_close(full[..., 3:], response_lp)

    def test_missing_prompt_full_matches_tokens_unpadded(self):
        prompt_tokens, response_lp = self._three_plus_two_tokens(pad_output=False)
        full = _assemble_generate_full_logprobs(None, response_lp, prompt_tokens)
        assert isinstance(full, list) and len(full) == 1
        assert full[0].shape == (5,)
        assert not torch.isfinite(full[0][:3]).any()
        torch.testing.assert_close(full[0][3:], response_lp[0])

    def test_engine_prompt_scores_are_concatenated(self):
        prompt_tokens, response_lp = self._three_plus_two_tokens(pad_output=True)
        prompt_lp = torch.tensor([[-1.1, -1.2, -1.3]])
        full = _assemble_generate_full_logprobs(prompt_lp, response_lp, prompt_tokens)
        torch.testing.assert_close(full[..., :3], prompt_lp)
        torch.testing.assert_close(full[..., 3:], response_lp)

    def test_cannot_form_full_without_prompt_tokens(self):
        _, response_lp = self._three_plus_two_tokens(pad_output=True)
        assert _assemble_generate_full_logprobs(None, response_lp, None) is None

    def test_generate_output_to_grpo_loss(self):
        # Prompt has three tokens; token 1 is an earlier assistant turn.
        # An unchanged policy must keep a unit ratio there even though
        # generate-path LogProbs.full has no engine score for the prompt.
        prompt_tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
        response_lp = torch.tensor([[-0.5, -0.6]], dtype=torch.float32)
        sample_log_prob = _assemble_generate_full_logprobs(
            None, response_lp, prompt_tokens
        )
        tokens_full = torch.cat(
            [prompt_tokens, torch.tensor([[10, 11]], dtype=torch.long)], dim=-1
        )
        current_log_prob = torch.tensor([[-0.2, -0.3, -0.4, -0.5, -0.6]])
        assistant_mask = torch.tensor([[False, True, False, True, True]])
        data = TensorDict(
            {
                "current_log_prob": current_log_prob,
                "mask": assistant_mask,
                ("tokens", "full"): tokens_full,
                ("log_probs", "full"): sample_log_prob,
                "advantage": torch.ones(1, 5, 1),
            },
            batch_size=[1],
        )
        loss_mod = GRPOLoss(_PromptLogprobsFixedPolicy(), entropy_bonus=False)
        log_weight, dist, _, mask = loss_mod._log_weight(
            data, adv_shape=torch.Size([1, 5])
        )
        ratio = log_weight.squeeze(-1).exp()
        torch.testing.assert_close(ratio[assistant_mask], torch.ones(3))
        # Position 1 is an earlier assistant turn with a NaN old score.
        assert not mask[0, 1]
        assert mask[0, 3] and mask[0, 4]
        assert dist.mask[0, 1]
        loss = loss_mod(data)
        assert torch.isfinite(loss.loss_objective)
        torch.testing.assert_close(loss.loss_objective, torch.tensor(-1.0))

    def test_grpo_loss_with_llm_masked_categorical(self):
        # Wrappers return LLMMaskedCategorical; its mask has no setter.
        class Actor(torch.nn.Module):
            def get_dist(self, td, **kwargs):
                return LLMMaskedCategorical(
                    logits=torch.zeros(1, 5, 4),
                    mask=torch.ones(1, 5, dtype=torch.bool),
                )

        td = TensorDict(
            {
                ("tokens", "full"): torch.ones(1, 5, dtype=torch.long),
                ("log_probs", "full"): torch.full((1, 5), -math.log(4)),
                "advantage": torch.ones(1, 5, 1),
            },
            batch_size=[1],
        )
        loss = GRPOLoss(Actor(), entropy_bonus=False)(td)
        torch.testing.assert_close(loss.loss_objective, torch.tensor(-1.0))

    def test_response_only_full_breaks_grpo_shape(self):
        # The previous generate-path fallback (full = response) is what
        # GRPOLoss._log_weight rejected: current [1, 5] vs previous [1, 2].
        data = TensorDict(
            {
                "current_log_prob": torch.randn(1, 5),
                "mask": torch.tensor([[False, False, False, True, True]]),
                ("tokens", "full"): torch.arange(5).unsqueeze(0),
                ("log_probs", "full"): torch.tensor([[-0.4, -0.5]]),
                "advantage": torch.ones(1, 5, 1),
            },
            batch_size=[1],
        )
        with pytest.raises(ValueError, match="Shape mismatch"):
            GRPOLoss(_PromptLogprobsFixedPolicy(), entropy_bonus=False)(data)

    def test_generate_output_to_kl_computation(self):
        prompt_tokens, response_lp = self._three_plus_two_tokens(pad_output=True)
        gen_full = _assemble_generate_full_logprobs(None, response_lp, prompt_tokens)
        ref_full = torch.tensor([[-0.2, -0.3, -0.4, -0.8, -0.9]])
        data = TensorDict(
            {
                ("log_probs", "full"): gen_full,
                ("ref_log_probs", "full"): ref_full,
            },
            batch_size=[1],
        )
        result = KLComputation(add_to_reward=False)(data)
        kl = result.get("kl_penalty", as_list=True)
        assert kl[0].shape == (5,)
        torch.testing.assert_close(kl[0][:3], torch.zeros(3))
        torch.testing.assert_close(kl[0][3:], gen_full[0][3:] - ref_full[0][3:])

    def test_kl_preserves_infinite_ref_and_zeros_nan_pads(self):
        data = TensorDict(
            {
                ("log_probs", "full"): torch.tensor([[-0.5, float("nan")]]),
                ("ref_log_probs", "full"): torch.tensor([[float("-inf"), -0.7]]),
            },
            batch_size=[1],
        )
        result = KLComputation(add_to_reward=False)(data)
        kl = result.get("kl_penalty", as_list=True)
        torch.testing.assert_close(kl[0], torch.tensor([float("inf"), 0.0]))


class TestTRLInterop:
    """Tests for TorchRLBufferDataset and HFRewardModelWrapper (Issue #4058)."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_rb(n: int = 10, seq_len: int = 8):
        """Create a small in-memory ReplayBuffer filled with token TensorDicts."""
        rb = ReplayBuffer(storage=ListStorage(max_size=100))
        for i in range(n):
            rb.add(
                TensorDict(
                    {
                        "prompt": f"Question {i}",
                        "input_ids": torch.randint(0, 100, (seq_len,)),
                        "attention_mask": torch.ones(seq_len, dtype=torch.long),
                        "reward": torch.tensor(float(torch.randn(1).item())),
                    },
                    batch_size=[],
                )
            )
        return rb

    @staticmethod
    def _make_nested_rb(n: int = 10, seq_len: int = 8):
        """Create a buffer where tokens live under a nested key (tokens, full)."""
        rb = ReplayBuffer(storage=ListStorage(max_size=100))
        for _ in range(n):
            rb.add(
                TensorDict(
                    {
                        "tokens": TensorDict(
                            {"full": torch.randint(0, 100, (seq_len,))},
                            batch_size=[],
                        ),
                        "masks": TensorDict(
                            {
                                "all_attention_mask": torch.ones(
                                    seq_len, dtype=torch.long
                                )
                            },
                            batch_size=[],
                        ),
                    },
                    batch_size=[],
                )
            )
        return rb

    @staticmethod
    def _make_dummy_reward_model(batch_logits_shape: tuple = (1,)):
        """Return a stand-in HF reward model with a .logits attribute."""

        class _DummyRewardModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask=None):
                B = input_ids.shape[0]

                class _Out:
                    pass

                out = _Out()
                out.logits = torch.randn(B, *batch_logits_shape)
                return out

        return _DummyRewardModel()

    # ------------------------------------------------------------------
    # TorchRLBufferDataset
    # ------------------------------------------------------------------

    def test_torchrl_buffer_dataset_yields_dicts(self):
        """Each item yielded by the dataset must be a dict with the expected keys."""
        rb = self._make_rb(n=10)
        dataset = TorchRLBufferDataset(rb, batch_size=4)
        samples = list(dataset)
        assert len(samples) == 4, "Expected 4 samples (one per batch element)"
        for sample in samples:
            assert isinstance(sample, dict)
            assert "input_ids" in sample
            assert "attention_mask" in sample
            assert isinstance(sample["input_ids"], torch.Tensor)
            assert sample["input_ids"].shape == (8,)

    def test_torchrl_buffer_dataset_key_filter(self):
        """The ``keys`` argument should restrict which keys appear in each dict."""
        rb = self._make_rb(n=10)
        dataset = TorchRLBufferDataset(rb, batch_size=4, keys=["input_ids"])
        for sample in dataset:
            assert set(sample.keys()) == {"input_ids"}

    def test_torchrl_buffer_dataset_device(self):
        """The ``device`` argument should move tensors to the requested device."""
        rb = self._make_rb(n=10)
        dataset = TorchRLBufferDataset(rb, batch_size=4, device="cpu")
        for sample in dataset:
            for v in sample.values():
                if isinstance(v, torch.Tensor):
                    assert v.device == torch.device("cpu")

    def test_torchrl_buffer_dataset_nested_key(self):
        """Nested NestedKey inputs should be yielded under a 'key0.key1' string key."""
        rb = self._make_nested_rb(n=10)
        # Pass a nested key tuple to the keys filter
        dataset = TorchRLBufferDataset(
            rb,
            batch_size=4,
            keys=[("tokens", "full"), ("masks", "all_attention_mask")],
        )
        for sample in dataset:
            assert "tokens.full" in sample
            assert "masks.all_attention_mask" in sample
            assert isinstance(sample["tokens.full"], torch.Tensor)

    def test_torchrl_buffer_dataset_flattens_default_nested_keys(self):
        """Default key discovery yields leaf values under flat string keys."""
        sample = next(iter(TorchRLBufferDataset(self._make_nested_rb(), batch_size=4)))

        assert set(sample) == {"tokens.full", "masks.all_attention_mask"}
        assert all(not isinstance(value, TensorDict) for value in sample.values())

    def test_torchrl_buffer_dataset_num_batches(self):
        """Finite and unbounded streams sample the configured number of batches."""
        rb = self._make_rb(n=10)
        finite = TorchRLBufferDataset(rb, batch_size=3, num_batches=2)
        assert len(list(finite)) == 6

        unbounded = TorchRLBufferDataset(rb, batch_size=3, num_batches=None)
        assert len(list(islice(unbounded, 7))) == 7

    def test_torchrl_buffer_dataset_unwraps_non_tensor_data(self):
        """String prompts are emitted as Python strings for trainer collators."""
        sample = next(
            iter(TorchRLBufferDataset(self._make_rb(), batch_size=2, keys=["prompt"]))
        )

        assert isinstance(sample["prompt"], str)

    @pytest.mark.skipif(not _has_datasets, reason="datasets not available")
    def test_torchrl_buffer_dataset_hf_bridge(self):
        """The optional bridge provides the dataset type required by TRL."""
        from datasets import IterableDataset

        dataset = TorchRLBufferDataset(
            self._make_rb(),
            batch_size=2,
            keys=["prompt"],
            num_batches=1,
        ).as_hf_dataset()

        assert isinstance(dataset, IterableDataset)
        sample = next(iter(dataset))
        assert isinstance(sample["prompt"], str)

    @pytest.mark.skipif(
        not (_has_datasets and _has_transformers and _has_trl),
        reason="trl integration dependencies not available",
    )
    def test_torchrl_buffer_dataset_grpo_trainer(self, tmp_path):
        """A real GRPOTrainer can read prompts from the replay-buffer stream."""
        from tokenizers import models, pre_tokenizers, Tokenizer
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from trl import GRPOConfig, GRPOTrainer

        raw_tokenizer = Tokenizer(
            models.WordLevel(
                {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "Question": 3},
                unk_token="[UNK]",
            )
        )
        raw_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw_tokenizer,
            pad_token="[PAD]",
            eos_token="[EOS]",
            unk_token="[UNK]",
        )
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=4,
                n_embd=16,
                n_layer=1,
                n_head=2,
                bos_token_id=2,
                eos_token_id=2,
                pad_token_id=0,
            )
        )
        dataset = TorchRLBufferDataset(
            self._make_rb(),
            batch_size=4,
            keys=["prompt"],
            num_batches=None,
        ).as_hf_dataset()
        args = GRPOConfig(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=2,
            num_generations=2,
            max_completion_length=2,
            use_cpu=True,
            report_to="none",
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=lambda completions, **kwargs: [0.0] * len(completions),
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
        )

        batch = next(iter(trainer.get_train_dataloader()))
        assert len(batch) == 2
        assert all(isinstance(sample["prompt"], str) for sample in batch)

    def test_torchrl_buffer_dataset_repr(self):
        """Repr should be a non-empty string without raising."""
        rb = self._make_rb(n=10)
        dataset = TorchRLBufferDataset(rb, batch_size=4)
        r = repr(dataset)
        assert "TorchRLBufferDataset" in r

    def test_torchrl_buffer_dataset_type_error(self):
        """Passing a non-ReplayBuffer should raise TypeError."""
        with pytest.raises(TypeError, match="ReplayBuffer"):
            TorchRLBufferDataset("not_a_buffer", batch_size=4)

    def test_torchrl_buffer_dataset_bad_batch_size(self):
        """A non-positive batch_size should raise ValueError."""
        rb = self._make_rb()
        with pytest.raises(ValueError, match="positive integer"):
            TorchRLBufferDataset(rb, batch_size=0)

    def test_torchrl_buffer_dataset_bad_num_batches(self):
        """A finite stream must request at least one replay batch."""
        with pytest.raises(ValueError, match="num_batches"):
            TorchRLBufferDataset(self._make_rb(), batch_size=4, num_batches=0)

    # ------------------------------------------------------------------
    # HFRewardModelWrapper
    # ------------------------------------------------------------------

    def test_hf_reward_model_wrapper_forward(self):
        """HFRewardModelWrapper should write a [B] reward tensor to the output TD."""
        model = self._make_dummy_reward_model(batch_logits_shape=(1,))
        wrapper = HFRewardModelWrapper(model)

        td = TensorDict(
            {
                "tokens": TensorDict(
                    {"full": torch.randint(0, 1000, (2, 16))}, batch_size=[2]
                ),
                "masks": TensorDict(
                    {"all_attention_mask": torch.ones(2, 16, dtype=torch.long)},
                    batch_size=[2],
                ),
            },
            batch_size=[2],
        )
        result = wrapper(td)

        assert "reward" in result
        assert result["reward"].shape == torch.Size([2])
        assert result["reward"].dtype == torch.float32

    def test_hf_reward_model_wrapper_logits_shape_scalar(self):
        """Model returning logits of shape [B] (already scalar) should work."""
        model = self._make_dummy_reward_model(batch_logits_shape=())
        wrapper = HFRewardModelWrapper(model, attention_mask_key=None)

        td = TensorDict(
            {
                "tokens": TensorDict(
                    {"full": torch.randint(0, 1000, (3, 12))}, batch_size=[3]
                ),
            },
            batch_size=[3],
        )
        result = wrapper(td)
        assert result["reward"].shape == torch.Size([3])

    def test_hf_reward_model_wrapper_rejects_vector_rewards(self):
        """A multi-label output is not silently accepted as a scalar reward."""
        model = self._make_dummy_reward_model(batch_logits_shape=(2,))
        wrapper = HFRewardModelWrapper(
            model, token_key="input_ids", attention_mask_key=None
        )
        td = TensorDict({"input_ids": torch.randint(0, 1000, (3, 12))}, batch_size=[3])

        with pytest.raises(RuntimeError, match="one scalar reward per input"):
            wrapper(td)

    def test_hf_reward_model_wrapper_in_keys(self):
        """Custom token_key and attention_mask_key should be read correctly."""
        model = self._make_dummy_reward_model()
        wrapper = HFRewardModelWrapper(
            model,
            token_key="input_ids",
            attention_mask_key="attention_mask",
            reward_key="score",
        )

        assert "input_ids" in wrapper.in_keys
        assert "attention_mask" in wrapper.in_keys
        assert "score" in wrapper.out_keys

        td = TensorDict(
            {
                "input_ids": torch.randint(0, 1000, (2, 10)),
                "attention_mask": torch.ones(2, 10, dtype=torch.long),
            },
            batch_size=[2],
        )
        result = wrapper(td)
        assert "score" in result
        assert result["score"].shape == torch.Size([2])

    def test_hf_reward_model_wrapper_nested_reward_key(self):
        """Nested reward_key (a NestedKey tuple) must be written correctly."""
        model = self._make_dummy_reward_model()
        wrapper = HFRewardModelWrapper(
            model,
            token_key="input_ids",
            attention_mask_key=None,  # omit mask
            reward_key=("reward", "value"),
        )

        assert ("reward", "value") in wrapper.out_keys

        td = TensorDict(
            {"input_ids": torch.randint(0, 1000, (2, 10))},
            batch_size=[2],
        )
        result = wrapper(td)
        # Nested access: result["reward"]["value"] should be shape [2]
        assert result.get(("reward", "value")).shape == torch.Size([2])

    def test_hf_reward_model_wrapper_no_attention_mask(self):
        """attention_mask_key=None should call model without mask argument."""
        call_log = []

        class _NomaskModel(torch.nn.Module):
            def forward(self, input_ids):
                call_log.append(True)

                class _Out:
                    logits = torch.randn(input_ids.shape[0], 1)

                return _Out()

        wrapper = HFRewardModelWrapper(
            _NomaskModel(),
            token_key="input_ids",
            attention_mask_key=None,
        )
        td = TensorDict(
            {"input_ids": torch.randint(0, 100, (2, 8))},
            batch_size=[2],
        )
        wrapper(td)
        assert call_log == [True]

    def test_hf_reward_model_wrapper_missing_attention_mask_key(self):
        """A configured attention-mask key is required in the TensorDict."""
        wrapper = HFRewardModelWrapper(
            self._make_dummy_reward_model(),
            token_key="input_ids",
            attention_mask_key="attention_mask",
        )
        td = TensorDict({"input_ids": torch.randint(0, 100, (2, 8))}, batch_size=[2])

        with pytest.raises(KeyError, match="attention_mask"):
            wrapper(td)

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    def test_hf_reward_model_wrapper_transformers_model(self):
        """A real sequence-classification model produces scalar rewards."""
        from transformers import BertConfig, BertForSequenceClassification

        model = BertForSequenceClassification(
            BertConfig(
                vocab_size=32,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                num_labels=1,
            )
        )
        wrapper = HFRewardModelWrapper(
            model,
            token_key="input_ids",
            attention_mask_key="attention_mask",
            inference_mode=True,
        )
        td = TensorDict(
            {
                "input_ids": torch.randint(0, 32, (2, 8)),
                "attention_mask": torch.ones(2, 8, dtype=torch.long),
            },
            batch_size=[2],
        )

        assert wrapper(td)["reward"].shape == torch.Size([2])

    def test_hf_reward_model_wrapper_inference_mode(self):
        """inference_mode=True should disable grad for model forward."""
        grad_states = []

        class _GradCheckModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask=None):
                grad_states.append(torch.is_grad_enabled())

                class _Out:
                    logits = torch.randn(input_ids.shape[0], 1)

                return _Out()

        wrapper = HFRewardModelWrapper(
            _GradCheckModel(),
            token_key="input_ids",
            attention_mask_key=None,
            inference_mode=True,
        )
        td = TensorDict(
            {"input_ids": torch.randint(0, 100, (2, 8))},
            batch_size=[2],
        )
        wrapper(td)
        assert not grad_states[-1], "Grad should be disabled with inference_mode=True"

    def test_hf_reward_model_wrapper_backward_pass(self):
        """inference_mode=True should still allow downstream backward passes (regression test)."""

        class _GradCheckModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask=None):
                class _Out:
                    logits = torch.randn(input_ids.shape[0], 1)

                return _Out()

        wrapper = HFRewardModelWrapper(
            _GradCheckModel(),
            token_key="input_ids",
            attention_mask_key=None,
            inference_mode=True,
        )
        td = TensorDict(
            {"input_ids": torch.randint(0, 100, (2, 8))},
            batch_size=[2],
        )

        # Run wrapper (operates in no_grad mode now, returns a normal tensor)
        reward = wrapper(td)["reward"]

        # The backward pass shouldn't fail with "Inference tensors cannot be saved for backward"
        param = torch.nn.Parameter(torch.ones(2))
        loss = (param * reward).sum()
        loss.backward()

        assert param.grad is not None

    def test_hf_reward_model_wrapper_missing_token_key(self):
        """Missing token_key in TensorDict should raise KeyError."""
        wrapper = HFRewardModelWrapper(
            self._make_dummy_reward_model(),
            token_key="input_ids",
            attention_mask_key=None,
        )
        # Do NOT include 'input_ids'
        td = TensorDict({"something_else": torch.zeros(2, 8)}, batch_size=[2])
        with pytest.raises(KeyError, match="input_ids"):
            wrapper(td)

    def test_hf_reward_model_wrapper_bad_output(self):
        """Model returning an unrecognised output type should raise RuntimeError."""

        class _BadModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask=None):
                return "this is not a valid reward output"

        wrapper = HFRewardModelWrapper(
            _BadModel(),
            token_key="input_ids",
            attention_mask_key=None,
        )
        td = TensorDict(
            {"input_ids": torch.randint(0, 100, (2, 8))},
            batch_size=[2],
        )
        with pytest.raises(RuntimeError, match="could not extract reward"):
            wrapper(td)

    # ------------------------------------------------------------------
    # Round-trip integration test
    # ------------------------------------------------------------------

    def test_round_trip_buffer_to_reward_wrapper(self):
        """Integration: sample from buffer via dataset, run through HFRewardModelWrapper."""
        # 1. Populate a buffer that mimics rollout data
        rb = ReplayBuffer(storage=ListStorage(max_size=100), batch_size=8)
        seq_len = 16
        for _ in range(20):
            rb.add(
                TensorDict(
                    {
                        "tokens": TensorDict(
                            {"full": torch.randint(0, 1000, (seq_len,))},
                            batch_size=[],
                        ),
                        "masks": TensorDict(
                            {
                                "all_attention_mask": torch.ones(
                                    seq_len, dtype=torch.long
                                )
                            },
                            batch_size=[],
                        ),
                    },
                    batch_size=[],
                )
            )

        # 2. Wrap as IterableDataset and collect one batch worth of samples
        dataset = TorchRLBufferDataset(
            rb,
            batch_size=8,
            keys=[("tokens", "full"), ("masks", "all_attention_mask")],
        )
        samples = list(dataset)
        assert len(samples) == 8

        # 3. Re-batch samples into a TensorDict for the reward wrapper
        batch_ids = torch.stack([s["tokens.full"] for s in samples])  # [8, 16]
        batch_mask = torch.stack(
            [s["masks.all_attention_mask"] for s in samples]
        )  # [8, 16]

        td_batch = TensorDict(
            {
                "tokens": TensorDict({"full": batch_ids}, batch_size=[8]),
                "masks": TensorDict({"all_attention_mask": batch_mask}, batch_size=[8]),
            },
            batch_size=[8],
        )

        # 4. Forward through the reward wrapper
        reward_model = self._make_dummy_reward_model(batch_logits_shape=(1,))
        wrapper = HFRewardModelWrapper(reward_model, inference_mode=True)
        result = wrapper(td_batch)

        assert "reward" in result
        assert result["reward"].shape == torch.Size([8])
        assert result["reward"].dtype == torch.float32

    def test_lazy_import_from_llm_module(self):
        """TorchRLBufferDataset and HFRewardModelWrapper should be importable
        from ``torchrl.modules.llm`` without loading trl / transformers."""
        # Access via __getattr__ lazy dispatch
        TorchRLBufferDataset = llm_mod.TorchRLBufferDataset
        HFRewardModelWrapper = llm_mod.HFRewardModelWrapper

        assert TorchRLBufferDataset is not None
        assert HFRewardModelWrapper is not None

        # They should be the same objects as direct imports.
        assert TorchRLBufferDataset is llm_mod.TorchRLBufferDataset
        assert HFRewardModelWrapper is llm_mod.HFRewardModelWrapper


class TestMaskPreservation:
    """Ensure log-probs and generation paths preserve existing masks instead of overwriting with None."""

    @staticmethod
    def _build_transformers_td(
        tokenizer,
        *,
        input_mode: str,
        pad_output: bool,
        masks_key: str,
        include_assistant_mask: bool,
        generate: bool = False,
        input_padded: bool | None = None,
    ):
        if input_padded is None:
            input_padded = pad_output
        texts = ["Hello world", "How are you doing today?"]
        enc = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left")
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"].bool()
        assistant_mask = attention_mask.clone()
        assistant_mask[:, : attention_mask.shape[-1] // 2] = False

        masks_kwargs = {"all_attention_mask": attention_mask}
        if include_assistant_mask:
            masks_kwargs["all_assistant_mask"] = assistant_mask

        field = "prompt" if generate else "full"
        data = (
            {"tokens": Tokens(**{field: input_ids})}
            if input_mode == "tokens"
            else {"text": Text(**{field: texts})}
        )
        td = TensorDict(data, batch_size=(2,))
        td.set(masks_key, Masks(**masks_kwargs))
        td = td.to_lazystack(0)
        expected_unpadded = (
            [assistant_mask[i][attention_mask[i]].clone() for i in range(len(texts))]
            if include_assistant_mask
            else None
        )
        if not input_padded:
            for _td in td.unbind(0):
                mask = _td[masks_key].all_attention_mask
                if input_mode == "tokens":
                    setattr(_td["tokens"], field, getattr(_td["tokens"], field)[mask])
                if include_assistant_mask:
                    _td[masks_key].all_assistant_mask = _td[
                        masks_key
                    ].all_assistant_mask[mask]
                _td[masks_key].all_attention_mask = mask[mask]

        return td, assistant_mask, expected_unpadded

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(
                "transformers",
                marks=pytest.mark.skipif(
                    not _has_transformers, reason="transformers not available"
                ),
            ),
            pytest.param(
                "vllm",
                marks=pytest.mark.skipif(not _has_vllm, reason="vllm not available"),
            ),
        ],
    )
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize(
        "input_padded", [True, False], ids=["input_padded", "input_ragged"]
    )
    @pytest.mark.parametrize("input_mode", ["tokens", "text"])
    @pytest.mark.parametrize(
        "masks_key",
        ["masks", "custom_masks", ("custom", "masks")],
        ids=["masks", "custom_masks", "nested_masks"],
    )
    def test_logprobs_preserves_assistant_mask(
        self,
        request,
        backend,
        pad_output,
        input_padded,
        input_mode,
        masks_key,
    ):
        if backend == "transformers":
            model, tokenizer = request.getfixturevalue("transformers_instance")
            wrapper_cls = TransformersWrapper
        else:
            model, tokenizer = request.getfixturevalue("vllm_instance")
            wrapper_cls = vLLMWrapper
        wrapper = wrapper_cls(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
            masks_key=masks_key,
        )
        td, assistant_mask, expected_unpadded = self._build_transformers_td(
            tokenizer,
            input_mode=input_mode,
            pad_output=pad_output,
            masks_key=masks_key,
            include_assistant_mask=True,
            input_padded=input_padded,
        )

        out = wrapper(td)
        assistant_key = (
            (*masks_key, "all_assistant_mask")
            if isinstance(masks_key, tuple)
            else (masks_key, "all_assistant_mask")
        )
        preserved = out.get(assistant_key, as_list=not pad_output)
        assert preserved is not None
        if pad_output:
            assert torch.equal(preserved, assistant_mask)
        else:
            assert len(preserved) == len(expected_unpadded)
            for actual, expected in zip(preserved, expected_unpadded, strict=True):
                assert actual is not None
                assert torch.equal(actual, expected)

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize("input_mode", ["tokens", "text"])
    def test_transformers_logprobs_omits_missing_assistant_mask(
        self,
        transformers_instance,
        pad_output,
        input_mode,
    ):
        model, tokenizer = transformers_instance
        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
        )
        td, _, _ = self._build_transformers_td(
            tokenizer,
            input_mode=input_mode,
            pad_output=pad_output,
            masks_key="masks",
            include_assistant_mask=False,
            generate=False,
        )

        out = wrapper(td)
        assert "all_attention_mask" in out["masks"].keys()
        assert "all_assistant_mask" not in out["masks"].keys()

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize(
        "input_padded", [True, False], ids=["input_padded", "input_ragged"]
    )
    @pytest.mark.parametrize("input_mode", ["tokens", "text"])
    def test_transformers_generate_preserves_and_extends_assistant_mask(
        self,
        transformers_instance,
        pad_output,
        input_padded,
        input_mode,
    ):
        model, tokenizer = transformers_instance
        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=True,
            generate_kwargs={"max_new_tokens": 2, "do_sample": False},
            pad_output=pad_output,
        )
        td, assistant_mask, expected_unpadded = self._build_transformers_td(
            tokenizer,
            input_mode=input_mode,
            pad_output=pad_output,
            masks_key="masks",
            include_assistant_mask=True,
            generate=True,
            input_padded=input_padded,
        )

        out = wrapper(td)
        preserved = out.get(("masks", "all_assistant_mask"), as_list=not pad_output)
        assert preserved is not None
        if pad_output:
            prompt_len = assistant_mask.shape[-1]
            full_attn = out.get(("masks", "all_attention_mask"))
            assert torch.equal(preserved[:, :prompt_len], assistant_mask)
            assert torch.equal(preserved[:, prompt_len:], full_attn[:, prompt_len:])
        else:
            response_tokens = out.get(("tokens", "response"), as_list=True)
            assert len(preserved) == len(expected_unpadded)
            for actual, expected_prompt, resp in zip(
                preserved, expected_unpadded, response_tokens, strict=True
            ):
                assert actual is not None
                prompt_len = expected_prompt.numel()
                assert torch.equal(actual[:prompt_len], expected_prompt)
                assert torch.equal(
                    actual[prompt_len:],
                    torch.ones(resp.numel(), dtype=torch.bool, device=actual.device),
                )

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("generate", [False, True], ids=["logprobs", "generate"])
    def test_transformers_pad_to_multiple_of_aligns_assistant_mask(
        self,
        transformers_instance,
        generate,
    ):
        model, tokenizer = transformers_instance
        texts = ["hi", "hello world"]
        enc_raw = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
        assert [len(ids) for ids in enc_raw] == [1, 2]

        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="text",
            generate=generate,
            return_log_probs=True,
            generate_kwargs={"max_new_tokens": 2, "do_sample": False}
            if generate
            else None,
            pad_output=True,
            tokenizer_kwargs={"pad_to_multiple_of": 4},
        )
        field = "prompt" if generate else "full"
        td = TensorDict(
            {"text": Text(**{field: texts})},
            batch_size=(2,),
        ).to_lazystack(0)
        td[0]["masks"] = Masks(
            all_attention_mask=torch.tensor([True]),
            all_assistant_mask=torch.tensor([True]),
        )
        td[1]["masks"] = Masks(
            all_attention_mask=torch.tensor([True, True]),
            all_assistant_mask=torch.tensor([False, True]),
        )

        out = wrapper(td)
        expected_prompt_mask = torch.tensor(
            [
                [False, False, False, True],
                [False, False, False, True],
            ],
            dtype=torch.bool,
        )
        actual_mask = out.get(("masks", "all_assistant_mask"))
        full_attn = out.get(("masks", "all_attention_mask"))
        if generate:
            assert torch.equal(actual_mask[:, :4], expected_prompt_mask)
            assert torch.equal(actual_mask[:, 4:], full_attn[:, 4:])
        else:
            assert full_attn.shape == (2, 4)
            assert torch.equal(actual_mask, expected_prompt_mask)

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize("input_mode", ["tokens", "text"])
    @pytest.mark.parametrize(
        "num_samples", [None, 2], ids=["single_sample", "multi_sample"]
    )
    def test_transformers_generate_populates_prompt_and_response_masks(
        self,
        transformers_instance,
        pad_output,
        input_mode,
        num_samples,
    ):
        model, tokenizer = transformers_instance
        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=True,
            generate_kwargs={"max_new_tokens": 2, "do_sample": num_samples is not None},
            pad_output=pad_output,
            num_samples=num_samples,
        )
        td, _, _ = self._build_transformers_td(
            tokenizer,
            input_mode=input_mode,
            pad_output=pad_output,
            masks_key="masks",
            include_assistant_mask=False,
            generate=True,
        )

        out = wrapper(td)
        out_flat = out.view(-1) if num_samples is not None else out
        attn_masks = out_flat.get(
            ("masks", "all_attention_mask"), as_list=not pad_output
        )
        response_masks = out_flat.get(
            ("masks", "all_response_mask"), as_list=not pad_output
        )
        assert response_masks is not None

        if pad_output:
            assert (response_masks.sum(-1) > 0).all()
            assert ((attn_masks & ~response_masks).sum(-1) > 0).all()
        else:
            for r_m, a_m in zip(response_masks, attn_masks, strict=True):
                assert r_m.sum() > 0
                assert (a_m & ~r_m).sum() > 0

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    def test_get_dist_with_response_mask_and_missing_mask_raises(
        self,
        transformers_instance,
        pad_output,
    ):
        model, tokenizer = transformers_instance
        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="tokens",
            generate=False,
            pad_output=pad_output,
        )
        texts = ["Hello world", "How are you doing today?"]
        enc = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left")
        input_ids = enc["input_ids"]
        attn = enc["attention_mask"].bool()
        prompt_mask = attn.clone()
        prompt_mask[:, attn.shape[-1] // 2 :] = False
        response_mask = attn & ~prompt_mask

        td = TensorDict(
            {
                "tokens": Tokens(full=input_ids),
                "masks": Masks(
                    all_attention_mask=attn,
                    all_response_mask=response_mask,
                ),
            },
            batch_size=(2,),
        ).to_lazystack(0)
        if not pad_output:
            for _td in td.unbind(0):
                m = _td["masks"].all_attention_mask
                _td["tokens"].full = _td["tokens"].full[m]
                _td["masks"].all_response_mask = _td["masks"].all_response_mask[m]
                _td["masks"].all_attention_mask = m[m]

        dist = wrapper.get_dist(
            td, mask_key=("masks", "all_response_mask"), padding_side="left"
        )
        assert torch.equal(dist.mask, response_mask)

        with pytest.raises(ValueError, match="Mask not found"):
            wrapper.get_dist(
                td, mask_key=("masks", "nonexistent_mask"), padding_side="left"
            )

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    def test_logprobs_derives_prompt_response_masks_left_padded_unequal_lengths(
        self,
        transformers_instance,
        pad_output,
    ):
        model, tokenizer = transformers_instance
        pad_id = tokenizer.pad_token_id
        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode="tokens",
            generate=False,
            return_log_probs=True,
            pad_output=pad_output,
        )

        prompt_padded = torch.tensor([[pad_id, 3], [1, 2]], dtype=torch.long)
        full_padded = torch.tensor(
            [[pad_id, pad_id, 3, 4, 5], [1, 2, 6, 7, 8]], dtype=torch.long
        )
        full_attn = torch.tensor(
            [
                [False, False, True, True, True],
                [True, True, True, True, True],
            ],
            dtype=torch.bool,
        )
        expected_response_padded = torch.tensor(
            [
                [False, False, False, True, True],
                [False, False, True, True, True],
            ],
            dtype=torch.bool,
        )

        td = TensorDict(
            {
                "tokens": Tokens(prompt=prompt_padded, full=full_padded),
                "masks": Masks(all_attention_mask=full_attn),
            },
            batch_size=(2,),
        ).to_lazystack(0)
        if not pad_output:
            prompt_attn = prompt_padded != pad_id
            for _td, pm_row, fm_row in zip(
                td.unbind(0), prompt_attn, full_attn, strict=True
            ):
                _td["tokens"].prompt = _td["tokens"].prompt[pm_row]
                _td["tokens"].full = _td["tokens"].full[fm_row]
                _td["masks"].all_attention_mask = _td["masks"].all_attention_mask[
                    fm_row
                ]

        out = wrapper(td)
        response_masks = out.get(("masks", "all_response_mask"), as_list=not pad_output)
        if pad_output:
            assert torch.equal(response_masks, expected_response_padded)
        else:
            for i in range(2):
                m = full_attn[i]
                assert torch.equal(response_masks[i], expected_response_padded[i][m])

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    @pytest.mark.parametrize("input_mode", ["tokens", "text"])
    def test_generate_keeps_eos_when_pad_equals_eos(
        self,
        transformers_instance,
        monkeypatch,
        pad_output,
        input_mode,
    ):
        model, tokenizer = transformers_instance
        eos_id = tokenizer.eos_token_id
        orig_pad_id = tokenizer.pad_token_id
        tokenizer.pad_token_id = eos_id
        try:
            wrapper = TransformersWrapper(
                model,
                tokenizer=tokenizer,
                input_mode=input_mode,
                generate=True,
                generate_kwargs={"max_new_tokens": 3, "do_sample": False},
                pad_output=pad_output,
            )
            td, _, _ = self._build_transformers_td(
                tokenizer,
                input_mode=input_mode,
                pad_output=pad_output,
                masks_key="masks",
                include_assistant_mask=False,
                generate=True,
            )

            def _fake_generate(input_ids, attention_mask=None, **kwargs):
                resp = torch.tensor(
                    [
                        [eos_id, eos_id, eos_id],
                        [7, eos_id, eos_id],
                    ],
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                )
                logits = tuple(
                    torch.zeros(
                        input_ids.shape[0],
                        model.config.vocab_size,
                        device=input_ids.device,
                    )
                    for _ in range(3)
                )
                return {
                    "sequences": torch.cat([input_ids, resp], dim=-1),
                    "logits": logits,
                }

            monkeypatch.setattr(model, "generate", _fake_generate)
            out = wrapper(td)
            response_masks = out.get(
                ("masks", "all_response_mask"), as_list=not pad_output
            )
            if pad_output:
                expected_resp = torch.tensor(
                    [
                        [True, False, False],
                        [True, True, False],
                    ],
                    dtype=torch.bool,
                )
                assert torch.equal(response_masks[:, -3:], expected_resp)
            else:
                response_tokens = out.get(("tokens", "response"), as_list=True)
                assert response_tokens[0].tolist() == [eos_id]
                assert response_tokens[1].tolist() == [7, eos_id]
                assert response_masks[0][-1:].tolist() == [True]
                assert response_masks[1][-2:].tolist() == [True, True]
        finally:
            tokenizer.pad_token_id = orig_pad_id

    def test_masks_positional_padded_preserved(self):
        attn = torch.ones(2, 3, dtype=torch.bool)
        asst = torch.tensor([[False, True, True], [False, False, True]])
        masks = Masks(attn, asst, True)
        assert masks.padded is True
        assert masks.all_response_mask is None

    @pytest.mark.skipif(not _has_transformers, reason="transformers not available")
    def test_generate_per_call_eos_override_with_pad_equals_eos(
        self,
        transformers_instance,
        monkeypatch,
    ):
        model, tokenizer = transformers_instance
        orig_eos_id = tokenizer.eos_token_id
        orig_pad_id = tokenizer.pad_token_id
        tokenizer.eos_token_id = 2
        tokenizer.pad_token_id = 2
        try:
            wrapper = TransformersWrapper(
                model,
                tokenizer=tokenizer,
                input_mode="tokens",
                generate=True,
                generate_kwargs={"max_new_tokens": 2, "do_sample": False},
                pad_output=True,
            )
            td = TensorDict(
                {
                    "tokens": Tokens(prompt=torch.tensor([[10, 11], [12, 13]])),
                    "masks": Masks(
                        all_attention_mask=torch.ones(2, 2, dtype=torch.bool)
                    ),
                },
                batch_size=(2,),
            )

            def _fake_generate(input_ids, attention_mask=None, **kwargs):
                resp = torch.tensor(
                    [[3, 2], [4, 3]],
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                )
                logits = tuple(
                    torch.zeros(
                        input_ids.shape[0],
                        model.config.vocab_size,
                        device=input_ids.device,
                    )
                    for _ in range(2)
                )
                return {
                    "sequences": torch.cat([input_ids, resp], dim=-1),
                    "logits": logits,
                }

            monkeypatch.setattr(model, "generate", _fake_generate)
            out = wrapper(td, eos_token_id=3)
            response_masks = out.get(("masks", "all_response_mask"))
            expected_resp = torch.tensor(
                [[True, False], [True, True]], dtype=torch.bool
            )
            assert torch.equal(response_masks[:, -2:], expected_resp)
        finally:
            tokenizer.eos_token_id = orig_eos_id
            tokenizer.pad_token_id = orig_pad_id

    def test_remote_transformers_wrapper_masks_key(self, monkeypatch):
        class _FakeRemoteProp:
            def __init__(self, val):
                self._val = val

            @property
            def remote(self):
                return self._val

        class _FakeActor:
            def __init__(self, model, **kwargs):
                self.masks_key = _FakeRemoteProp(kwargs.get("masks_key", "masks"))

        class _FakeRemoteClass:
            def options(self, **kwargs):
                return self

            def remote(self, model, **kwargs):
                return _FakeActor(model, **kwargs)

        fake_ray = types.SimpleNamespace(
            is_initialized=lambda: True,
            remote=lambda cls: _FakeRemoteClass(),
            get=lambda val: val,
        )
        monkeypatch.setitem(sys.modules, "ray", fake_ray)

        wrapper = RemoteTransformersWrapper(
            model="Qwen/Qwen2.5-0.5B",
            validate_model=False,
            masks_key="custom_masks",
        )
        assert wrapper.masks_key == "custom_masks"


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
