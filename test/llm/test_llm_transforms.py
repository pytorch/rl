# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import importlib.util

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from tensordict import lazy_stack, set_list_to_stack, TensorDict
from torch import nn

from torchrl.data.llm import History
from torchrl.envs.llm import ChatEnv
from torchrl.envs.llm.transforms import (
    BrowserTransform,
    ExecuteToolsInOrder,
    IncrementalTokenizer,
    JSONCallParser,
    KLRewardTransform,
    PolicyVersion,
    RetrieveLogProb,
    SimpleToolTransform,
    Tokenizer,
    ToolCall,
    ToolRegistry,
    XMLBlockParser,
)
from torchrl.envs.transforms import (
    PolicyVersion as EnvPolicyVersion,
    Tokenizer as EnvTokenizer,
    TransformedEnv,
)
from torchrl.modules.llm.policies import ChatHistory
from torchrl.testing.mocking_classes import CountingEnv

_has_transformers = importlib.util.find_spec("transformers") is not None


@pytest.fixture(scope="module")
def tokenizer():
    """Get a tokenizer for testing."""
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="module", autouse=True)
def list_to_stack_fixture():
    with set_list_to_stack(True):
        yield


class TestToolRegistry:
    """Test the ToolRegistry class."""

    def test_register_and_get(self):
        """Test basic registration and retrieval."""

        class DummyService:
            name = "dummy"
            schema_in = {"x": int}
            schema_out = {"y": int}

            def __call__(self, x, **kwargs):
                return {"y": x * 2}

        service = DummyService()
        registry = ToolRegistry([service])

        retrieved = registry.get("dummy")
        assert retrieved.name == "dummy"
        result = retrieved(x=5)
        assert result["y"] == 10

    def test_register_after_init(self):
        """Test registering services after initialization."""

        class ServiceA:
            name = "a"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                return {"result": "a"}

        class ServiceB:
            name = "b"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                return {"result": "b"}

        registry = ToolRegistry([ServiceA()])
        assert "a" in registry
        assert "b" not in registry

        registry.register(ServiceB())
        assert "b" in registry

    def test_unknown_tool_raises_error(self):
        """Test that requesting an unknown tool raises KeyError."""
        registry = ToolRegistry()
        with pytest.raises(KeyError, match="Unknown tool: nonexistent"):
            registry.get("nonexistent")


class TestBrowserTransform:
    def test_no_current_event_loop(self):
        # A worker thread has no current event loop (neither does the main thread
        # on Python 3.14), so building and calling the transform must not need one.
        def navigate_blocked_domain():
            transform = BrowserTransform(allowed_domains=["example.com"])
            return transform.tools["browser"](
                action="navigate", url="https://pytorch.org"
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(navigate_blocked_domain).result()
        assert result == {
            "success": False,
            "error": "Domain not allowed. Must be one of: ['example.com']",
        }


class TestXMLBlockParser:
    """Test the XMLBlockParser."""

    def test_parse_single_tool(self):
        """Test parsing a single tool call."""
        parser = XMLBlockParser()
        response = '<tool name="search">{"query": "test"}</tool>'
        result = parser(response)

        assert result["text"] == ""
        assert len(result["calls"]) == 1
        assert result["calls"][0].tool == "search"
        assert result["calls"][0].args == {"query": "test"}
        assert result["calls"][0].tag is None

    def test_parse_multiple_tools(self):
        """Test parsing multiple tool calls."""
        parser = XMLBlockParser()
        response = """Some text
<tool name="search" tag="A">{"query": "first"}</tool>
More text
<tool name="calculate">{"expr": "1+1"}</tool>
Final text"""
        result = parser(response)

        assert "Some text" in result["text"]
        assert "More text" in result["text"]
        assert "Final text" in result["text"]
        assert len(result["calls"]) == 2
        assert result["calls"][0].tool == "search"
        assert result["calls"][0].tag == "A"
        assert result["calls"][1].tool == "calculate"

    def test_parse_with_tag(self):
        """Test parsing with optional tag attribute."""
        parser = XMLBlockParser()
        response = '<tool name="test" tag="my_tag">{"a": 1}</tool>'
        result = parser(response)

        assert result["calls"][0].tag == "my_tag"

    def test_parse_invalid_json(self):
        """Test handling of invalid JSON in tool body."""
        parser = XMLBlockParser()
        response = '<tool name="test">{invalid json}</tool>'
        result = parser(response)

        # Should fall back to raw body
        assert len(result["calls"]) == 1
        assert "raw" in result["calls"][0].args

    def test_parse_empty_body(self):
        """Test parsing with empty tool body."""
        parser = XMLBlockParser()
        response = '<tool name="test"></tool>'
        result = parser(response)

        assert len(result["calls"]) == 1
        assert result["calls"][0].args == {}


class TestJSONCallParser:
    """Test the JSONCallParser."""

    def test_parse_dict_response(self):
        """Test parsing a dictionary response."""
        parser = JSONCallParser()
        response = {
            "message": "Here's the result",
            "tools": [{"tool": "search", "args": {"query": "test"}}],
        }
        result = parser(response)

        assert result["text"] == "Here's the result"
        assert len(result["calls"]) == 1
        assert result["calls"][0].tool == "search"

    def test_parse_json_string(self):
        """Test parsing a JSON string."""
        parser = JSONCallParser()
        response = json.dumps(
            {
                "message": "Processing",
                "tools": [
                    {"tool": "calc", "args": {"expr": "1+1"}},
                    {"tool": "search", "args": {"q": "test"}, "tag": "T1"},
                ],
            }
        )
        result = parser(response)

        assert len(result["calls"]) == 2
        assert result["calls"][1].tag == "T1"

    def test_parse_invalid_json_string(self):
        """Test handling of invalid JSON string."""
        parser = JSONCallParser()
        response = "Not valid JSON"
        result = parser(response)

        assert result["text"] == "Not valid JSON"
        assert len(result["calls"]) == 0

    def test_parse_no_tools(self):
        """Test parsing response with no tools."""
        parser = JSONCallParser()
        response = {"message": "Just a message"}
        result = parser(response)

        assert result["text"] == "Just a message"
        assert len(result["calls"]) == 0


class TestExecuteToolsInOrder:
    """Test the ExecuteToolsInOrder transform."""

    def test_basic_tool_execution(self):
        """Test basic tool execution with XML parser."""

        class AddService:
            name = "add"
            schema_in = {"a": int, "b": int}
            schema_out = {"result": int}

            def __call__(self, a, b, **kwargs):
                return {"result": a + b}

        registry = ToolRegistry([AddService()])
        parser = XMLBlockParser()

        env = ChatEnv(batch_size=(1,), input_mode="history")
        env = TransformedEnv(env, ExecuteToolsInOrder(registry=registry, parser=parser))

        # Reset
        reset_data = TensorDict({"query": "Calculate something"}, batch_size=(1,))
        obs = env.reset(reset_data)

        # Simulate LLM response with tool call
        llm_response = '<tool name="add">{"a": 3, "b": 5}</tool>'
        obs["history"].full = obs["history"].prompt.extend(
            History(role="assistant", content=llm_response).view(1, 1), dim=-1
        )

        # Step
        next_obs = env.step(obs)

        # Check that tool result is in history
        final_history = next_obs[("next", "history")].prompt
        assert len(final_history[0]) > len(obs["history"].prompt[0])

        # Find the tool result message
        tool_result_found = False
        for msg in final_history[0]:
            if msg.role == "tool" and "result" in msg.content:
                tool_result_found = True
                assert "8" in msg.content or "result" in msg.content
                break
        assert tool_result_found

    def test_multiple_tools_in_order(self):
        """Test that multiple tools execute in order of appearance."""
        execution_order = []

        class FirstService:
            name = "first"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                execution_order.append("first")
                return {"executed": "first"}

        class SecondService:
            name = "second"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                execution_order.append("second")
                return {"executed": "second"}

        class ThirdService:
            name = "third"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                execution_order.append("third")
                return {"executed": "third"}

        registry = ToolRegistry([FirstService(), SecondService(), ThirdService()])
        parser = XMLBlockParser()

        env = ChatEnv(batch_size=(1,), input_mode="history")
        env = TransformedEnv(env, ExecuteToolsInOrder(registry=registry, parser=parser))

        reset_data = TensorDict({"query": "Test"}, batch_size=(1,))
        obs = env.reset(reset_data)

        # Tools in specific order
        llm_response = """
<tool name="second">{}</tool>
<tool name="first">{}</tool>
<tool name="third">{}</tool>
"""
        obs["history"].full = obs["history"].prompt.extend(
            History(role="assistant", content=llm_response).view(1, 1), dim=-1
        )

        env.step(obs)

        # Check execution order matches appearance order
        assert execution_order == ["second", "first", "third"]

    def test_error_handling_continue(self):
        """Test error handling with stop_on_error=False."""

        class WorkingService:
            name = "working"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                return {"status": "ok"}

        class FailingService:
            name = "failing"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                raise ValueError("Intentional failure")

        registry = ToolRegistry([WorkingService(), FailingService()])
        parser = XMLBlockParser()

        env = ChatEnv(batch_size=(1,), input_mode="history")
        env = TransformedEnv(
            env,
            ExecuteToolsInOrder(registry=registry, parser=parser, stop_on_error=False),
        )

        reset_data = TensorDict({"query": "Test"}, batch_size=(1,))
        obs = env.reset(reset_data)

        llm_response = """
<tool name="working">{}</tool>
<tool name="failing">{}</tool>
<tool name="working">{}</tool>
"""
        obs["history"].full = obs["history"].prompt.extend(
            History(role="assistant", content=llm_response).view(1, 1), dim=-1
        )

        # Should not raise, continues execution
        next_obs = env.step(obs)

        # Check that result contains both successes and failure
        final_history = next_obs[("next", "history")].prompt
        tool_msg = None
        for msg in final_history[0]:
            if msg.role == "tool":
                tool_msg = msg.content
                break

        assert tool_msg is not None
        assert "succeeded" in tool_msg
        assert "failed" in tool_msg or "error" in tool_msg.lower()

    def test_state_passing_to_tools(self):
        """Test that state is passed to tools when enabled."""
        received_state = {}

        class StateCheckService:
            name = "check"
            schema_in = {}
            schema_out = {}

            def __call__(self, _state=None, **kwargs):
                received_state["state"] = _state
                return {"received_state": _state is not None}

        registry = ToolRegistry([StateCheckService()])
        parser = XMLBlockParser()

        env = ChatEnv(batch_size=(1,), input_mode="history")
        env = TransformedEnv(
            env,
            ExecuteToolsInOrder(
                registry=registry, parser=parser, pass_state_to_tools=True
            ),
        )

        reset_data = TensorDict({"query": "Check state"}, batch_size=(1,))
        obs = env.reset(reset_data)

        llm_response = '<tool name="check">{}</tool>'
        obs["history"].full = obs["history"].prompt.extend(
            History(role="assistant", content=llm_response).view(1, 1), dim=-1
        )

        env.step(obs)

        # Check that state was received
        assert received_state["state"] is not None
        assert isinstance(received_state["state"], dict)

    def test_no_tools_in_response(self):
        """Test behavior when response contains no tool calls."""

        class DummyService:
            name = "dummy"
            schema_in = {}
            schema_out = {}

            def __call__(self, **kwargs):
                return {}

        registry = ToolRegistry([DummyService()])
        parser = XMLBlockParser()

        env = ChatEnv(batch_size=(1,), input_mode="history")
        env = TransformedEnv(env, ExecuteToolsInOrder(registry=registry, parser=parser))

        reset_data = TensorDict({"query": "Just chat"}, batch_size=(1,))
        obs = env.reset(reset_data)

        # No tool calls in response
        llm_response = "Just a normal response without tools."
        obs["history"].full = obs["history"].prompt.extend(
            History(role="assistant", content=llm_response).view(1, 1), dim=-1
        )

        # Should work fine without errors
        next_obs = env.step(obs)

        # History should not contain tool messages
        final_history = next_obs[("next", "history")].prompt
        for msg in final_history[0]:
            assert msg.role != "tool"


class TestToolCall:
    """Test the ToolCall dataclass."""

    def test_creation(self):
        """Test creating ToolCall instances."""
        call = ToolCall(tool="test", args={"x": 1})
        assert call.tool == "test"
        assert call.args == {"x": 1}
        assert call.tag is None

    def test_with_tag(self):
        """Test ToolCall with optional tag."""
        call = ToolCall(tool="test", args={}, tag="my_tag")
        assert call.tag == "my_tag"


class TestIncrementalTokenizer:
    """Tests for the IncrementalTokenizer transform."""

    class DummyTokenizer:
        vocab_size = 32

    def test_reset_tokenizes_history(self, tokenizer):
        """Test that reset produces correct tokens from history."""
        system_prompt = "You are a helpful assistant."
        user_query = "Hello, how are you?"

        env = ChatEnv(
            batch_size=(1,),
            system_prompt=system_prompt,
            tokenizer=tokenizer,
        )
        env = TransformedEnv(env, IncrementalTokenizer(tokenizer))

        td = TensorDict({"query": user_query}, batch_size=(1,))
        result = env.reset(td)

        # Check that tokens.prompt exists
        assert ("tokens", "prompt") in result.keys(True, True)

        # Verify tokens are valid
        tokens = result.get(("tokens", "prompt"), as_list=True)
        assert len(tokens) == 1
        assert tokens[0].ndim == 1
        assert tokens[0].numel() > 0

        # Verify semantic correctness: decoded tokens should contain the expected content
        decoded_text = tokenizer.decode(tokens[0], skip_special_tokens=False)
        assert system_prompt in decoded_text, (
            f"System prompt not found in decoded tokens. "
            f"Expected '{system_prompt}' in '{decoded_text}'"
        )
        assert user_query in decoded_text, (
            f"User query not found in decoded tokens. "
            f"Expected '{user_query}' in '{decoded_text}'"
        )

    def test_reset_tokenizes_batched_history(self, tokenizer):
        """Test that reset works with batched inputs."""
        system_prompt = "You are a helpful assistant."
        queries = ["Hello!", "What is the weather?"]

        env = ChatEnv(
            batch_size=(2,),
            system_prompt=system_prompt,
            tokenizer=tokenizer,
        )
        env = TransformedEnv(env, IncrementalTokenizer(tokenizer))

        td = TensorDict({"query": queries}, batch_size=(2,))
        result = env.reset(td)

        # Check that tokens.prompt exists
        assert ("tokens", "prompt") in result.keys(True, True)

        # Verify we have tokens for each batch element
        tokens = result.get(("tokens", "prompt"), as_list=True)
        assert len(tokens) == 2

        # Verify semantic correctness: each batch element's tokens decode to correct content
        for i, query in enumerate(queries):
            decoded_text = tokenizer.decode(tokens[i], skip_special_tokens=False)
            assert (
                system_prompt in decoded_text
            ), f"Batch {i}: System prompt not found in decoded tokens"
            assert (
                query in decoded_text
            ), f"Batch {i}: Query '{query}' not found in decoded tokens. Got: '{decoded_text}'"

    def test_step_incremental_tokenization(self, tokenizer):
        """Test that step incrementally appends tokens and they decode correctly."""
        user_query = "Hello"
        assistant_response = "Hi there! How can I help you?"

        env = ChatEnv(
            batch_size=(1,),
            tokenizer=tokenizer,
        )
        env = TransformedEnv(env, IncrementalTokenizer(tokenizer))

        # Reset with initial query
        td = TensorDict({"query": user_query}, batch_size=(1,))
        result = env.reset(td)
        initial_tokens = result.get(("tokens", "prompt"), as_list=True)

        # Verify initial tokens decode to contain the user query
        initial_decoded = tokenizer.decode(initial_tokens[0], skip_special_tokens=False)
        assert (
            user_query in initial_decoded
        ), f"User query '{user_query}' not found in initial tokens. Got: '{initial_decoded}'"

        # Simulate LLM response - create a full history with response
        # Need to match batch_dims: history_prompt has batch_dims=1, so response needs batch_dims=1 too
        history_prompt = result.get(("history", "prompt"))
        # Create response with batch_size=1 (message dimension), then add batch dimension
        history_response = History(
            role="assistant",
            content=assistant_response,
            batch_size=1,
        ).unsqueeze(
            0
        )  # Add batch dimension to match history_prompt
        history_full = history_prompt.extend(history_response, inplace=False, dim=-1)

        # Create action tensordict with the full history
        action_td = result.clone()
        action_td.set(("history", "full"), history_full)

        # Step the environment
        step_result = env.step(action_td)
        next_td = step_result["next"]

        # Verify tokens.prompt has been updated (next turn's prompt)
        assert ("tokens", "prompt") in next_td.keys(True, True)
        new_tokens = next_td.get(("tokens", "prompt"), as_list=True)

        # New tokens should be longer (more messages in the new prompt)
        assert new_tokens[0].numel() > initial_tokens[0].numel()

        # Verify semantic correctness: new tokens should decode to contain both
        # the original user query AND the assistant response
        new_decoded = tokenizer.decode(new_tokens[0], skip_special_tokens=False)
        assert user_query in new_decoded, (
            f"User query '{user_query}' not found in new tokens after step. "
            f"Got: '{new_decoded}'"
        )
        assert assistant_response in new_decoded, (
            f"Assistant response '{assistant_response}' not found in new tokens after step. "
            f"Got: '{new_decoded}'"
        )

    @pytest.mark.parametrize(
        "order, stale",
        [
            ("appended", False),
            ("tool_first", False),
            ("nested", False),
            ("appended", True),
        ],
    )
    def test_step_tokens_include_tool_results(self, tokenizer, order, stale):
        """tokens.prompt matches history.prompt after a tool adds its result (#4633)."""
        tool = SimpleToolTransform(tools={"add": lambda a, b: a + b})
        if order == "tool_first":
            env = TransformedEnv(ChatEnv(batch_size=(1,), tokenizer=tokenizer), tool)
            env.append_transform(IncrementalTokenizer(tokenizer))
        elif order == "nested":
            env = ChatEnv.with_tokenizer(tokenizer=tokenizer, batch_size=(1,))
            env = TransformedEnv(env, tool, auto_unwrap=False)
        else:
            env = ChatEnv.with_tokenizer(tokenizer=tokenizer, batch_size=(1,))
            env.append_transform(tool)
        td = env.reset(TensorDict({"query": "What is 2 + 3?"}, batch_size=(1,)))

        # What an LLM wrapper returns for one reply: history.full, and tokens.full
        # made of the prompt tokens followed by the generated tokens. Stale
        # tokens.full does not match history.full and must not be reused.
        reply = '<tool>add\n{"a": 2, "b": 3}</tool>'
        reply_tokens = torch.tensor(
            tokenizer("Bye" if stale else reply, add_special_tokens=False)["input_ids"]
        )
        tokens_full = torch.cat([td["tokens", "prompt"][0], reply_tokens])
        response = History(role="assistant", content=reply, batch_size=1).unsqueeze(0)
        td.set(
            ("history", "full"),
            td["history"].prompt.extend(response, inplace=False, dim=-1),
        )
        td.set(("tokens", "full"), torch.nested.as_nested_tensor([tokens_full]))

        next_td = env.step(td)["next"]
        expected = next_td["history"].prompt.apply_chat_template(
            tokenizer=tokenizer, add_generation_prompt=True
        )[0]
        assert "Tool add executed successfully" in expected
        tokens = next_td["tokens", "prompt"][0]
        assert tokenizer.decode(tokens) == expected
        if stale:
            retokenized = tokenizer(expected, add_special_tokens=False)["input_ids"]
            assert tokens.tolist() == retokenized
        else:
            # The generated tokens are reused as is, not re-tokenized.
            assert torch.equal(tokens[: tokens_full.numel()], tokens_full)

    def test_2d_batch_raises(self, tokenizer):
        """A 2-D batch raises instead of returning tokens that miss the tool result.

        tokens.prompt is a nested tensor, which has a single ragged dimension, so it
        cannot be written back for a 2-D batch. Reusing tokens.full instead would
        hand the wrapper a prompt without the tool result or the generation prompt.
        """
        tool = SimpleToolTransform(tools={"add": lambda a, b: a + b})
        env = ChatEnv.with_tokenizer(tokenizer=tokenizer, batch_size=(2, 2))
        env.append_transform(tool)

        # A step whose history already carries the message a tool added. The
        # tokenizer runs before the tool here, so it has to refuse the batch before
        # it reads tokens.full, whose ids are arbitrary for that reason.
        reply = '<tool>add\n{"a": 2, "b": 3}</tool>'
        chat = History(
            role=["user", "assistant", "tool"],
            content=["What is 2 + 3?", reply, "Tool add executed successfully: 5"],
            batch_size=3,
        )
        history = lazy_stack([lazy_stack([chat, chat]), lazy_stack([chat, chat])])
        tokens_full = torch.arange(24).reshape(2, 2, 6)
        td = TensorDict({("tokens", "full"): tokens_full}, batch_size=(2, 2))
        next_td = TensorDict(
            {"history": ChatHistory(prompt=history, batch_size=(2, 2))},
            batch_size=(2, 2),
        )
        with pytest.raises(ValueError, match="exactly one batch dimension"):
            env.transform._step(td, next_td)

        # Same on reset, so the two entry points agree.
        with pytest.raises(ValueError, match="exactly one batch dimension"):
            env.reset(
                TensorDict({"query": [["a", "b"], ["c", "d"]]}, batch_size=(2, 2))
            )

    def test_with_tokenizer_constructor_arg(self, tokenizer):
        """Test that ChatEnv(with_tokenizer=True) creates a TransformedEnv with IncrementalTokenizer."""
        env = ChatEnv(
            tokenizer=tokenizer,
            batch_size=(1,),
            system_prompt="You are a helpful assistant.",
            with_tokenizer=True,
        )

        # Should be a TransformedEnv
        assert isinstance(env, TransformedEnv)

        # The transform should be an IncrementalTokenizer
        assert isinstance(env.transform, IncrementalTokenizer)

        # Test that it works
        td = TensorDict({"query": "Hello!"}, batch_size=(1,))
        result = env.reset(td)
        assert ("tokens", "prompt") in result.keys(True, True)

    def test_with_tokenizer_provides_tokens(self, tokenizer):
        """Test that with_tokenizer factory creates env that provides tokens."""
        env = ChatEnv.with_tokenizer(
            tokenizer=tokenizer,
            batch_size=(1,),
        )
        td = TensorDict({"query": "Test"}, batch_size=(1,))
        result = env.reset(td)
        assert ("tokens", "prompt") in result.keys(True, True)

    def test_tokens_consistency_across_multiple_steps(self, tokenizer):
        """Test that tokens remain consistent across multiple steps."""
        env = ChatEnv.with_tokenizer(
            tokenizer=tokenizer,
            batch_size=(1,),
        )

        # Reset
        td = TensorDict({"query": "What is 2+2?"}, batch_size=(1,))
        result = env.reset(td)
        history = result.get(("history", "prompt"))

        # First response - create with batch_size=1 (message dim), then add batch dimension
        response1 = History(
            role="assistant", content="The answer is 4.", batch_size=1
        ).unsqueeze(0)
        history_full1 = history.extend(response1, inplace=False, dim=-1)
        action_td = result.clone()
        action_td.set(("history", "full"), history_full1)
        step1 = env.step(action_td)
        next1 = step1["next"]
        tokens1 = next1.get(("tokens", "prompt"), as_list=True)[0]

        # Second message - need proper batch dimensions
        history2 = next1.get(("history", "prompt"))
        user2 = History(
            role="user", content="And what is 3+3?", batch_size=1
        ).unsqueeze(0)
        history_with_user2 = history2.extend(user2, inplace=False, dim=-1)
        response2 = History(
            role="assistant", content="That would be 6.", batch_size=1
        ).unsqueeze(0)
        history_full2 = history_with_user2.extend(response2, inplace=False, dim=-1)

        # We need to manually update history.prompt to include user2
        action_td2 = next1.clone()
        action_td2.set(("history", "prompt"), history_with_user2)
        action_td2.set(("history", "full"), history_full2)
        step2 = env.step(action_td2)
        next2 = step2["next"]
        tokens2 = next2.get(("tokens", "prompt"), as_list=True)[0]

        # Tokens should keep growing
        assert tokens2.numel() > tokens1.numel()

        # Verify the content makes sense by decoding
        decoded = tokenizer.decode(tokens2, skip_special_tokens=True)
        assert "2+2" in decoded or "2 + 2" in decoded
        assert "3+3" in decoded or "3 + 3" in decoded

    def test_incremental_tokenizer_spec_transform(self, tokenizer):
        """Test that IncrementalTokenizer correctly transforms observation spec."""
        env = ChatEnv(
            batch_size=(1,),
            tokenizer=tokenizer,
        )
        transform = IncrementalTokenizer(tokenizer)
        env = TransformedEnv(env, transform)

        # The spec should include tokens.prompt
        obs_spec = env.observation_spec
        assert ("tokens", "prompt") in obs_spec.keys(True, True)

    def test_custom_keys(self, tokenizer):
        """Test that custom history_key and tokens_key work."""
        env = ChatEnv(
            batch_size=(1,),
            tokenizer=tokenizer,
        )
        transform = IncrementalTokenizer(
            tokenizer,
            history_key=("history", "prompt"),
            tokens_key=("my_tokens", "all"),
        )
        env = TransformedEnv(env, transform)

        td = TensorDict({"query": "Hello"}, batch_size=(1,))
        result = env.reset(td)

        # Should use custom tokens key
        assert ("my_tokens", "all") in result.keys(True, True)

    def test_empty_history_handling(self, tokenizer):
        """Test handling of minimal history (just user message)."""
        env = ChatEnv(
            batch_size=(1,),
            tokenizer=tokenizer,
            # No system prompt
        )
        env = TransformedEnv(env, IncrementalTokenizer(tokenizer))

        td = TensorDict({"query": "Hi"}, batch_size=(1,))
        result = env.reset(td)

        # Should still produce valid tokens
        assert ("tokens", "prompt") in result.keys(True, True)
        tokens = result.get(("tokens", "prompt"), as_list=True)
        assert tokens[0].numel() > 0

    @pytest.mark.parametrize(
        "tokens_key, expected_full_key, decoy_key",
        [
            pytest.param(
                ("obs", "tok", "prompt"),
                ("obs", "tok", "full"),
                ("obs", "full"),
                id="nested",
            ),
            pytest.param(
                "tokens",
                ("tokens", "full"),
                "tokens_full",
                id="string",
            ),
            pytest.param(
                ("tokens",),
                ("tokens", "full"),
                "full",
                id="one_tuple",
            ),
        ],
    )
    def test_step_tokens_full_key(self, tokens_key, expected_full_key, decoy_key):
        """Reuse tokens.full under the last NestedKey component; decoys fail the old lookups."""
        tokens_full = torch.tensor([1, 2, 3])
        decoy = torch.tensor([9, 9, 9])
        transform = IncrementalTokenizer(
            self.DummyTokenizer(),
            tokens_key=tokens_key,
        )
        td = TensorDict(
            {
                expected_full_key: tokens_full,
                decoy_key: decoy,
            },
            batch_size=(),
        )
        next_td = TensorDict(batch_size=())
        out = transform._step(td, next_td)
        assert torch.equal(out[tokens_key], tokens_full)

    def test_step_tokens_full_unequal_lengths_without_history(self):
        tokens = [
            torch.tensor([1, 2, 3]),
            torch.tensor([4, 5]),
        ]

        tokens_td = lazy_stack(
            [
                TensorDict({"full": token}, batch_size=())
                for token in tokens
            ]
        )
        td = TensorDict({"tokens": tokens_td}, batch_size=(2,))
        next_td = TensorDict(batch_size=(2,))

        transform = IncrementalTokenizer(self.DummyTokenizer())
        out = transform._step(td, next_td)

        result = out.get(("tokens", "prompt"))

        assert result.is_nested
        for actual, expected in zip(result.unbind(), tokens):
            assert torch.equal(actual, expected)

    def test_step_tokens_full_unequal_lengths_with_history(self, tokenizer):
        """Handle unequal token lengths through the public env.step() API."""
        env = ChatEnv.with_tokenizer(batch_size=(2,), tokenizer=tokenizer)
        td = TensorDict({"query": ["Hi", "Explain how neural networks learn in detail."]},batch_size=(2,),)
        result = env.reset(td)
        old_tokens = result.get(("tokens", "prompt"), as_list=True)
        history = result.get(("history", "prompt"))
        replies = [
            "Hello! How can I help?",
            "Neural networks learn by adjusting their weights using training data and optimization.",
        ]
        response = History(
            role=[["assistant"], ["assistant"]],
            content=[[replies[0]], [replies[1]]],
            batch_size=(2, 1),
        )
        history_full = history.extend(response, inplace=False, dim=-1)

        assert old_tokens[0].numel() != old_tokens[1].numel()

        full_tokens = [
            torch.cat(
                [
                    old_tokens[i],
                    torch.tensor(
                        tokenizer(replies[i], add_special_tokens=False)["input_ids"]
                    ),
                ]
            )
            for i in range(2)
        ]

        # Build the nested tokens child that occurs in the real batched workflow.
        tokens_td = lazy_stack(
            [
                TensorDict(
                    {"prompt": old_tokens[i], "full": full_tokens[i]},
                    batch_size=(),
                )
                for i in range(2)
            ]
        )

        action_td = result.clone()
        action_td.set(("history", "full"), history_full)
        action_td.set("tokens", tokens_td)

        # Exercise the public environment step, not the transform's private method.
        next_td = env.step(action_td)["next"]

        new_tokens = next_td.get(("tokens", "prompt"), as_list=True)

        for old, new in zip(old_tokens, new_tokens):
            assert torch.equal(new[:old.numel()], old)
            assert new.numel() > old.numel()


class TestTokenizer:
    @pytest.mark.parametrize("tokenizer_cls", [Tokenizer, EnvTokenizer])
    @pytest.mark.filterwarnings("error::DeprecationWarning")
    def test_device_follows_env_to(self, tokenizer_cls):
        # Cached parent.device goes stale after env.to (issue #4345).

        class DummyTokenizer:
            def __call__(self, value, return_tensors="pt", **kwargs):
                batch = 1 if isinstance(value, str) else len(value)
                return {
                    "input_ids": torch.ones(batch, 2, dtype=torch.long),
                    "attention_mask": torch.ones(batch, 2, dtype=torch.long),
                }

        t = tokenizer_cls(
            in_keys=[("text", "prompt")],
            out_keys=[("tokens", "prompt")],
            tokenizer=DummyTokenizer(),
        )
        td = TensorDict({("text", "prompt"): "hello"})
        assert t.out_device is None
        out = t(td.clone())
        assert out["tokens", "prompt"].device == torch.device("cpu")
        with pytest.warns(DeprecationWarning, match=r"v0\.17.*out_device"):
            assert t.device is None

        env = TransformedEnv(CountingEnv(), t)
        try:
            for device in (None, "cpu", "meta"):
                if device is not None:
                    env.to(device)
                expected = torch.device(device) if device is not None else None
                assert t.out_device == expected
                out = t(td.clone())
                for key in ("prompt", "attention_mask"):
                    assert out["tokens", key].device == torch.device(device or "cpu")
                with pytest.warns(DeprecationWarning, match=r"v0\.17.*out_device"):
                    assert t.device == t.out_device
        finally:
            env.close()


class TestPolicyVersion:
    def test_compatibility_alias(self):
        assert PolicyVersion is EnvPolicyVersion

    def test_int_version_dtype_and_device(self):
        """Integer policy version must stay int64 and follow the tensordict device.

        Regression for a bug where ``version_type="int"`` was cast to float
        and dropped the device, producing CPU float tensors that mismatched
        the surrounding tensordict.
        """
        import torch

        transform = PolicyVersion(version_type="int")
        transform.version = 7

        td = TensorDict(batch_size=(4,))
        out = transform._step(td, td.copy())
        version = out.get("policy_version")
        assert version.dtype == torch.int64
        assert version.shape == (4,)
        assert torch.equal(version, torch.full((4,), 7, dtype=torch.int64))

        if torch.cuda.is_available():
            td_cuda = TensorDict(batch_size=(4,), device="cuda")
            out_cuda = transform._step(td_cuda, td_cuda.copy())
            version_cuda = out_cuda.get("policy_version")
            assert version_cuda.dtype == torch.int64
            assert version_cuda.device.type == "cuda"


_CROSS_DEVICE_PARAMS = [
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
        ],
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="needs MPS"
        ),
    ),
]


class _MockLLMModule(nn.Module):
    """Minimal stand-in for an LLM wrapper used by KL / log-prob transforms."""

    def __init__(self, input_mode: str = "tokens", *, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, device=device))
        self.generate = False
        self.return_log_probs = True
        self.input_mode = input_mode
        self.in_keys = [("tokens", "full")]
        self.log_probs_key = "log_probs"
        self.pad_output = True

    def forward(self, tensordict: TensorDict) -> TensorDict:
        if not self.pad_output and tensordict.ndim:
            return lazy_stack([self(row) for row in tensordict])
        tokens = tensordict.get(("tokens", "full"))
        tensordict[("log_probs", "full")] = (
            tokens.to(dtype=self.weight.dtype) * self.weight
        )
        return tensordict


class _DummyTokensParent:
    class base_env:
        input_mode = "tokens"


class TestKLRewardTransformKeys:
    def test_unpadded_assistant_masks(self):
        model = _MockLLMModule()
        model.pad_output = False
        env = TransformedEnv(
            ChatEnv(batch_size=(2,), input_mode="text"),
            KLRewardTransform(model, add_to_reward=False),
        )
        td = lazy_stack(
            [
                TensorDict(
                    {
                        ("text", "full"): "response",
                        ("tokens", "full"): torch.arange(1, length + 1),
                        ("log_probs", "full"): torch.zeros(length),
                        ("masks", "all_assistant_mask"): torch.arange(length) > 0,
                        "next": TensorDict({}),
                    }
                )
                for length in (2, 3)
            ]
        )
        result = env.transform(td)
        first, second = result.get(("next", "kl_penalty"), as_list=True)
        torch.testing.assert_close(first.squeeze(-1), torch.tensor([0.0, -2.0]))
        torch.testing.assert_close(second.squeeze(-1), torch.tensor([0.0, -2.0, -3.0]))

    def test_kl_reward_transform_rejects_non_string_key(self):
        # unravel_key turns ("reward", 1) into the empty key (); the transform
        # must reject it rather than read and write the root.
        with pytest.raises(ValueError, match="invalid in_keys"):
            KLRewardTransform(_MockLLMModule(), in_keys=[("reward", 1)])


class TestKLModuleDevice:
    @pytest.mark.parametrize("accelerator", _CROSS_DEVICE_PARAMS)
    def test_retrieve_log_prob_constructor_device_moves_cpu_input(self, accelerator):
        model = _MockLLMModule(device=accelerator)
        transform = RetrieveLogProb(model, assistant_only=False, device=accelerator)
        with pytest.warns(DeprecationWarning, match="removed in v0.17") as rec:
            assert transform.device == torch.device(accelerator)
        assert rec.list[0].filename == __file__
        td = TensorDict(
            {("tokens", "full"): torch.ones(2, 4, dtype=torch.long)},
            batch_size=[2],
            device="cpu",
        )
        out = transform(td)
        log_probs = out.get(("log_probs", "full"))
        assert torch.isfinite(log_probs).all()
        assert log_probs.shape == (2, 4)

    @pytest.mark.parametrize("accelerator", _CROSS_DEVICE_PARAMS)
    def test_retrieve_log_prob_to_accelerator_does_not_recast_input(self, accelerator):
        transform = RetrieveLogProb(
            _MockLLMModule(), assistant_only=False, device="cpu"
        ).to(accelerator)
        td = TensorDict(
            {
                ("tokens", "full"): torch.ones(
                    2, 4, dtype=torch.long, device=accelerator
                )
            },
            batch_size=[2],
            device=accelerator,
        )
        out = transform(td)
        log_probs = out.get(("log_probs", "full"))
        assert torch.isfinite(log_probs).all()
        assert log_probs.device.type == torch.device(accelerator).type

    def test_retrieve_log_prob_to_meta_does_not_recast_input(self):
        transform = RetrieveLogProb(
            _MockLLMModule(), assistant_only=False, device="cpu"
        ).to("meta")
        td = TensorDict(
            {("tokens", "full"): torch.ones(2, 4, dtype=torch.long, device="meta")},
            batch_size=[2],
            device="meta",
        )
        out = transform(td)
        assert out.get(("log_probs", "full")).device.type == "meta"

    @pytest.mark.parametrize("accelerator", _CROSS_DEVICE_PARAMS)
    def test_kl_reward_transform_constructor_device_moves_cpu_input(self, accelerator):
        model = _MockLLMModule(device=accelerator)
        transform = KLRewardTransform(model, device=accelerator)
        transform.__dict__["_parent"] = _DummyTokensParent()
        with pytest.warns(DeprecationWarning, match="removed in v0.17") as rec:
            assert transform.device == torch.device(accelerator)
        assert rec.list[0].filename == __file__
        td = TensorDict(
            {
                ("tokens", "full"): torch.ones(2, 4, dtype=torch.long),
                ("log_probs", "full"): torch.zeros(2, 4),
                ("masks", "all_assistant_mask"): torch.ones(2, 4, dtype=torch.bool),
            },
            batch_size=[2],
            device="cpu",
        )
        next_td = TensorDict(
            {"reward": torch.zeros(2, 4, 1)},
            batch_size=[2],
            device="cpu",
        )
        out = transform._step(td, next_td)
        assert out.device.type == "cpu"
        assert torch.isfinite(out["kl_penalty"]).all()
        assert out["kl_penalty"].device.type == "cpu"
        assert out["ref_log_probs"].device.type == "cpu"

    @pytest.mark.parametrize("accelerator", _CROSS_DEVICE_PARAMS)
    def test_kl_reward_transform_to_accelerator_does_not_recast_input(
        self, accelerator
    ):
        transform = KLRewardTransform(_MockLLMModule(), device="cpu").to(accelerator)
        # Transform.to() clears the parent cache; attach after the device move.
        transform.__dict__["_parent"] = _DummyTokensParent()
        td = TensorDict(
            {
                ("tokens", "full"): torch.ones(
                    2, 4, dtype=torch.long, device=accelerator
                ),
                ("log_probs", "full"): torch.zeros(2, 4, device=accelerator),
                ("masks", "all_assistant_mask"): torch.ones(
                    2, 4, dtype=torch.bool, device=accelerator
                ),
                "next": TensorDict(
                    {"reward": torch.zeros(2, 4, 1, device=accelerator)},
                    batch_size=[2],
                    device=accelerator,
                ),
            },
            batch_size=[2],
            device=accelerator,
        )
        out = transform(td)["next"]
        assert out.device.type == torch.device(accelerator).type
        assert torch.isfinite(out["kl_penalty"]).all()
        assert out["kl_penalty"].device.type == torch.device(accelerator).type
        assert out["ref_log_probs"].device.type == torch.device(accelerator).type

    def test_kl_reward_transform_to_meta_does_not_recast_input(self):
        transform = KLRewardTransform(_MockLLMModule(), device="cpu").to("meta")
        # Transform.to() clears the parent cache; attach after the device move.
        transform.__dict__["_parent"] = _DummyTokensParent()
        td = TensorDict(
            {
                ("tokens", "full"): torch.ones(2, 4, dtype=torch.long, device="meta"),
                ("log_probs", "full"): torch.zeros(2, 4, device="meta"),
                ("masks", "all_assistant_mask"): torch.ones(
                    2, 4, dtype=torch.bool, device="meta"
                ),
                "next": TensorDict(
                    {"reward": torch.zeros(2, 4, 1, device="meta")},
                    batch_size=[2],
                    device="meta",
                ),
            },
            batch_size=[2],
            device="meta",
        )
        out = transform(td)["next"]
        assert out["kl_penalty"].device.type == "meta"
        assert out["ref_log_probs"].device.type == "meta"


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
