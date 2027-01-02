# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from torchrl.envs import SerialEnv
from torchrl.envs.llm import make_swebench, SWEBenchInstance, SWEBenchWrapper
from torchrl.envs.llm.libs import swebench as swebench_lib

PATCH = "--- a/README.md\n+++ b/README.md\n@@ -1 +1,3 @@\n-bug\n+```\n+fix\n+```\n"


def make_row(name="a", **kwargs):
    return {
        "instance_id": name,
        "repo": "owner/repo",
        "base_commit": "abc123",
        "problem_statement": f"Issue of {name}",
        "FAIL_TO_PASS": ["test_bug"],
        "PASS_TO_PASS": ["test_ok"],
        "patch": "GOLD_PATCH",
        **kwargs,
    }


class FakeRunner:
    """In-memory repository where ``test_bug`` passes once PATCH is applied."""

    def __init__(self, results=None):
        self.results = results
        self.instance = None
        self.fixed = False
        self.evaluations = 0

    def reset(self, instance):
        self.instance = instance
        self.fixed = False

    def execute(self, command):
        return f"ran <{command.strip()}>", 3 if "fail" in command else 0

    def apply_patch(self, patch):
        if patch != PATCH:
            return "patch does not apply", 1
        self.fixed = True
        return "patch applied", 0

    def evaluate(self):
        self.evaluations += 1
        if self.results is not None:
            return self.results
        return {"test_bug": self.fixed, "test_ok": True}

    def close(self):
        pass


class FakeTokenizer:
    """A tokenizer rendering conversations in the ChatML format."""

    name_or_path = "fake"
    chat_template = "chatml"

    def apply_chat_template(self, conversation, add_generation_prompt, **kwargs):
        text = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in conversation
        )
        return text + "<|im_start|>assistant\n" * add_generation_prompt


def make_env(runner=None, rows=None, **kwargs):
    return make_swebench(
        runner=FakeRunner() if runner is None else runner,
        instances=[make_row()] if rows is None else rows,
        tokenizer=FakeTokenizer(),
        **kwargs,
    )


def block(content, language="bash"):
    return f"Some reasoning.\n```{language}\n{content.rstrip()}\n```<|im_end|>"


def scripted_policy(*responses):
    responses = iter(responses)

    def policy(td):
        response = next(responses)
        td["text_response"] = [response] * td.shape[0] if td.ndim else response
        return td

    return policy


class TestSWEBench:
    @pytest.mark.parametrize("batched", [False, True])
    def test_specs(self, batched):
        env = SerialEnv(2, make_env) if batched else make_env()
        env.check_env_specs(break_when_any_done="both")

    def test_wrapper_specs(self):
        instance = SWEBenchInstance.from_dict(make_row())
        env = SWEBenchWrapper(runner=FakeRunner(), instances=[instance])
        env.check_env_specs()

    def test_solve(self):
        env = make_env()
        rollout = env.rollout(
            10, scripted_policy(block("ls"), block(PATCH, "diff"), block("submit"))
        )
        assert rollout["next", "reward"].squeeze(-1).tolist() == [0.0, 0.0, 1.0]
        assert rollout["next", "terminated"].squeeze(-1).tolist() == [
            False,
            False,
            True,
        ]
        assert not rollout["next", "truncated"].any()

        # Each output must be visible in the prompt that directly follows the command
        assert "Issue of a" in rollout[0]["text"]
        assert "ran <ls>" in rollout[1]["text"]
        assert "patch applied" in rollout[2]["text"]
        history = rollout[-1]["next", "history"]
        assert list(history.role) == ["system"] + ["user", "assistant"] * 3 + ["user"]
        # The raw response is preserved for training
        assert rollout[0]["text_response"] == block("ls")
        # The solution must not leak
        assert "GOLD_PATCH" not in rollout[-1]["next", "text"]
        assert "test_bug" not in rollout[-1]["next", "text"]

    def test_batched_history(self):
        env = SerialEnv(2, make_env)
        rollout = env.rollout(2, scripted_policy(block("one"), block("two")))
        for i in range(2):
            text = rollout[i, -1]["next", "text"]
            assert text.index("ran <one>") < text.index("ran <two>")

    @pytest.mark.parametrize(
        "results,reward",
        [
            ({"test_bug": True, "test_ok": True, "unlisted": False}, 1.0),
            ({"test_bug": False, "test_ok": True}, 0.0),
            ({"test_bug": True, "test_ok": False}, 0.0),
            ({"test_bug": True}, 0.0),
        ],
        ids=["resolved", "not_fixed", "regression", "missing"],
    )
    def test_reward(self, results, reward):
        env = make_env(FakeRunner(results))
        rollout = env.rollout(10, scripted_policy(block("submit")))
        assert rollout["next", "reward"].tolist() == [[reward]]
        assert rollout["next", "terminated"].all()

    def test_truncation(self):
        # The fix is applied but not submitted
        runner = FakeRunner()
        env = make_env(runner, max_steps=2)
        rollout = env.rollout(10, scripted_policy(block(PATCH, "diff"), block("ls")))
        assert rollout["next", "truncated"].squeeze(-1).tolist() == [False, True]
        assert not rollout["next", "terminated"].any()
        assert not rollout["next", "reward"].any()
        assert runner.evaluations == 0

    def test_submit_at_last_step(self):
        env = make_env(max_steps=2)
        rollout = env.rollout(
            10, scripted_policy(block(PATCH, "diff"), block("submit"))
        )
        assert rollout["next", "reward"].sum() == 1
        assert rollout["next", "terminated"][-1].all()
        assert not rollout["next", "truncated"].any()

    @pytest.mark.parametrize(
        "response,expected",
        [
            ("```bash\nls\n```\n" + block("pwd", "sh"), "ran <pwd>"),
            (block("fail"), "Exit code: 3"),
            (block("garbage", "diff"), "patch does not apply"),
            ("no block", "No valid action found"),
            (block("print(1)", "python"), "No valid action found"),
            (block(""), "No valid action found"),
        ],
        ids=["last_block", "exit_code", "bad_patch", "no_block", "language", "empty"],
    )
    def test_action_parsing(self, response, expected):
        # Episodes go on, and a step is used, whatever the action
        env = make_env(max_steps=5)
        rollout = env.rollout(1, scripted_policy(response))
        text = rollout[0]["next", "text"]
        assert expected in text
        assert "Remaining steps: 4" in text
        assert not rollout["next", "done"].any()

    def test_reset_clears_episode(self):
        env = make_env(max_steps=2)
        env.rollout(10, scripted_policy(block(PATCH, "diff"), block("ls")))
        td = env.reset()
        assert list(td["history"].role) == ["system", "user"]
        assert "Remaining steps: 2" in td["text"]
        # The previous patch is gone
        rollout = env.rollout(10, scripted_policy(block("submit")))
        assert not rollout["next", "reward"].any()

    def test_instance_sampling(self):
        env = make_env(rows=[make_row(name) for name in "abcd"])

        def sample(seed):
            env.set_seed(seed)
            return [env.reset()["instance_id"] for _ in range(20)]

        ids = sample(0)
        assert set(ids) == set("abcd")
        assert sample(0) == ids
        assert sample(1) != ids

    def test_instance_ids(self):
        rows = [make_row(name) for name in "abc"]
        env = make_env(rows=rows, instance_ids=["b"])
        assert {env.reset()["instance_id"] for _ in range(5)} == {"b"}
        with pytest.raises(ValueError, match="Unknown SWE-bench instance ids"):
            make_env(rows=rows, instance_ids=["z"])

    def test_instance_from_dict(self):
        row = make_row(FAIL_TO_PASS=json.dumps(["x", "y"]), PASS_TO_PASS=json.dumps([]))
        instance = SWEBenchInstance.from_dict(row)
        assert instance.fail_to_pass == ("x", "y")
        assert instance.pass_to_pass == ()
        assert instance.raw == row
        with pytest.raises(ValueError, match="no FAIL_TO_PASS"):
            SWEBenchInstance.from_dict(make_row(FAIL_TO_PASS="[]"))

    def test_load_dataset(self, monkeypatch):
        def load_dataset(name, split):
            return [make_row(f"{name}-{split}")]

        monkeypatch.setattr(swebench_lib, "_has_datasets", True)
        monkeypatch.setitem(
            sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset)
        )
        env = make_swebench(
            runner=FakeRunner(), tokenizer=FakeTokenizer(), dataset="data", split="dev"
        )
        assert env.reset()["instance_id"] == "data-dev"

    def test_missing_dependencies(self, monkeypatch):
        monkeypatch.setattr(swebench_lib, "_has_datasets", False)
        monkeypatch.setattr(swebench_lib, "_has_swebench", False)
        with pytest.raises(ImportError, match="pip install datasets"):
            make_swebench(runner=FakeRunner(), tokenizer=FakeTokenizer())
        with pytest.raises(ImportError, match="pip install swebench"):
            make_swebench(instances=[make_row()], tokenizer=FakeTokenizer())
        # Installing swebench is not sufficient: a runner is still needed
        monkeypatch.setattr(swebench_lib, "_has_swebench", True)
        with pytest.raises(ValueError, match="pass a `runner`"):
            make_swebench(instances=[make_row()], tokenizer=FakeTokenizer())


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
