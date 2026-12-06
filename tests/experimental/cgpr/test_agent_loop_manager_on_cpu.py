# Copyright 2025 Individual Contributor: CGPR authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CGPRAgentLoopManager with a fake rollout backend (no Ray, no GPU)."""

import sys
import types
from collections import defaultdict

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl.experimental.cgpr.agent_loop_manager import CGPRAgentLoopManager, group_rows_by_uid, response_token_count
from verl.experimental.cgpr.config import CGPRConfig
from verl.protocol import DataProto
from verl.utils.model import compute_position_id_with_mask

PROMPT_LEN = 8
RESPONSE_LEN = 6
REWARD_EXTRA_KEYS = ["score", "code", "feedback", "valid"]


def hard_problem_policy(problem, depth, occurrence):
    """'hard' fails initially and is fixed by any refinement; 'mixed' already has reward contrast."""
    if problem == "hard":
        return (0.0 if depth == 0 else 1.0), True
    if problem == "mixed":
        return float(occurrence % 2), True
    if problem == "unfixable":
        return 0.0, True
    if problem == "solved":
        return 1.0, True
    if problem == "flaky":
        # The first group fails completely, the next independent group is mixed.
        return (0.0 if occurrence < 4 else float(occurrence % 2)), True
    raise ValueError(problem)


def fake_rollout(batch: DataProto, policy, counters) -> DataProto:
    """Mimics AgentLoopWorker._postprocess for a single-turn agent with the agent reward loop enabled."""
    size = len(batch)
    prompts = torch.zeros(size, PROMPT_LEN, dtype=torch.long)
    responses = torch.zeros(size, RESPONSE_LEN, dtype=torch.long)
    attention_mask = torch.zeros(size, PROMPT_LEN + RESPONSE_LEN, dtype=torch.long)
    response_mask = torch.zeros(size, RESPONSE_LEN, dtype=torch.long)
    rm_scores = torch.zeros(size, RESPONSE_LEN, dtype=torch.float32)
    rollout_log_probs = torch.zeros(size, RESPONSE_LEN, dtype=torch.float32)
    scores, codes, feedbacks, valids = [], [], [], []
    raw_prompts = np.empty(size, dtype=object)

    for i in range(size):
        messages = list(batch.non_tensor_batch["raw_prompt"][i])
        raw_prompts[i] = messages
        problem = messages[0]["content"]
        depth = (len(messages) - 1) // 2
        occurrence = counters[(problem, depth)]
        counters[(problem, depth)] += 1
        reward, valid = policy(problem, depth, occurrence)

        prompt_len = min(PROMPT_LEN, len(messages) + 1)
        prompts[i, PROMPT_LEN - prompt_len :] = torch.arange(1, prompt_len + 1)
        attention_mask[i, PROMPT_LEN - prompt_len : PROMPT_LEN] = 1
        response_len = min(RESPONSE_LEN, 2 + depth)
        responses[i, :response_len] = 100 + 10 * depth + torch.arange(response_len)
        attention_mask[i, PROMPT_LEN : PROMPT_LEN + response_len] = 1
        response_mask[i, :response_len] = 1
        rm_scores[i, response_len - 1] = reward
        rollout_log_probs[i, :response_len] = -0.1 * (depth + 1)

        scores.append(reward)
        # Refined programs are longer, to catch fixed-width string truncation.
        codes.append(f"{problem}-code-d{depth}" + "!" * 5 * depth)
        feedbacks.append(f"{problem}-fb-d{depth}")
        valids.append(valid)

    tensors = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "response_mask": response_mask,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention_mask,
            "position_ids": compute_position_id_with_mask(attention_mask),
            "rm_scores": rm_scores,
            "rollout_log_probs": rollout_log_probs,
        },
        batch_size=size,
    )
    non_tensor = {
        "__num_turns__": np.full(size, 2, dtype=np.int32),
        "score": np.array(scores),
        "code": np.array(codes),
        "feedback": np.array(feedbacks),
        "valid": np.array(valids),
        "raw_prompt": raw_prompts,
    }
    return DataProto(
        batch=tensors,
        non_tensor_batch=non_tensor,
        meta_info={"reward_extra_keys": list(REWARD_EXTRA_KEYS), "timing": {"agent_loop/generate_sequences/mean": 0.0}},
    )


class FakeCGPRManager(CGPRAgentLoopManager):
    def __init__(self, policy=hard_problem_policy, num_workers=2, **cgpr_kwargs):
        # Skip AgentLoopManager.__init__: no Ray workers, generation is faked.
        self._init_cgpr(CGPRConfig(**cgpr_kwargs))
        self.agent_loop_workers = [None] * num_workers
        self.policy = policy
        self.counters = defaultdict(int)
        self.calls: list[DataProto] = []

    async def _generate(self, batch: DataProto) -> DataProto:
        self.calls.append(batch)
        return fake_rollout(batch, self.policy, self.counters)


def make_prompts(problems, n, validate=False, step=1) -> DataProto:
    rows = [problem for problem in problems for _ in range(n)]
    raw_prompts = np.empty(len(rows), dtype=object)
    for i, problem in enumerate(rows):
        raw_prompts[i] = [{"role": "user", "content": problem}]
    meta_info = {"global_steps": step}
    if validate:
        meta_info["validate"] = True
    return DataProto(
        batch=None,
        non_tensor_batch={
            "raw_prompt": raw_prompts,
            "uid": np.array([f"uid-{problem}" for problem in rows], dtype=object),
            "data_source": np.array(["test"] * len(rows), dtype=object),
            "priority": np.arange(len(rows)),
        },
        meta_info=meta_info,
    )


def rewards_of(output: DataProto) -> list[float]:
    return output.batch["rm_scores"].sum(dim=-1).tolist()


def test_group_rows_by_uid_keeps_order():
    assert group_rows_by_uid(np.array(["b", "b", "a", "a", "b"], dtype=object)) == [[0, 1, 4], [2, 3]]


def test_validation_batches_are_not_refined():
    manager = FakeCGPRManager()
    output = manager.generate_sequences(make_prompts(["hard"], n=4, validate=True))
    assert len(manager.calls) == 1
    assert "cgpr_refined" not in output.non_tensor_batch


def test_grpo_mode_only_counts_zero_groups():
    manager = FakeCGPRManager(mode="grpo")
    output = manager.generate_sequences(make_prompts(["hard", "mixed", "solved"], n=4))

    assert len(manager.calls) == 1
    assert rewards_of(output) == [0.0] * 4 + [0.0, 1.0, 0.0, 1.0] + [1.0] * 4
    timing = output.meta_info["timing"]
    assert timing["cgpr/num_groups"] == 3.0
    assert timing["cgpr/zero_groups_initial"] == timing["cgpr/zero_groups"] == 2.0
    assert timing["cgpr/zero_groups_initial_frac"] == timing["cgpr/zero_groups_frac"] == pytest.approx(2 / 3)
    assert timing["cgpr/zero_groups_all_failed_initial"] == 1.0
    assert timing["cgpr/zero_groups_all_solved_initial"] == 1.0
    assert timing["cgpr/candidates"] == 0.0
    assert timing["cgpr/rollout_token_ratio"] == 1.0


def test_cumulative_zero_group_counters():
    manager = FakeCGPRManager(mode="grpo")
    manager.generate_sequences(make_prompts(["hard", "mixed"], n=4, step=1))
    output = manager.generate_sequences(make_prompts(["hard", "unfixable"], n=4, step=2))

    timing = output.meta_info["timing"]
    assert timing["cgpr/zero_groups"] == 2.0
    assert timing["cgpr/cum_zero_groups"] == 3.0
    assert timing["cgpr/cum_zero_groups_frac"] == pytest.approx(3 / 4)
    assert timing["cgpr/cum_rollout_tokens"] > timing["cgpr/rollout_tokens_initial"]


def test_metrics_go_to_the_active_wandb_run(monkeypatch):
    logged = []
    fake_wandb = types.SimpleNamespace(
        run=object(), log=lambda data, step=None, commit=None: logged.append((data, step, commit))
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    manager = FakeCGPRManager()
    output = manager.generate_sequences(make_prompts(["hard"], n=4, step=7))

    assert len(logged) == 1
    data, step, commit = logged[0]
    assert step == 7 and commit is False
    assert data["cgpr/zero_groups_initial"] == 1.0
    assert data["cgpr/zero_groups"] == 0.0
    assert not any(key.startswith("cgpr/") for key in output.meta_info["timing"])


def test_without_wandb_run_metrics_fall_back_to_timing(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(run=None, log=None))
    output = FakeCGPRManager().generate_sequences(make_prompts(["hard"], n=4))
    assert "cgpr/zero_groups_frac" in output.meta_info["timing"]


def test_informative_groups_are_left_untouched():
    manager = FakeCGPRManager()
    output = manager.generate_sequences(make_prompts(["mixed"], n=4))

    assert len(manager.calls) == 1
    assert rewards_of(output) == [0.0, 1.0, 0.0, 1.0]
    assert not output.non_tensor_batch["cgpr_refined"].any()
    timing = output.meta_info["timing"]
    assert timing["cgpr/zero_groups_initial_frac"] == 0.0
    assert timing["cgpr/rounds"] == 0.0
    assert timing["cgpr/rollout_token_ratio"] == 1.0


def test_uninformative_group_is_refined_into_an_informative_one():
    manager = FakeCGPRManager(refinement_budget=16, expansions_per_round=4)
    prompts = make_prompts(["hard", "mixed"], n=4)
    output = manager.generate_sequences(prompts)
    initial = manager.calls[0]
    initial_output = fake_rollout(initial, hard_problem_policy, defaultdict(int))

    # 1 initial generation + 16 / 4 refinement rounds, each with 4 requests of the 'hard' group only.
    assert len(manager.calls) == 5
    assert [len(call) for call in manager.calls[1:]] == [4, 4, 4, 4]

    # Anchor (slot 0) is kept; two candidates are accepted: [0, 1, 1, 0] maximizes the variance.
    assert rewards_of(output)[:4] == [0.0, 1.0, 1.0, 0.0]
    assert output.non_tensor_batch["cgpr_refined"].tolist() == [False, True, True, False] + [False] * 4
    assert output.non_tensor_batch["cgpr_depth"].tolist()[:4] == [0, 1, 1, 0]
    # The informative 'mixed' group is unchanged.
    assert rewards_of(output)[4:] == [0.0, 1.0, 0.0, 1.0]

    batch = output.batch
    # Refined responses are re-attached to the ORIGINAL prompts.
    assert torch.equal(batch["prompts"], initial_output.batch["prompts"])
    assert torch.equal(batch["input_ids"][:, :PROMPT_LEN], initial_output.batch["prompts"])
    assert torch.equal(batch["input_ids"][:, PROMPT_LEN:], batch["responses"])
    assert torch.equal(batch["attention_mask"][:, :PROMPT_LEN], initial_output.batch["attention_mask"][:, :PROMPT_LEN])
    assert torch.equal(batch["position_ids"], compute_position_id_with_mask(batch["attention_mask"]))
    for row in (1, 2):
        assert batch["response_mask"][row].sum().item() == 3  # depth-1 refinements are 3 tokens long
        assert batch["attention_mask"][row, PROMPT_LEN:].sum().item() == 3
        assert batch["responses"][row, 0].item() == 110
        assert torch.allclose(batch["rollout_log_probs"][row, :3], torch.full((3,), -0.2))
    for row in (0, 3):
        assert torch.equal(batch["responses"][row], initial_output.batch["responses"][row])

    # Reward extra info follows the trajectory and is not truncated.
    codes = output.non_tensor_batch["code"].tolist()
    assert codes[:4] == ["hard-code-d0", "hard-code-d1!!!!!", "hard-code-d1!!!!!", "hard-code-d0"]
    assert output.non_tensor_batch["score"].tolist()[:4] == [0.0, 1.0, 1.0, 0.0]

    timing = output.meta_info["timing"]
    assert timing["cgpr/zero_groups_initial"] == 1.0
    assert timing["cgpr/zero_groups_initial_frac"] == 0.5
    assert timing["cgpr/zero_groups"] == 0.0
    assert timing["cgpr/zero_groups_frac"] == 0.0
    assert timing["cgpr/attempted_groups"] == 1.0
    assert timing["cgpr/recovered_groups"] == 1.0
    assert timing["cgpr/candidates"] == 16.0
    assert timing["cgpr/accepted"] == 2.0
    assert timing["cgpr/replaced_trajectories"] == 2.0
    assert timing["cgpr/delta_v_mean"] == pytest.approx(0.25)
    assert timing["cgpr/rounds"] == 4.0
    assert timing["cgpr/rollout_token_ratio"] > 1.0
    assert "agent_loop/generate_sequences/mean" in timing


def test_refinement_prompts_carry_parent_program_and_feedback():
    manager = FakeCGPRManager(refinement_budget=4, expansions_per_round=4)
    manager.generate_sequences(make_prompts(["hard"], n=4))

    refinement_call = manager.calls[1]
    assert "priority" not in refinement_call.non_tensor_batch
    assert refinement_call.non_tensor_batch["uid"].tolist() == ["uid-hard"] * 4
    for messages in refinement_call.non_tensor_batch["raw_prompt"]:
        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert messages[0]["content"] == "hard"
        assert "hard-code-d0" in messages[1]["content"]
        assert "hard-fb-d0" in messages[2]["content"]


def test_unfixable_group_spends_budget_and_stays_unchanged():
    manager = FakeCGPRManager(refinement_budget=8, expansions_per_round=4)
    output = manager.generate_sequences(make_prompts(["unfixable"], n=4))
    assert len(manager.calls) == 3
    assert rewards_of(output) == [0.0] * 4
    assert not output.non_tensor_batch["cgpr_refined"].any()
    assert output.meta_info["timing"]["cgpr/zero_groups_frac"] == 1.0


def test_cgpr_skips_saturated_groups():
    manager = FakeCGPRManager()
    output = manager.generate_sequences(make_prompts(["solved"], n=4))
    assert len(manager.calls) == 1
    assert output.meta_info["timing"]["cgpr/zero_groups_all_solved_initial"] == 1.0


def test_resample_mode_replaces_zero_group_with_fresh_informative_group():
    manager = FakeCGPRManager(mode="resample")
    output = manager.generate_sequences(make_prompts(["flaky", "mixed"], n=4))

    # One fresh group for 'flaky' only; it is drawn from the unchanged prompt.
    assert len(manager.calls) == 2
    assert len(manager.calls[1]) == 4
    assert all(len(messages) == 1 for messages in manager.calls[1].non_tensor_batch["raw_prompt"])
    assert rewards_of(output)[:4] == [0.0, 1.0, 0.0, 1.0]
    assert output.non_tensor_batch["cgpr_refined"].tolist() == [True] * 4 + [False] * 4
    assert torch.equal(output.batch["input_ids"][:, PROMPT_LEN:], output.batch["responses"])

    timing = output.meta_info["timing"]
    assert timing["cgpr/zero_groups_initial"] == 1.0
    assert timing["cgpr/zero_groups"] == 0.0
    assert timing["cgpr/candidates"] == 4.0
    assert timing["cgpr/replaced_trajectories"] == 4.0
    assert timing["cgpr/rounds"] == 1.0
    assert timing["cgpr/rollout_token_ratio"] == pytest.approx(1.5)


def test_resample_mode_gives_up_after_max_rounds():
    manager = FakeCGPRManager(mode="resample", resample_max_rounds=3)
    output = manager.generate_sequences(make_prompts(["unfixable"], n=4))
    assert len(manager.calls) == 4
    assert rewards_of(output) == [0.0] * 4
    timing = output.meta_info["timing"]
    assert timing["cgpr/zero_groups_frac"] == 1.0
    assert timing["cgpr/candidates"] == 12.0
    assert timing["cgpr/rollout_token_ratio"] == pytest.approx(4.0)


def test_refinement_batches_are_padded_to_the_number_of_workers():
    manager = FakeCGPRManager(num_workers=3, refinement_budget=4, expansions_per_round=4)
    output = manager.generate_sequences(make_prompts(["hard"], n=4))

    assert all(len(call) % 3 == 0 for call in manager.calls[1:])
    assert len(output) == 4
    assert rewards_of(output) == [0.0, 1.0, 1.0, 0.0]


def test_missing_feedback_key_fails_fast():
    manager = FakeCGPRManager(feedback_key="does_not_exist")
    with pytest.raises(ValueError, match="does_not_exist"):
        manager.generate_sequences(make_prompts(["hard"], n=4))


def test_response_token_count():
    output = fake_rollout(make_prompts(["hard"], n=2), hard_problem_policy, defaultdict(int))
    assert response_token_count(output) == 4
