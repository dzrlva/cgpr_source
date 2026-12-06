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

import random

import pytest

from verl.experimental.cgpr.config import CGPRConfig
from verl.experimental.cgpr.refiner import GroupRefiner, is_saturated, is_uninformative


def run_to_completion(refiner, reward_fn, per_round=4):
    """Drive a refiner like the verl manager does; returns the number of rounds."""
    rounds = 0
    while True:
        requests = refiner.propose(per_round)
        if not requests:
            return rounds
        rounds += 1
        for node in requests:
            reward, valid = reward_fn(node)
            refiner.integrate(node, reward, payload=("child-of", node.node_id), valid=valid)


def test_predicates():
    assert is_uninformative([0.3, 0.3, 0.3], tau_group=1e-4)
    assert not is_uninformative([0.0, 1.0], tau_group=1e-4)
    assert is_saturated([1.0, 0.9995], saturation_threshold=0.999)
    assert not is_saturated([1.0, 0.5], saturation_threshold=0.999)


def test_informative_group_is_not_refined():
    refiner = GroupRefiner([0.0, 1.0, 0.0, 1.0])
    assert not refiner.needs_refinement
    assert not refiner.active
    assert refiner.propose(4) == []
    assert refiner.replaced_slots() == []


def test_saturated_group_is_skipped():
    refiner = GroupRefiner([1.0] * 4)
    assert refiner.saturated
    assert not refiner.needs_refinement
    assert refiner.propose(4) == []


@pytest.mark.parametrize("mode", ["grpo", "resample"])
def test_other_modes_skip_refinement(mode):
    refiner = GroupRefiner([0.0] * 4, config=CGPRConfig(mode=mode))
    assert not refiner.needs_refinement


def test_budget_is_spent_exactly_and_group_size_is_fixed():
    config = CGPRConfig(refinement_budget=16)
    refiner = GroupRefiner([0.0] * 8, payloads=list(range(8)), config=config)

    calls = []

    def reward_fn(node):
        calls.append(node)
        return 0.0, True

    rounds = run_to_completion(refiner, reward_fn, per_round=4)

    assert len(calls) == 16
    assert rounds == 4
    assert refiner.remaining_budget == 0
    assert refiner.tree.total_expansions == 16
    assert len(refiner.tree) == 8 + 16
    assert len(refiner.final_members()) == 8
    # Nothing improved the dispersion, so the group is untouched.
    assert refiner.replaced_slots() == []
    assert refiner.stats().num_candidates == 16


def test_successful_refinement_makes_group_informative_and_keeps_anchor():
    config = CGPRConfig(refinement_budget=4)
    refiner = GroupRefiner([0.0] * 4, payloads=["a", "b", "c", "d"], config=config)
    anchor = refiner.group.anchor

    run_to_completion(refiner, lambda node: (1.0, True))

    stats = refiner.stats()
    assert stats.refined
    assert stats.initial_variance == 0.0
    assert stats.final_variance >= config.tau_group
    assert stats.delta_v > 0
    assert refiner.group.anchor is anchor
    assert refiner.final_members()[refiner.group.anchor_slot] is anchor
    # Accepted members are refinements, slot-aligned with the initial group.
    for slot in refiner.replaced_slots():
        member = refiner.final_members()[slot]
        assert member.depth >= 1
        assert member.payload[0] == "child-of"
    assert len(refiner.final_members()) == 4


def test_invalid_candidates_are_not_accepted():
    refiner = GroupRefiner([0.0] * 4, config=CGPRConfig(refinement_budget=8))
    run_to_completion(refiner, lambda node: (1.0, False))
    assert refiner.replaced_slots() == []
    assert refiner.stats().num_accepted == 0


def test_early_stop_ends_refinement_once_informative():
    config = CGPRConfig(refinement_budget=16, early_stop=True)
    refiner = GroupRefiner([0.0] * 4, config=config)
    calls = []

    def reward_fn(node):
        calls.append(node)
        return 1.0, True

    run_to_completion(refiner, reward_fn, per_round=1)
    assert len(calls) == 1
    assert refiner.remaining_budget == 15


def test_tree_bounds_limit_the_budget():
    # depth 1 and one child per node: only the G roots can be expanded once.
    config = CGPRConfig(refinement_budget=16, max_depth=1, branching_factor=1)
    refiner = GroupRefiner([0.0] * 3, config=config)
    calls = []
    run_to_completion(refiner, lambda node: (calls.append(node) or 0.0, True))
    assert len(calls) == 3
    assert all(node.depth == 0 for node in calls)


def test_refinement_goes_deep_when_children_improve():
    # Rewards improve with depth; best-first must follow the improving chain.
    config = CGPRConfig(refinement_budget=5, allocation="best", max_depth=5, branching_factor=4)
    refiner = GroupRefiner([0.0] * 2, config=config)
    run_to_completion(refiner, lambda node: (0.1 * (node.depth + 1), True), per_round=1)
    assert max(node.depth for node in refiner.tree.nodes) == 5


def test_ucb_raises_dispersion_more_than_worst_first_on_a_toy_problem():
    """Toy tree where refinements of better programs are more likely to pass.

    This mirrors the qualitative claim of Section 5.4 (UCB allocation yields the highest dispersion gain)
    and guards against regressions in the UCB selection rule.
    """

    def simulate(allocation, seed):
        rng = random.Random(seed)
        config = CGPRConfig(refinement_budget=16, allocation=allocation, seed=seed)
        refiner = GroupRefiner([0.0] * 8, config=config)

        def reward_fn(node):
            # Partial progress accumulates along a branch.
            p_progress = 0.3 + 0.5 * node.reward
            reward = min(1.0, node.reward + (0.3 if rng.random() < p_progress else 0.0))
            return reward, True

        run_to_completion(refiner, reward_fn, per_round=4)
        return refiner.stats().delta_v

    ucb = sum(simulate("ucb", seed) for seed in range(200)) / 200
    worst = sum(simulate("worst", seed) for seed in range(200)) / 200
    assert ucb > worst


def test_payload_and_valid_length_mismatch():
    with pytest.raises(ValueError):
        GroupRefiner([0.0, 0.0], payloads=[1])
    with pytest.raises(ValueError):
        GroupRefiner([0.0, 0.0], valids=[True])
