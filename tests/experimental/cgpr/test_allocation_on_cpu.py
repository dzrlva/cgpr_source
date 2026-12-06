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

import math

import pytest

from verl.experimental.cgpr.allocation import (
    BestFirstAllocation,
    RandomAllocation,
    UCBAllocation,
    WorstFirstAllocation,
    build_allocation_strategy,
)
from verl.experimental.cgpr.tree import RefinementNode


def make_nodes(rewards, expansions=None):
    expansions = expansions or [0] * len(rewards)
    return [
        RefinementNode(node_id=i, reward=r, depth=0, num_expansions=n)
        for i, (r, n) in enumerate(zip(rewards, expansions, strict=True))
    ]


def test_ucb_score_matches_formula():
    strategy = UCBAllocation(exploration_c=2.0, eps=1e-6)
    node = RefinementNode(node_id=0, reward=0.3, depth=0, num_expansions=3)

    expected = 0.3 + 2.0 * math.sqrt(math.log(10 + 1) / (3 + 1e-6))
    assert strategy.score(node, total_expansions=10) == pytest.approx(expected)


def test_ucb_first_step_is_greedy_with_deterministic_ties():
    # log(N + 1) = 0 at N = 0, so the bonus vanishes and the highest reward wins; ties go to the lowest id.
    strategy = UCBAllocation()
    nodes = make_nodes([0.2, 0.7, 0.7])
    assert strategy.select(nodes, total_expansions=0) is nodes[1]


def test_ucb_prefers_unexplored_nodes():
    strategy = UCBAllocation(exploration_c=2.0)
    nodes = make_nodes([0.9, 0.1], expansions=[3, 0])
    assert strategy.select(nodes, total_expansions=3) is nodes[1]


def test_ucb_balances_reward_and_visits():
    strategy = UCBAllocation(exploration_c=0.1)
    nodes = make_nodes([0.9, 0.1], expansions=[1, 1])
    # Same visit count: the exploitation term decides.
    assert strategy.select(nodes, total_expansions=2) is nodes[0]


def test_ucb_without_exploration_is_greedy():
    strategy = UCBAllocation(exploration_c=0.0)
    nodes = make_nodes([0.4, 0.6, 0.5], expansions=[0, 4, 0])
    assert strategy.select(nodes, total_expansions=4) is nodes[1]


@pytest.mark.parametrize("kwargs", [{"exploration_c": -1.0}, {"eps": 0.0}])
def test_ucb_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        UCBAllocation(**kwargs)


def test_random_is_reproducible_and_stays_in_candidates():
    nodes = make_nodes([0.0] * 5)
    strategy_a, strategy_b = RandomAllocation(seed=7), RandomAllocation(seed=7)
    picks_a = [strategy_a.select(nodes, i).node_id for i in range(20)]
    picks_b = [strategy_b.select(nodes, i).node_id for i in range(20)]

    assert picks_a == picks_b
    assert set(picks_a) <= {0, 1, 2, 3, 4}
    assert len(set(picks_a)) > 1


def test_best_first_picks_highest_reward_and_least_expanded_among_ties():
    nodes = make_nodes([0.5, 0.8, 0.8], expansions=[0, 2, 1])
    assert BestFirstAllocation().select(nodes, 3) is nodes[2]


def test_worst_first_picks_lowest_reward_and_least_expanded_among_ties():
    nodes = make_nodes([0.1, 0.1, 0.9], expansions=[2, 1, 0])
    assert WorstFirstAllocation().select(nodes, 3) is nodes[1]


@pytest.mark.parametrize(
    "strategy", [UCBAllocation(), RandomAllocation(seed=0), BestFirstAllocation(), WorstFirstAllocation()]
)
def test_empty_candidates_raise(strategy):
    with pytest.raises(ValueError):
        strategy.select([], 0)


@pytest.mark.parametrize(
    "name,cls",
    [
        ("ucb", UCBAllocation),
        ("random", RandomAllocation),
        ("best", BestFirstAllocation),
        ("worst", WorstFirstAllocation),
    ],
)
def test_factory(name, cls):
    assert isinstance(build_allocation_strategy(name, exploration_c=1.0, eps=1e-6, seed=0), cls)


def test_factory_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_allocation_strategy("thompson")
