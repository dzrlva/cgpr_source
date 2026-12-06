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

import numpy as np
import pytest

from verl.experimental.cgpr.group import GroupBuilder, reward_dispersion
from verl.experimental.cgpr.tree import RefinementNode


def nodes(rewards, start_id=0, valid=True):
    return [RefinementNode(node_id=start_id + i, reward=r, depth=0, valid=valid) for i, r in enumerate(rewards)]


def candidate(reward, valid=True):
    return RefinementNode(node_id=100, reward=reward, depth=1, valid=valid)


@pytest.mark.parametrize("rewards", [[0.0, 0.0, 0.0], [0.1, 0.5, 0.9, 0.2], [1.0, 0.0]])
def test_reward_dispersion_is_population_variance(rewards):
    assert reward_dispersion(rewards) == pytest.approx(np.var(rewards))


@pytest.mark.parametrize("rewards", [[], [0.7]])
def test_reward_dispersion_of_tiny_groups_is_zero(rewards):
    assert reward_dispersion(rewards) == 0.0


def test_anchor_is_first_highest_reward():
    group = GroupBuilder(nodes([0.2, 0.6, 0.6, 0.1]), tau_var=1e-3)
    assert group.anchor_slot == 1
    assert group.anchor.reward == 0.6


def test_dispersion_gain_matches_definition():
    group = GroupBuilder(nodes([0.0, 0.0, 0.0, 0.0]), tau_var=1e-3)
    gain = group.dispersion_gain(1.0, slot=2)
    assert gain == pytest.approx(np.var([0.0, 0.0, 1.0, 0.0]))
    # The evaluation does not mutate the group.
    assert group.rewards == [0.0, 0.0, 0.0, 0.0]


def test_anchor_can_not_be_evaluated_for_replacement():
    group = GroupBuilder(nodes([0.0, 0.0]), tau_var=1e-3)
    with pytest.raises(ValueError):
        group.dispersion_gain(1.0, slot=group.anchor_slot)


def test_accepts_candidate_that_creates_contrast():
    group = GroupBuilder(nodes([0.0, 0.0, 0.0, 0.0]), tau_var=1e-3)
    new = candidate(0.9)

    slot = group.try_accept(new)

    # All non-anchor slots give the same gain; the lowest one wins.
    assert slot == 1
    assert group.members[1] is new
    assert group.anchor_slot == 0 and group.members[0].node_id == 0
    assert group.variance() > 0
    assert len(group) == 4


def test_replaces_the_slot_with_the_largest_gain():
    group = GroupBuilder(nodes([1.0, 0.0, 0.5, 0.0]), tau_var=1e-3)
    # Replacing the middle value 0.5 by 0.0 pushes rewards to the extremes.
    slot = group.try_accept(candidate(0.0))
    assert slot == 2
    assert group.rewards == [1.0, 0.0, 0.0, 0.0]


def test_rejects_gain_below_threshold():
    group = GroupBuilder(nodes([0.0, 0.0, 0.0, 0.0]), tau_var=1e-3)
    assert group.try_accept(candidate(0.01)) is None
    assert group.rewards == [0.0, 0.0, 0.0, 0.0]


def test_rejects_invalid_candidates_only_when_required():
    strict = GroupBuilder(nodes([0.0, 0.0, 0.0]), tau_var=1e-3, require_valid=True)
    lenient = GroupBuilder(nodes([0.0, 0.0, 0.0]), tau_var=1e-3, require_valid=False)

    assert strict.try_accept(candidate(0.9, valid=False)) is None
    assert lenient.try_accept(candidate(0.9, valid=False)) == 1


def test_anchor_is_never_replaced():
    group = GroupBuilder(nodes([0.1, 0.1, 0.1, 0.1]), tau_var=0.0)
    anchor = group.anchor
    for i in range(20):
        group.try_accept(RefinementNode(node_id=10 + i, reward=float(i % 2), depth=1))
    assert group.anchor is anchor
    assert group.members[group.anchor_slot] is anchor


def test_group_of_one_never_accepts():
    group = GroupBuilder(nodes([0.0]), tau_var=0.0)
    assert group.best_slot(1.0) is None
    assert group.try_accept(candidate(1.0)) is None


def test_empty_group_is_rejected():
    with pytest.raises(ValueError):
        GroupBuilder([], tau_var=1e-3)
