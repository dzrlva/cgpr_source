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

import pytest

from verl.experimental.cgpr.tree import RefinementTree


def test_roots_get_sequential_ids_and_depth_zero():
    tree = RefinementTree(max_depth=3, branching_factor=2)
    roots = [tree.add_root(r, payload=i) for i, r in enumerate([0.0, 0.5, 1.0])]

    assert [node.node_id for node in roots] == [0, 1, 2]
    assert all(node.depth == 0 and node.is_root for node in roots)
    assert tree.roots == roots
    assert len(tree) == 3
    assert roots[1].payload == 1


def test_child_requires_pending_expansion():
    tree = RefinementTree(max_depth=3, branching_factor=2)
    root = tree.add_root(0.0)

    with pytest.raises(ValueError):
        tree.add_child(root, 1.0)

    tree.mark_expansion(root)
    child = tree.add_child(root, 1.0, payload="fix", valid=False)

    assert child.parent is root
    assert child.depth == 1
    assert child.node_id == 1
    assert root.children == [child]
    assert child.payload == "fix" and child.valid is False
    assert not child.is_root
    # The single pending expansion is consumed.
    with pytest.raises(ValueError):
        tree.add_child(root, 0.5)


def test_branching_factor_bounds_expansions():
    tree = RefinementTree(max_depth=5, branching_factor=2)
    root = tree.add_root(0.0)

    tree.mark_expansion(root)
    tree.mark_expansion(root)

    assert not tree.can_expand(root)
    assert root not in tree.expandable_nodes()
    with pytest.raises(ValueError):
        tree.mark_expansion(root)
    assert tree.total_expansions == 2


def test_max_depth_makes_leaves():
    tree = RefinementTree(max_depth=2, branching_factor=4)
    node = tree.add_root(0.0)
    for expected_depth in (1, 2):
        tree.mark_expansion(node)
        node = tree.add_child(node, 0.0)
        assert node.depth == expected_depth

    assert not tree.can_expand(node)
    assert node not in tree.expandable_nodes()
    assert [n.depth for n in tree.expandable_nodes()] == [0, 1]


@pytest.mark.parametrize("max_depth,branching_factor", [(0, 2), (2, 0)])
def test_invalid_bounds(max_depth, branching_factor):
    with pytest.raises(ValueError):
        RefinementTree(max_depth=max_depth, branching_factor=branching_factor)
