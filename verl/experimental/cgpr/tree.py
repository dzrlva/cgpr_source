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
"""Bounded refinement tree (Section 4.1 of the CGPR paper)."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(eq=False)
class RefinementNode:
    """A trajectory v = (y_v, f_v, R_v) in the refinement tree.

    The program y_v and feedback f_v live in ``payload``, which is opaque to the tree.

    Attributes:
        node_id: Unique id inside the tree, assigned in creation order (used for deterministic tie-breaking).
        reward: Scalar reward R_v.
        depth: 0 for trajectories of the initial rollout group, parent depth + 1 otherwise.
        parent: Parent node, None for roots.
        payload: Caller data attached to the node.
        valid: Whether the program passed the basic syntax/harness checks.
        num_expansions: N_v, number of expansions requested from this node (pending and finished).
        children: Finished refinements of this node.
    """

    node_id: int
    reward: float
    depth: int
    parent: Optional["RefinementNode"] = None
    payload: Any = None
    valid: bool = True
    num_expansions: int = 0
    children: list["RefinementNode"] = field(default_factory=list)

    @property
    def is_root(self) -> bool:
        return self.parent is None


class RefinementTree:
    """A forest of refinement trees, one root per trajectory of the initial group.

    Bounded by ``max_depth`` (nodes at this depth are leaves) and ``branching_factor``
    (maximum number of expansions per node).
    """

    def __init__(self, max_depth: int, branching_factor: int):
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if branching_factor < 1:
            raise ValueError(f"branching_factor must be >= 1, got {branching_factor}")
        self.max_depth = max_depth
        self.branching_factor = branching_factor
        self.nodes: list[RefinementNode] = []
        self.roots: list[RefinementNode] = []
        # N in Eq. (5): number of refinement steps requested so far.
        self.total_expansions = 0

    def __len__(self) -> int:
        return len(self.nodes)

    def add_root(self, reward: float, payload: Any = None, valid: bool = True) -> RefinementNode:
        node = RefinementNode(node_id=len(self.nodes), reward=float(reward), depth=0, payload=payload, valid=valid)
        self.nodes.append(node)
        self.roots.append(node)
        return node

    def can_expand(self, node: RefinementNode) -> bool:
        return node.depth < self.max_depth and node.num_expansions < self.branching_factor

    def expandable_nodes(self) -> list[RefinementNode]:
        return [node for node in self.nodes if self.can_expand(node)]

    def mark_expansion(self, node: RefinementNode) -> None:
        """Register a requested expansion of ``node``; its child arrives later via :meth:`add_child`."""
        if not self.can_expand(node):
            raise ValueError(f"node {node.node_id} cannot be expanded")
        node.num_expansions += 1
        self.total_expansions += 1

    def add_child(
        self, parent: RefinementNode, reward: float, payload: Any = None, valid: bool = True
    ) -> RefinementNode:
        if len(parent.children) >= parent.num_expansions:
            raise ValueError(f"node {parent.node_id} has no pending expansion; call mark_expansion first")
        child = RefinementNode(
            node_id=len(self.nodes),
            reward=float(reward),
            depth=parent.depth + 1,
            parent=parent,
            payload=payload,
            valid=valid,
        )
        parent.children.append(child)
        self.nodes.append(child)
        return child
