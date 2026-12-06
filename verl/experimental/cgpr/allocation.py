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
"""Refinement budget allocation strategies.

UCB (Eq. 5 of the paper) is the CGPR default; Random, Best-N and Worst-N are the ablations of Section 5.4.
All strategies break ties deterministically by the lowest ``node_id``.
"""

import math
import random
from abc import ABC, abstractmethod
from typing import Optional, Sequence

from verl.experimental.cgpr.tree import RefinementNode


class AllocationStrategy(ABC):
    """Chooses which expandable node receives the next unit of refinement budget."""

    @abstractmethod
    def select(self, candidates: Sequence[RefinementNode], total_expansions: int) -> RefinementNode:
        """Pick one node from ``candidates``.

        Args:
            candidates: Expandable nodes, non-empty.
            total_expansions: N, number of refinement steps executed so far in this tree.
        """


def _check_candidates(candidates: Sequence[RefinementNode]) -> None:
    if not candidates:
        raise ValueError("candidates must be non-empty")


class UCBAllocation(AllocationStrategy):
    """UCB(v) = R_v + C * sqrt(log(N + 1) / (N_v + eps))."""

    def __init__(self, exploration_c: float = 2.0, eps: float = 1e-6):
        if exploration_c < 0:
            raise ValueError(f"exploration_c must be non-negative, got {exploration_c}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.exploration_c = exploration_c
        self.eps = eps

    def score(self, node: RefinementNode, total_expansions: int) -> float:
        bonus = math.sqrt(math.log(total_expansions + 1) / (node.num_expansions + self.eps))
        return node.reward + self.exploration_c * bonus

    def select(self, candidates: Sequence[RefinementNode], total_expansions: int) -> RefinementNode:
        _check_candidates(candidates)
        return max(candidates, key=lambda node: (self.score(node, total_expansions), -node.node_id))


class RandomAllocation(AllocationStrategy):
    """Uniform node selection."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def select(self, candidates: Sequence[RefinementNode], total_expansions: int) -> RefinementNode:
        _check_candidates(candidates)
        return candidates[self.rng.randrange(len(candidates))]


class BestFirstAllocation(AllocationStrategy):
    """Best-N: always expand the node with the highest reward (less expanded nodes first among ties)."""

    def select(self, candidates: Sequence[RefinementNode], total_expansions: int) -> RefinementNode:
        _check_candidates(candidates)
        return max(candidates, key=lambda node: (node.reward, -node.num_expansions, -node.node_id))


class WorstFirstAllocation(AllocationStrategy):
    """Worst-N: always expand the node with the lowest reward (less expanded nodes first among ties)."""

    def select(self, candidates: Sequence[RefinementNode], total_expansions: int) -> RefinementNode:
        _check_candidates(candidates)
        return min(candidates, key=lambda node: (node.reward, node.num_expansions, node.node_id))


def build_allocation_strategy(
    name: str, exploration_c: float = 2.0, eps: float = 1e-6, seed: Optional[int] = None
) -> AllocationStrategy:
    if name == "ucb":
        return UCBAllocation(exploration_c=exploration_c, eps=eps)
    if name == "random":
        return RandomAllocation(seed=seed)
    if name == "best":
        return BestFirstAllocation()
    if name == "worst":
        return WorstFirstAllocation()
    raise ValueError(f"Unknown allocation strategy {name!r}")
