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
"""Per-group CGPR refinement: refinement tree + budget allocation + incremental group construction.

The class is framework-agnostic: it never calls the policy. The caller asks for nodes to expand with
:meth:`GroupRefiner.propose`, generates and scores one refinement per node (conditioned on the node's program and
feedback), and reports the results back with :meth:`GroupRefiner.integrate`. This lets the verl integration batch
the expansions of all groups into a single generation call per round.
"""

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from verl.experimental.cgpr.allocation import AllocationStrategy, build_allocation_strategy
from verl.experimental.cgpr.config import CGPRConfig
from verl.experimental.cgpr.group import GroupBuilder, reward_dispersion
from verl.experimental.cgpr.tree import RefinementNode, RefinementTree


@dataclass
class GroupRefinementStats:
    initial_variance: float
    final_variance: float
    num_candidates: int
    num_accepted: int
    num_replaced_slots: int
    refined: bool
    saturated: bool

    @property
    def delta_v(self) -> float:
        return self.final_variance - self.initial_variance


def is_uninformative(rewards: Sequence[float], tau_group: float) -> bool:
    return reward_dispersion(rewards) < tau_group


def is_saturated(rewards: Sequence[float], saturation_threshold: float) -> bool:
    return len(rewards) > 0 and all(r >= saturation_threshold for r in rewards)


class GroupRefiner:
    """Refines one rollout group until its refinement budget is spent.

    Args:
        rewards: Rewards of the initial group G_0.
        payloads: Caller data per trajectory (program, feedback, row index, ...).
        valids: Validity flags per trajectory, all True if omitted.
        config: CGPR hyperparameters.
        strategy: Allocation strategy; built from ``config`` if omitted.
    """

    def __init__(
        self,
        rewards: Sequence[float],
        payloads: Optional[Sequence[Any]] = None,
        valids: Optional[Sequence[bool]] = None,
        config: Optional[CGPRConfig] = None,
        strategy: Optional[AllocationStrategy] = None,
    ):
        self.config = config or CGPRConfig()
        n = len(rewards)
        payloads = list(payloads) if payloads is not None else [None] * n
        valids = list(valids) if valids is not None else [True] * n
        if len(payloads) != n or len(valids) != n:
            raise ValueError("rewards, payloads and valids must have the same length")

        self.strategy = strategy or build_allocation_strategy(
            self.config.allocation, self.config.exploration_c, self.config.ucb_eps, self.config.seed
        )
        self.tree = RefinementTree(self.config.max_depth, self.config.branching_factor)
        for reward, payload, valid in zip(rewards, payloads, valids, strict=True):
            self.tree.add_root(reward, payload=payload, valid=bool(valid))
        self.group = GroupBuilder(self.tree.roots, self.config.tau_var, self.config.require_valid)

        self.initial_variance = self.group.variance()
        self.saturated = is_saturated(rewards, self.config.saturation_threshold)
        self.needs_refinement = (
            self.config.mode == "cgpr" and self.initial_variance < self.config.tau_group and not self.saturated
        )
        self.remaining_budget = self.config.refinement_budget if self.needs_refinement else 0
        self.num_candidates = 0
        self.num_accepted = 0

    @property
    def active(self) -> bool:
        if self.remaining_budget <= 0:
            return False
        if self.config.early_stop and self.group.variance() >= self.config.tau_group:
            return False
        return any(self.tree.can_expand(node) for node in self.tree.nodes)

    def propose(self, max_requests: int) -> list[RefinementNode]:
        """Select up to ``max_requests`` nodes to expand and charge them to the budget.

        A node may be returned several times while it stays below the branching factor; every returned entry
        must be answered by exactly one :meth:`integrate` call.
        """
        requests: list[RefinementNode] = []
        while len(requests) < max_requests and self.active:
            candidates = self.tree.expandable_nodes()
            node = self.strategy.select(candidates, self.tree.total_expansions)
            self.tree.mark_expansion(node)
            self.remaining_budget -= 1
            requests.append(node)
        return requests

    def integrate(
        self, parent: RefinementNode, reward: float, payload: Any = None, valid: bool = True
    ) -> tuple[RefinementNode, Optional[int]]:
        """Add a finished refinement of ``parent`` to the tree and try it as a group member.

        Returns:
            The new node and the replaced group slot (None if the candidate stays only in the tree).
        """
        child = self.tree.add_child(parent, reward, payload=payload, valid=bool(valid))
        self.num_candidates += 1
        slot = self.group.try_accept(child)
        if slot is not None:
            self.num_accepted += 1
        return child, slot

    def final_members(self) -> list[RefinementNode]:
        """The G trajectories passed to the GRPO update, slot-aligned with the initial group."""
        return list(self.group.members)

    def replaced_slots(self) -> list[int]:
        return [slot for slot, member in enumerate(self.group.members) if not member.is_root]

    def stats(self) -> GroupRefinementStats:
        return GroupRefinementStats(
            initial_variance=self.initial_variance,
            final_variance=self.group.variance(),
            num_candidates=self.num_candidates,
            num_accepted=self.num_accepted,
            num_replaced_slots=len(self.replaced_slots()),
            refined=self.needs_refinement,
            saturated=self.saturated,
        )
