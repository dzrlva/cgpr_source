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
"""Incremental construction of a fixed-size training group (Section 4.2 of the CGPR paper)."""

from typing import Optional, Sequence

from verl.experimental.cgpr.tree import RefinementNode


def reward_dispersion(rewards: Sequence[float]) -> float:
    """V(G): population variance of the group rewards."""
    n = len(rewards)
    if n < 2:
        return 0.0
    mean = sum(rewards) / n
    return sum((r - mean) ** 2 for r in rewards) / n


class GroupBuilder:
    """Keeps G training trajectories around a fixed highest-reward anchor.

    A candidate is evaluated as a one-for-one replacement of every non-anchor member and is accepted into the
    slot with the largest dispersion gain, only if that gain is at least ``tau_var`` (Eqs. 6-7).
    """

    def __init__(self, members: Sequence[RefinementNode], tau_var: float, require_valid: bool = True):
        if not members:
            raise ValueError("members must be non-empty")
        self.members: list[RefinementNode] = list(members)
        self.tau_var = tau_var
        self.require_valid = require_valid
        # argmax with deterministic tie-breaking: the first member with the highest reward.
        self.anchor_slot = max(range(len(self.members)), key=lambda i: (self.members[i].reward, -i))

    def __len__(self) -> int:
        return len(self.members)

    @property
    def anchor(self) -> RefinementNode:
        return self.members[self.anchor_slot]

    @property
    def rewards(self) -> list[float]:
        return [member.reward for member in self.members]

    def variance(self) -> float:
        return reward_dispersion(self.rewards)

    def dispersion_gain(self, candidate_reward: float, slot: int) -> float:
        """Delta V(rho', rho_slot) = V(Replace(G, rho_slot, rho')) - V(G)."""
        if slot == self.anchor_slot:
            raise ValueError("the anchor can not be replaced")
        rewards = self.rewards
        before = reward_dispersion(rewards)
        rewards[slot] = candidate_reward
        return reward_dispersion(rewards) - before

    def best_slot(self, candidate_reward: float) -> Optional[tuple[int, float]]:
        """Non-anchor slot with the largest gain (lowest slot among ties), or None for a group of size 1."""
        best = None
        for slot in range(len(self.members)):
            if slot == self.anchor_slot:
                continue
            gain = self.dispersion_gain(candidate_reward, slot)
            if best is None or gain > best[1]:
                best = (slot, gain)
        return best

    def try_accept(self, candidate: RefinementNode) -> Optional[int]:
        """Replace a non-anchor member by ``candidate`` if it raises the dispersion by at least tau_var.

        Returns:
            The replaced slot, or None if the candidate was rejected.
        """
        if self.require_valid and not candidate.valid:
            return None
        best = self.best_slot(candidate.reward)
        if best is None:
            return None
        slot, gain = best
        if gain < self.tau_var:
            return None
        self.members[slot] = candidate
        return slot
