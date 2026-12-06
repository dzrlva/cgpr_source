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
"""Confidence-Guided Policy Refinement (CGPR).

The verl integration lives in :mod:`verl.experimental.cgpr.agent_loop_manager`; it is not imported here so that
the algorithmic core (tree, allocation, group construction, reward) stays importable without Ray.
"""

from verl.experimental.cgpr.allocation import (
    AllocationStrategy,
    BestFirstAllocation,
    RandomAllocation,
    UCBAllocation,
    WorstFirstAllocation,
    build_allocation_strategy,
)
from verl.experimental.cgpr.config import CGPRConfig
from verl.experimental.cgpr.group import GroupBuilder, reward_dispersion
from verl.experimental.cgpr.refiner import GroupRefinementStats, GroupRefiner
from verl.experimental.cgpr.tree import RefinementNode, RefinementTree

__all__ = [
    "AllocationStrategy",
    "BestFirstAllocation",
    "CGPRConfig",
    "GroupBuilder",
    "GroupRefinementStats",
    "GroupRefiner",
    "RandomAllocation",
    "RefinementNode",
    "RefinementTree",
    "UCBAllocation",
    "WorstFirstAllocation",
    "build_allocation_strategy",
    "reward_dispersion",
]
