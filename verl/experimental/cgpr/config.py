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
"""Configuration of Confidence-Guided Policy Refinement (CGPR)."""

from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional

ALLOCATION_STRATEGIES = ("ucb", "random", "best", "worst")
# cgpr: feedback-guided refinement (the method); grpo: no extra rollouts (baseline, only metrics are collected);
# resample: DAPO-style filter-and-resample of zero-variance groups with fresh independent groups.
MODES = ("cgpr", "grpo", "resample")


@dataclass
class CGPRConfig:
    """Hyperparameters of the refinement tree (defaults follow Table 4 of the paper).

    Attributes:
        mode: "cgpr", "grpo" or "resample" (see MODES). All modes log the same zero-group metrics, so runs are
            directly comparable (Figure 2 of the paper).
        refinement_budget: B_ref, number of refinement candidates generated per uninformative group.
        max_depth: Maximum depth of a refinement tree (roots have depth 0).
        branching_factor: Maximum number of children per expanded node.
        tau_group: A group with reward variance below this threshold is uninformative.
        tau_var: Minimal variance gain required to accept a candidate into the group.
        exploration_c: Exploration constant C of the UCB rule.
        ucb_eps: Numerical stabilizer in the UCB denominator.
        allocation: Budget allocation strategy: "ucb" (paper), "random", "best" or "worst" (ablations).
        expansions_per_round: Number of nodes selected per group before the policy is queried. Expansions of
            all groups in a round are batched into one generation call, so this trades GPU utilization against
            the sequential nature of UCB. Selection inside a round counts pending expansions, so UCB still
            spreads the requests over different nodes.
        saturation_threshold: If every initial reward is >= this value the group is skipped (already solved).
        early_stop: Stop refining a group as soon as its variance reaches tau_group. The paper spends the whole
            budget, so this is off by default.
        require_valid: Only accept candidates whose program passed the basic syntax/harness checks.
        code_key / feedback_key / valid_key: Keys of the reward extra info holding the extracted program, the
            execution feedback and the validity flag.
        max_code_chars / max_feedback_chars: Truncation limits used when building refinement prompts.
        seed: Seed for the random allocation strategy.
        resample_max_rounds: mode="resample" only: maximal number of fresh groups drawn for a zero-variance group
            (DAPO caps the number of regenerated batches in the same way).
        log_to_wandb: Log the metrics directly to the active W&B run under "cgpr/*". If no W&B run is active they
            go to the trainer timing dict instead (logged as "timing_s/cgpr/*" by every backend).
    """

    mode: str = "cgpr"
    refinement_budget: int = 16
    max_depth: int = 5
    branching_factor: int = 4
    tau_group: float = 1e-4
    tau_var: float = 1e-3
    exploration_c: float = 2.0
    ucb_eps: float = 1e-6
    allocation: str = "ucb"
    expansions_per_round: int = 4
    saturation_threshold: float = 0.999
    early_stop: bool = False
    require_valid: bool = True
    code_key: str = "code"
    feedback_key: str = "feedback"
    valid_key: str = "valid"
    max_code_chars: int = 6000
    max_feedback_chars: int = 2000
    seed: int = 0
    resample_max_rounds: int = 10
    log_to_wandb: bool = True

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.resample_max_rounds < 0:
            raise ValueError(f"resample_max_rounds must be >= 0, got {self.resample_max_rounds}")
        if self.refinement_budget < 0:
            raise ValueError(f"refinement_budget must be >= 0, got {self.refinement_budget}")
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if self.branching_factor < 1:
            raise ValueError(f"branching_factor must be >= 1, got {self.branching_factor}")
        if self.expansions_per_round < 1:
            raise ValueError(f"expansions_per_round must be >= 1, got {self.expansions_per_round}")
        if self.tau_group < 0 or self.tau_var < 0:
            raise ValueError("tau_group and tau_var must be non-negative")
        if self.allocation not in ALLOCATION_STRATEGIES:
            raise ValueError(f"allocation must be one of {ALLOCATION_STRATEGIES}, got {self.allocation!r}")

    @classmethod
    def from_dict(cls, values: Optional[Mapping[str, Any]]) -> "CGPRConfig":
        values = dict(values or {})
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown CGPR config keys: {sorted(unknown)}")
        return cls(**values)
