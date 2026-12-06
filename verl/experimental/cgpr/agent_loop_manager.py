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
"""verl integration of CGPR: an AgentLoopManager that turns uninformative rollout groups into informative ones.

Enable it with ``actor_rollout_ref.rollout.agent.agent_loop_manager_class=
verl.experimental.cgpr.agent_loop_manager.CGPRAgentLoopManager`` on the legacy trainer (``trainer.use_v1=False``),
whose ``RayPPOTrainer.fit`` receives a complete rollout batch from ``generate_sequences``.

For every training batch the manager generates the standard group of G = rollout.n trajectories per prompt (rewards
come from the agent reward loop) and then, depending on ``cgpr.mode``:

* ``cgpr``: builds a :class:`GroupRefiner` per group (active only for uninformative groups) and runs refinement
  rounds. Every active group proposes up to ``expansions_per_round`` nodes, the refinement prompts x + y_v + f_v of
  all groups are generated and scored in one ``generate_sequences`` call, and the results are fed back to the
  refiners (tree growth + incremental variance-gain acceptance). Accepted refinements are written into the slots
  they replace and re-attached to the ORIGINAL prompt x, so the GRPO update evaluates their likelihood under
  pi(. | x) as described in Section 6 of the paper (the trainer recomputes old log-probs; ``rollout_log_probs`` keep
  the behaviour policy log-probs).
* ``resample``: DAPO-style filter-and-resample baseline. Zero-variance groups are replaced by fresh, independently
  sampled groups for the same prompt until one is informative or ``resample_max_rounds`` is reached.
* ``grpo``: plain GRPO rollout.

Every mode logs the same zero-group metrics ("cgpr/*"), so the runs are directly comparable. Group size, prompt
layout and tensor shapes never change, so the rest of the GRPO pipeline is untouched.
"""

import logging
import os
import sys
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from omegaconf import DictConfig, OmegaConf

from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.experimental.cgpr.allocation import build_allocation_strategy
from verl.experimental.cgpr.config import CGPRConfig
from verl.experimental.cgpr.group import reward_dispersion
from verl.experimental.cgpr.prompt import build_refinement_messages
from verl.experimental.cgpr.refiner import GroupRefinementStats, GroupRefiner, is_saturated
from verl.protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto
from verl.utils.model import compute_position_id_with_mask
from verl.utils.ray_utils import auto_await

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Tensors aligned with the response part of the sequence: copied verbatim from the refinement output.
_RESPONSE_ALIGNED_KEYS = ("responses", "response_mask", "rm_scores", "rollout_log_probs")
# Tensors whose layout depends on the prompt and which CGPR does not re-align.
_UNSUPPORTED_KEYS = ("routed_experts", "teacher_logprobs", "teacher_ids")


@dataclass(frozen=True)
class TrajectoryRef:
    """Payload of a refinement tree node: where the trajectory lives and what the refinement prompt needs."""

    round_index: int  # -1 for the initial rollout, otherwise index of the refinement round
    row: int  # row inside the initial output or inside the round output
    code: str
    feedback: str


def group_rows_by_uid(uids: np.ndarray) -> list[list[int]]:
    """Row indices of every rollout group, in order of first appearance."""
    groups: OrderedDict[Any, list[int]] = OrderedDict()
    for row, uid in enumerate(uids):
        groups.setdefault(uid, []).append(row)
    return list(groups.values())


def response_token_count(data: DataProto) -> int:
    prompt_length = data.batch["prompts"].shape[1]
    return int(data.batch["attention_mask"][:, prompt_length:].sum().item())


class CGPRAgentLoopManager(AgentLoopManager):
    """AgentLoopManager with feedback-guided refinement of uninformative groups (training only).

    The CGPR hyperparameters are read from the top-level ``cgpr`` section of the trainer config
    (see ``verl/experimental/cgpr/config/cgpr_trainer.yaml``).
    """

    def __init__(self, config: DictConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        cgpr_config = config.get("cgpr", None)
        if isinstance(cgpr_config, DictConfig):
            cgpr_config = OmegaConf.to_container(cgpr_config, resolve=True)
        self._init_cgpr(CGPRConfig.from_dict(cgpr_config))

    def _init_cgpr(self, cgpr_config: CGPRConfig) -> None:
        self.cgpr_config = cgpr_config
        self.allocation_strategy = build_allocation_strategy(
            cgpr_config.allocation,
            exploration_c=cgpr_config.exploration_c,
            eps=cgpr_config.ucb_eps,
            seed=cgpr_config.seed,
        )
        # Running totals over the whole training run (cumulative curves in W&B).
        self.totals: dict[str, float] = defaultdict(float)

    async def _generate(self, batch: DataProto) -> DataProto:
        return await AgentLoopManager.generate_sequences(self, batch)

    async def _generate_padded(self, batch: DataProto) -> DataProto:
        """Generate a batch whose size is not necessarily divisible by the number of agent loop workers."""
        padded, pad_size = pad_dataproto_to_divisor(batch, len(self.agent_loop_workers))
        output = await self._generate(padded)
        return unpad_dataproto(output, pad_size)

    @auto_await
    async def generate_sequences(self, prompts: DataProto) -> DataProto:
        output = await self._generate(prompts)
        if prompts.meta_info.get("validate", False):
            return output
        return await self.process(prompts, output)

    async def process(self, prompts: DataProto, output: DataProto) -> DataProto:
        """Apply the configured mode to a training rollout in place and publish the zero-group metrics."""
        cfg = self.cgpr_config
        self._check_inputs(prompts, output)
        groups = group_rows_by_uid(prompts.non_tensor_batch["uid"])
        initial_tokens = response_token_count(output)
        output.non_tensor_batch["cgpr_refined"] = np.zeros(len(output), dtype=bool)
        output.non_tensor_batch["cgpr_depth"] = np.zeros(len(output), dtype=np.int64)

        if cfg.mode == "cgpr":
            stats, extra_outputs = await self._refine(prompts, output, groups)
        elif cfg.mode == "resample":
            stats, extra_outputs = await self._resample(prompts, output, groups)
        else:
            stats, extra_outputs = self._initial_stats(output, groups), []

        metrics = self._metrics(stats, extra_outputs, initial_tokens)
        self._publish(output, metrics, prompts.meta_info.get("global_steps"))
        return output

    # ------------------------------------------------------------------ modes

    def _initial_stats(self, output: DataProto, groups: list[list[int]]) -> list[GroupRefinementStats]:
        rewards = output.batch["rm_scores"].sum(dim=-1).tolist()
        stats = []
        for rows in groups:
            group_rewards = [rewards[row] for row in rows]
            variance = reward_dispersion(group_rewards)
            stats.append(
                GroupRefinementStats(
                    initial_variance=variance,
                    final_variance=variance,
                    num_candidates=0,
                    num_accepted=0,
                    num_replaced_slots=0,
                    refined=False,
                    saturated=is_saturated(group_rewards, self.cgpr_config.saturation_threshold),
                )
            )
        return stats

    async def _refine(
        self, prompts: DataProto, output: DataProto, groups: list[list[int]]
    ) -> tuple[list[GroupRefinementStats], list[DataProto]]:
        cfg = self.cgpr_config
        rewards = output.batch["rm_scores"].sum(dim=-1).tolist()
        codes = output.non_tensor_batch[cfg.code_key]
        feedbacks = output.non_tensor_batch[cfg.feedback_key]
        valids = output.non_tensor_batch.get(cfg.valid_key, np.ones(len(output), dtype=bool))

        refiners: list[tuple[list[int], GroupRefiner]] = []
        for rows in groups:
            refiner = GroupRefiner(
                rewards=[rewards[row] for row in rows],
                payloads=[TrajectoryRef(-1, row, str(codes[row]), str(feedbacks[row])) for row in rows],
                valids=[bool(valids[row]) for row in rows],
                config=cfg,
                strategy=self.allocation_strategy,
            )
            refiners.append((rows, refiner))

        round_outputs: list[DataProto] = []
        while True:
            requests = [
                (rows, refiner, node)
                for rows, refiner in refiners
                for node in refiner.propose(cfg.expansions_per_round)
            ]
            if not requests:
                break
            batch = self.build_refinement_batch(
                prompts,
                source_rows=[rows[0] for rows, _, _ in requests],
                parents=[node.payload for _, _, node in requests],
            )
            round_output = await self._generate_padded(batch)
            round_index = len(round_outputs)
            round_outputs.append(round_output)

            round_rewards = round_output.batch["rm_scores"].sum(dim=-1).tolist()
            round_codes = round_output.non_tensor_batch[cfg.code_key]
            round_feedbacks = round_output.non_tensor_batch[cfg.feedback_key]
            round_valids = round_output.non_tensor_batch.get(cfg.valid_key, np.ones(len(round_output), dtype=bool))
            for row, (_, refiner, node) in enumerate(requests):
                payload = TrajectoryRef(round_index, row, str(round_codes[row]), str(round_feedbacks[row]))
                refiner.integrate(node, round_rewards[row], payload=payload, valid=bool(round_valids[row]))

        self.apply_replacements(output, refiners, round_outputs)
        return [refiner.stats() for _, refiner in refiners], round_outputs

    async def _resample(
        self, prompts: DataProto, output: DataProto, groups: list[list[int]]
    ) -> tuple[list[GroupRefinementStats], list[DataProto]]:
        """DAPO-style dynamic sampling at a fixed batch size: regenerate zero-variance groups from scratch."""
        cfg = self.cgpr_config
        stats = self._initial_stats(output, groups)
        pending = {index: rows for index, rows in enumerate(groups) if stats[index].initial_variance < cfg.tau_group}
        for index in pending:
            stats[index].refined = True
        reward_keys = self._prepare_reward_keys(output)

        round_outputs: list[DataProto] = []
        for _ in range(cfg.resample_max_rounds):
            if not pending:
                break
            items = list(pending.items())
            source_rows = [row for _, rows in items for row in rows]
            batch = prompts.select_idxs(np.asarray(source_rows, dtype=np.int64))
            batch.non_tensor_batch.pop("priority", None)
            batch.meta_info = dict(prompts.meta_info)
            round_output = await self._generate_padded(batch)
            round_outputs.append(round_output)

            new_rewards = round_output.batch["rm_scores"].sum(dim=-1).tolist()
            offset = 0
            for index, rows in items:
                group_rewards = new_rewards[offset : offset + len(rows)]
                stats[index].num_candidates += len(rows)
                variance = reward_dispersion(group_rewards)
                if variance >= cfg.tau_group:
                    for slot, row in enumerate(rows):
                        self._copy_trajectory(output, row, round_output, offset + slot, reward_keys)
                        output.non_tensor_batch["cgpr_refined"][row] = True
                    stats[index].final_variance = variance
                    stats[index].num_accepted = 1
                    stats[index].num_replaced_slots = len(rows)
                    del pending[index]
                offset += len(rows)
        return stats, round_outputs

    # ------------------------------------------------------------------ batch surgery

    def build_refinement_batch(
        self, prompts: DataProto, source_rows: list[int], parents: list[TrajectoryRef]
    ) -> DataProto:
        """Rows of ``prompts`` with the chat prompt extended by the parent's program and feedback."""
        cfg = self.cgpr_config
        batch = prompts.select_idxs(np.asarray(source_rows, dtype=np.int64))
        # Priorities are assigned per generate_sequences call.
        batch.non_tensor_batch.pop("priority", None)
        raw_prompts = np.empty(len(source_rows), dtype=object)
        for i, (row, parent) in enumerate(zip(source_rows, parents, strict=True)):
            raw_prompts[i] = build_refinement_messages(
                prompts.non_tensor_batch["raw_prompt"][row],
                code=parent.code,
                feedback=parent.feedback,
                max_code_chars=cfg.max_code_chars,
                max_feedback_chars=cfg.max_feedback_chars,
            )
        batch.non_tensor_batch["raw_prompt"] = raw_prompts
        batch.meta_info = dict(prompts.meta_info)
        return batch

    @staticmethod
    def _prepare_reward_keys(output: DataProto) -> list[str]:
        reward_keys = [key for key in output.meta_info.get("reward_extra_keys", []) if key in output.non_tensor_batch]
        for key in reward_keys:
            # Fixed-width string arrays would silently truncate longer replacement values.
            output.non_tensor_batch[key] = output.non_tensor_batch[key].astype(object)
        return reward_keys

    def apply_replacements(
        self, output: DataProto, refiners: list[tuple[list[int], GroupRefiner]], round_outputs: list[DataProto]
    ) -> None:
        """Write accepted refinements into the slots they replaced, keeping the original prompts."""
        reward_keys = self._prepare_reward_keys(output)
        for rows, refiner in refiners:
            for slot, node in enumerate(refiner.final_members()):
                if node.is_root:
                    continue
                dest = rows[slot]
                ref: TrajectoryRef = node.payload
                self._copy_trajectory(output, dest, round_outputs[ref.round_index], ref.row, reward_keys)
                output.non_tensor_batch["cgpr_refined"][dest] = True
                output.non_tensor_batch["cgpr_depth"][dest] = node.depth

    @staticmethod
    def _copy_trajectory(output: DataProto, dest: int, source: DataProto, src: int, reward_keys: list[str]) -> None:
        target, origin = output.batch, source.batch
        if target["responses"].shape[1] != origin["responses"].shape[1]:
            raise ValueError("refinement and rollout outputs must share rollout.response_length")
        for key in _RESPONSE_ALIGNED_KEYS:
            if key in target.keys():
                if key not in origin.keys():
                    raise KeyError(f"refinement output is missing {key!r}")
                target[key][dest] = origin[key][src].to(target[key].dtype)

        prompt_length = target["prompts"].shape[1]
        source_prompt_length = origin["prompts"].shape[1]
        target["attention_mask"][dest, prompt_length:] = origin["attention_mask"][src, source_prompt_length:]
        target["input_ids"][dest, prompt_length:] = origin["responses"][src]
        target["position_ids"][dest] = compute_position_id_with_mask(target["attention_mask"][dest])

        for key in reward_keys:
            if key in source.non_tensor_batch:
                output.non_tensor_batch[key][dest] = source.non_tensor_batch[key][src]

    def _check_inputs(self, prompts: DataProto, output: DataProto) -> None:
        cfg = self.cgpr_config
        if "rm_scores" not in output.batch.keys():
            raise ValueError(
                "CGPR needs rewards computed inside the agent loop (rm_scores). "
                "Use a rule-based reward without a colocated reward model."
            )
        if "uid" not in prompts.non_tensor_batch:
            raise ValueError("CGPR needs 'uid' in the generation batch")
        if cfg.mode == "grpo":
            return
        if cfg.mode == "cgpr":
            if "raw_prompt" not in prompts.non_tensor_batch:
                raise ValueError("CGPR needs 'raw_prompt' in the generation batch")
            for key in (cfg.code_key, cfg.feedback_key):
                if key not in output.non_tensor_batch:
                    raise ValueError(
                        f"CGPR needs reward extra info {key!r}: the reward function must return it "
                        "(see verl.experimental.cgpr.reward.CodeExecutionReward)"
                    )
        if output.batch["position_ids"].dim() != 2:
            raise ValueError("CGPR supports text-only models with 1D position ids")
        unsupported = [key for key in _UNSUPPORTED_KEYS if key in output.batch.keys()]
        if unsupported:
            raise ValueError(f"CGPR does not support rollout outputs with {unsupported}")

    # ------------------------------------------------------------------ metrics

    def _metrics(
        self, stats: list[GroupRefinementStats], extra_outputs: list[DataProto], initial_tokens: int
    ) -> dict[str, float]:
        """Zero-group and rollout-cost metrics of one training step.

        A zero group has (near-)identical rewards, i.e. Var < tau_group, so its GRPO advantages vanish.
        ``*_initial`` describe the rollout before CGPR/resampling (what plain GRPO would train on); the metrics
        without suffix describe the groups that actually enter the GRPO update.
        """
        tau_group = self.cgpr_config.tau_group
        num_groups = len(stats)
        denominator = max(num_groups, 1)
        zero_initial = sum(s.initial_variance < tau_group for s in stats)
        zero_final = sum(s.final_variance < tau_group for s in stats)
        saturated = sum(s.saturated for s in stats)
        attempted = [s for s in stats if s.refined]
        extra_tokens = sum(response_token_count(output) for output in extra_outputs)
        total_tokens = initial_tokens + extra_tokens

        totals = self.totals
        totals["steps"] += 1
        totals["groups"] += num_groups
        totals["zero_groups_initial"] += zero_initial
        totals["zero_groups"] += zero_final
        totals["rollout_tokens"] += total_tokens

        return {
            "cgpr/num_groups": float(num_groups),
            "cgpr/zero_groups_initial": float(zero_initial),
            "cgpr/zero_groups_initial_frac": zero_initial / denominator,
            "cgpr/zero_groups": float(zero_final),
            "cgpr/zero_groups_frac": zero_final / denominator,
            "cgpr/zero_groups_all_failed_initial": float(zero_initial - saturated),
            "cgpr/zero_groups_all_solved_initial": float(saturated),
            "cgpr/recovered_groups": float(sum(s.final_variance >= tau_group for s in attempted)),
            "cgpr/attempted_groups": float(len(attempted)),
            "cgpr/candidates": float(sum(s.num_candidates for s in stats)),
            "cgpr/accepted": float(sum(s.num_accepted for s in stats)),
            "cgpr/replaced_trajectories": float(sum(s.num_replaced_slots for s in stats)),
            "cgpr/delta_v_mean": float(np.mean([s.delta_v for s in attempted])) if attempted else 0.0,
            "cgpr/rounds": float(len(extra_outputs)),
            "cgpr/rollout_tokens_initial": float(initial_tokens),
            "cgpr/rollout_tokens_extra": float(extra_tokens),
            "cgpr/rollout_token_ratio": total_tokens / max(initial_tokens, 1),
            "cgpr/rollout_tokens_per_informative_group": total_tokens / max(num_groups - zero_final, 1),
            "cgpr/cum_zero_groups_initial": totals["zero_groups_initial"],
            "cgpr/cum_zero_groups": totals["zero_groups"],
            "cgpr/cum_zero_groups_frac": totals["zero_groups"] / max(totals["groups"], 1),
            "cgpr/cum_rollout_tokens": totals["rollout_tokens"],
        }

    def _publish(self, output: DataProto, metrics: dict[str, float], step: Optional[int]) -> None:
        """Send metrics to the active W&B run, or to the trainer timing dict when W&B is not used.

        The trainer process owns the W&B run (``verl.utils.tracking.Tracking``), and this manager lives in the same
        process. ``commit=False`` attaches the metrics to the row that the trainer commits for the same step.
        """
        if self.cgpr_config.log_to_wandb and step is not None:
            wandb = sys.modules.get("wandb")
            if wandb is not None and getattr(wandb, "run", None) is not None:
                wandb.log(metrics, step=int(step), commit=False)
                return
        output.meta_info.setdefault("timing", {}).update(metrics)
