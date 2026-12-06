# CGPR: Confidence-Guided Policy Refinement

GRPO with feedback-guided refinement of uninformative rollout groups. If every trajectory in a group gets the same reward, the group's trajectories become the roots of a bounded refinement tree. The policy repairs programs conditioned on their execution feedback, a UCB rule allocates the refinement budget, and a candidate replaces a non-anchor trajectory only if it increases the reward variance of the group. Refinement runs only during training.

## Code

| Component | Location |
|---|---|
| Reward `R = 0.1 r_exec + 0.8 r_test + 0.1 r_static` with feedback | `verl/experimental/cgpr/reward.py` (`CodeExecutionReward`), entry point `custom_reward.py` |
| Refinement tree | `verl/experimental/cgpr/tree.py` |
| UCB / Random / Best-N / Worst-N allocation | `verl/experimental/cgpr/allocation.py` |
| Anchor + variance-gain group construction | `verl/experimental/cgpr/group.py` |
| Per-group refinement loop | `verl/experimental/cgpr/refiner.py` |
| verl integration (rollout) | `verl/experimental/cgpr/agent_loop_manager.py` (`CGPRAgentLoopManager`) |
| Hydra config | `verl/experimental/cgpr/config/cgpr_trainer.yaml` |
| Tests | `tests/experimental/cgpr/` |

`CGPRAgentLoopManager` replaces the rollout manager of the legacy `RayPPOTrainer`, so CGPR runs with `trainer.use_v1=False`; the config sets this. Accepted refinements are re-attached to the original prompt, so the GRPO update and the group size stay unchanged.

## Run

```bash
pip install -e ".[vllm]" mypy ruff            # or the uv environment of the repo
pytest tests/experimental/cgpr -q              # CPU-only tests
python3 examples/data_preprocess/cgpr_code.py --local_save_dir ~/data/cgpr

wandb login                                    # once; runs go to the W&B project "cgpr_code"

# CGPR (paper configuration)
bash examples/cgpr_trainer/run_qwen2_5_coder_7b_fsdp.sh
# Baselines on the same pipeline
METHOD=grpo bash examples/cgpr_trainer/run_qwen2_5_coder_7b_fsdp.sh
METHOD=resample bash examples/cgpr_trainer/run_qwen2_5_coder_7b_fsdp.sh      # DAPO-style filter-and-resample
# Allocation ablation (Section 5.4)
ALLOCATION=random bash examples/cgpr_trainer/run_qwen2_5_coder_7b_fsdp.sh
```

## Ablations

```bash
# Figure 2: zero groups and rollout cost, GRPO vs resample vs CGPR, 3 seeds (sequential runs)
python3 examples/cgpr_trainer/ablations.py launch --suite zero_groups --seeds 42 123 456
# Figure 3: UCB / Random / Best-N / Worst-N on 4 backbones, 500 steps each
python3 examples/cgpr_trainer/ablations.py launch --suite allocation --steps 500
# Figures and tables from W&B (pip install wandb pandas matplotlib)
python3 examples/cgpr_trainer/ablations.py report --project cgpr_code --entity <entity> --out ablations/
```

`report` writes these files to `ablations/`:

- `fig2_zero_groups.png`: count and fraction of zero groups, plus tokens per informative group normalized to GRPO.
- `zero_groups_summary.csv`: mean fractions, seconds per step and projected days per run.
- `fig3_allocation.png` and `allocation_delta_v.csv`.

Use `--dry-run` to only print the commands.

Evaluation of a merged checkpoint:

```bash
python3 -m verl.model_merger merge --backend fsdp \
    --local_dir checkpoints/cgpr_code/<exp>/global_step_8000/actor --target_dir ~/ckpt/cgpr_hf
MODE=eval MODEL_PATH=~/ckpt/cgpr_hf EVAL_N=1 EVAL_TEMPERATURE=0.2 bash examples/cgpr_trainer/run_qwen2_5_coder_7b_fsdp.sh   # pass@1
MODE=eval MODEL_PATH=~/ckpt/cgpr_hf EVAL_N=20 EVAL_TEMPERATURE=0.8 bash examples/cgpr_trainer/run_qwen2_5_coder_7b_fsdp.sh  # pass@10 ~ best@10
```

`val-core/<source>/acc/mean@1` is pass@1. `val-core/<source>/acc/best@10/mean` is the bootstrap pass@10 estimate.

## Metrics

All three methods log the same metrics to W&B under `cgpr/*`, once per training step, on the x-axis `Step`.

A zero group is a group whose rewards are (nearly) identical, `Var < tau_group`, so it gives no GRPO gradient.

| Metric | Meaning |
|---|---|
| `cgpr/zero_groups`, `cgpr/zero_groups_frac` | Zero groups in the GRPO update (count, fraction). Figure 2a. |
| `cgpr/zero_groups_initial`, `cgpr/zero_groups_initial_frac` | Zero groups in the rollout before refinement or resampling, i.e. what plain GRPO would get. |
| `cgpr/zero_groups_all_failed_initial`, `cgpr/zero_groups_all_solved_initial` | The two kinds of zero groups. |
| `cgpr/cum_zero_groups`, `cgpr/cum_zero_groups_frac` | Running totals since the start of the run. |
| `cgpr/rollout_tokens_per_informative_group`, `cgpr/rollout_token_ratio` | Rollout cost. Figure 2b. |
| `cgpr/delta_v_mean` | Mean reward-dispersion gain over the attempted groups. Figure 3. |
| `cgpr/attempted_groups`, `cgpr/recovered_groups`, `cgpr/candidates`, `cgpr/accepted`, `cgpr/rounds` | Refinement statistics. |

The step time is `timing_s/step`. Runs carry the tags `method:*`, `allocation:*`, `model:*`, `seed:*` and `suite:*`, and are grouped by `WANDB_RUN_GROUP` (model and method).

When `trainer.logger` has no `wandb`, the same metrics appear as `timing_s/cgpr/*` in the other backends.

## Safety

Generated programs run in local subprocesses with time and memory limits only. Run training inside a container without network access or secrets.
