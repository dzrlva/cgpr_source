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
"""CGPR ablations: launch the runs and build the paper figures from Weights & Biases.

Suites
    zero_groups   GRPO vs DAPO-style resampling vs CGPR on Qwen2.5-Coder-7B (Figure 2: zero-group count / fraction
                  during training and rollout tokens per informative group).
    allocation    UCB vs Random vs Best-N vs Worst-N on four backbones (Figure 3: reward-dispersion gain).

Examples (run from the verl repo root)
    python3 examples/cgpr_trainer/ablations.py launch --suite zero_groups --seeds 42 123 456
    python3 examples/cgpr_trainer/ablations.py launch --suite allocation --steps 500
    python3 examples/cgpr_trainer/ablations.py report --project cgpr_code --entity <wandb-entity> --out ablations/

`launch` runs the experiments one after another through run_qwen2_5_coder_7b_fsdp.sh (each run takes the whole
server). Every run is tagged ``suite:<name>`` in W&B, which is how `report` finds it.
`report` needs `pip install wandb pandas matplotlib`.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

RUN_SCRIPT = Path(__file__).resolve().parent / "run_qwen2_5_coder_7b_fsdp.sh"

METHODS = ("grpo", "resample", "cgpr")
METHOD_LABELS = {"grpo": "GRPO", "resample": "DAPO-style resample", "cgpr": "CGPR"}
ALLOCATIONS = ("ucb", "random", "best", "worst")
ALLOCATION_LABELS = {"ucb": "UCB", "random": "Random", "best": "Best-N", "worst": "Worst-N"}
BACKBONES = ("Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen3-8B", "Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B")

METRICS = (
    "cgpr/zero_groups",
    "cgpr/zero_groups_frac",
    "cgpr/zero_groups_initial",
    "cgpr/zero_groups_initial_frac",
    "cgpr/rollout_tokens_per_informative_group",
    "cgpr/rollout_token_ratio",
    "cgpr/delta_v_mean",
    "cgpr/attempted_groups",
    "timing_s/step",
)


# ---------------------------------------------------------------------------------------------- launch


def model_overrides(model_path: str) -> list[str]:
    # Qwen3 thinks by default; the paper setting is a direct code answer within the response budget.
    if "qwen3" in model_path.lower():
        return ["++data.apply_chat_template_kwargs.enable_thinking=False"]
    return []


def build_runs(suite: str, seeds: list[int], steps: int | None, model: str) -> list[tuple[dict, list[str]]]:
    runs = []
    if suite in ("zero_groups", "all"):
        for seed in seeds:
            for method in METHODS:
                env = {"METHOD": method, "SEED": str(seed), "MODEL_PATH": model, "SUITE": "zero_groups"}
                if steps:
                    env["TOTAL_TRAINING_STEPS"] = str(steps)
                runs.append((env, model_overrides(model)))
    if suite in ("allocation", "all"):
        for seed in seeds:
            for backbone in BACKBONES:
                for allocation in ALLOCATIONS:
                    env = {
                        "METHOD": "cgpr",
                        "ALLOCATION": allocation,
                        "SEED": str(seed),
                        "MODEL_PATH": backbone,
                        "SUITE": "allocation",
                        "TOTAL_TRAINING_STEPS": str(steps or 500),
                        # Delta V is measured during training; skip the costly periodic validation.
                        "TEST_FREQ": "-1",
                    }
                    runs.append((env, model_overrides(backbone)))
    return runs


def launch(args: argparse.Namespace) -> int:
    runs = build_runs(args.suite, args.seeds, args.steps, args.model)
    failures = 0
    for index, (overrides, hydra_args) in enumerate(runs, start=1):
        env = dict(os.environ)
        env.update(overrides)
        model_tag = Path(overrides["MODEL_PATH"]).name.lower().replace(".", "_").replace("-", "_")
        env["WANDB_TAGS"] = ",".join(
            [
                f"suite:{overrides['SUITE']}",
                f"method:{overrides['METHOD']}",
                f"allocation:{overrides.get('ALLOCATION', 'ucb')}",
                f"model:{model_tag}",
                f"seed:{overrides['SEED']}",
            ]
        )
        command = ["bash", str(RUN_SCRIPT), *hydra_args, *args.extra]
        shown = " ".join(f"{k}={v}" for k, v in overrides.items()) + " " + shlex.join(command)
        print(f"[{index}/{len(runs)}] {shown}", flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(command, env=env)
        if result.returncode != 0:
            failures += 1
            print(f"run {index} failed with exit code {result.returncode}", file=sys.stderr, flush=True)
            if args.stop_on_failure:
                return result.returncode
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------- report


def fetch_runs(entity: str | None, project: str, suite: str):
    import pandas as pd
    import wandb

    api = wandb.Api(timeout=60)
    path = f"{entity}/{project}" if entity else project
    records = []
    for run in api.runs(path, filters={"tags": {"$in": [f"suite:{suite}"]}}):
        config = run.config
        cgpr = config.get("cgpr", {})
        # All cgpr/* metrics and timing_s/step are logged in the trainer's row of each step.
        history = pd.DataFrame(list(run.scan_history(keys=["_step", *METRICS], page_size=1000)))
        if history.empty:
            continue
        history = history.sort_values("_step")
        records.append(
            {
                "name": run.name,
                "state": run.state,
                "method": cgpr.get("mode", "cgpr"),
                "allocation": cgpr.get("allocation", "ucb"),
                "model": Path(config.get("actor_rollout_ref", {}).get("model", {}).get("path", "?")).name,
                "seed": config.get("data", {}).get("seed"),
                "total_steps": config.get("trainer", {}).get("total_training_steps"),
                "history": history,
            }
        )
    return records


def smooth(series, window: int):
    return series.rolling(window, min_periods=1).mean()


def aggregate(records, key: str, metric: str, window: int):
    """Per value of `key`: DataFrame indexed by step with mean/std over seeds of the smoothed metric."""
    import pandas as pd

    result = {}
    for group_value in sorted({r[key] for r in records}):
        curves = []
        for record in records:
            if record[key] != group_value or metric not in record["history"]:
                continue
            history = record["history"].set_index("_step")[metric].astype(float)
            curves.append(smooth(history, window))
        if curves:
            frame = pd.concat(curves, axis=1)
            result[group_value] = pd.DataFrame({"mean": frame.mean(axis=1), "std": frame.std(axis=1).fillna(0.0)})
    return result


def plot_curves(ax, curves, labels, scale=1.0):
    for name, frame in curves.items():
        mean, std = frame["mean"] * scale, frame["std"] * scale
        ax.plot(frame.index, mean, label=labels.get(name, name))
        ax.fill_between(frame.index, mean - std, mean + std, alpha=0.2)
    ax.grid(alpha=0.3)
    ax.legend()


def report_zero_groups(records, out: Path, window: int) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    count = aggregate(records, "method", "cgpr/zero_groups", window)
    plot_curves(axes[0], count, METHOD_LABELS)
    axes[0].set(title="(a) Zero groups per step (count)", xlabel="Training steps", ylabel="Zero-variance groups")
    frac = aggregate(records, "method", "cgpr/zero_groups_frac", window)
    plot_curves(axes[1], frac, METHOD_LABELS, scale=100.0)
    axes[1].set(title="(a) Uninformative rollout groups", xlabel="Training steps", ylabel="Uninformative groups (%)")

    tokens = aggregate(records, "method", "cgpr/rollout_tokens_per_informative_group", window)
    if "grpo" in tokens:
        baseline = tokens["grpo"]["mean"]
        normalized = {
            name: pd.DataFrame({"mean": frame["mean"] / baseline, "std": frame["std"] / baseline}).dropna()
            for name, frame in tokens.items()
        }
        plot_curves(axes[2], normalized, METHOD_LABELS)
        axes[2].set(ylabel="Tokens per informative group (x GRPO)")
    else:
        plot_curves(axes[2], tokens, METHOD_LABELS)
        axes[2].set(ylabel="Tokens per informative group")
    axes[2].set(title="(b) Rollout compute", xlabel="Training steps")
    fig.tight_layout()
    fig.savefig(out / "fig2_zero_groups.png", dpi=150)
    print(f"wrote {out / 'fig2_zero_groups.png'}")

    rows = []
    for record in records:
        history = record["history"]
        tail = history.tail(max(len(history) // 10, 1))
        step_time = history["timing_s/step"].tail(200).mean() if "timing_s/step" in history else float("nan")
        total_steps = record["total_steps"] or history["_step"].max()
        rows.append(
            {
                "run": record["name"],
                "method": record["method"],
                "seed": record["seed"],
                "steps_done": int(history["_step"].max()),
                "zero_frac_initial_mean": history["cgpr/zero_groups_initial_frac"].mean(),
                "zero_frac_mean": history["cgpr/zero_groups_frac"].mean(),
                "zero_frac_last10pct": tail["cgpr/zero_groups_frac"].mean(),
                "zero_groups_total": history["cgpr/zero_groups"].sum(),
                "token_ratio_mean": history.get("cgpr/rollout_token_ratio", pd.Series(dtype=float)).mean(),
                "sec_per_step": step_time,
                "projected_days": step_time * total_steps / 86400,
            }
        )
    table = pd.DataFrame(rows).sort_values(["method", "seed"])
    table.to_csv(out / "zero_groups_summary.csv", index=False)
    print(table.to_string(index=False))


def report_allocation(records, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    rows = []
    for record in records:
        history = record["history"]
        refined = history[history["cgpr/attempted_groups"] > 0]
        rows.append(
            {
                "model": record["model"],
                "allocation": record["allocation"],
                "seed": record["seed"],
                "delta_v_x100": 100 * refined["cgpr/delta_v_mean"].mean(),
            }
        )
    table = pd.DataFrame(rows)
    pivot = table.pivot_table(index="model", columns="allocation", values="delta_v_x100", aggfunc="mean")
    pivot = pivot[[a for a in ALLOCATIONS if a in pivot.columns]]
    pivot.to_csv(out / "allocation_delta_v.csv")
    print(pivot.round(2).to_string())

    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / max(len(pivot.columns), 1)
    x = np.arange(len(pivot.index))
    for i, allocation in enumerate(pivot.columns):
        ax.bar(x + i * width, pivot[allocation], width, label=ALLOCATION_LABELS[allocation])
    ax.set_xticks(x + width * (len(pivot.columns) - 1) / 2, pivot.index)
    ax.set(ylabel="Reward-dispersion gain ΔV × 10²", title="Refinement budget allocation")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig3_allocation.png", dpi=150)
    print(f"wrote {out / 'fig3_allocation.png'}")


def report(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.suite in ("zero_groups", "all"):
        records = fetch_runs(args.entity, args.project, "zero_groups")
        if records:
            report_zero_groups(records, out, args.window)
        else:
            print("no zero_groups runs with cgpr/* metrics found", file=sys.stderr)
    if args.suite in ("allocation", "all"):
        records = fetch_runs(args.entity, args.project, "allocation")
        if records:
            report_allocation(records, out)
        else:
            print("no allocation runs with cgpr/* metrics found", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    launch_parser = sub.add_parser("launch", help="run the ablation experiments sequentially")
    launch_parser.add_argument("--suite", choices=("zero_groups", "allocation", "all"), default="zero_groups")
    launch_parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    launch_parser.add_argument("--steps", type=int, default=None, help="override TOTAL_TRAINING_STEPS")
    launch_parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct", help="zero_groups suite model")
    launch_parser.add_argument("--dry-run", action="store_true")
    launch_parser.add_argument("--stop-on-failure", action="store_true")
    launch_parser.add_argument("extra", nargs="*", help="extra hydra overrides passed to every run (after --)")

    report_parser = sub.add_parser("report", help="build figures and tables from W&B")
    report_parser.add_argument("--suite", choices=("zero_groups", "allocation", "all"), default="all")
    report_parser.add_argument("--project", default="cgpr_code")
    report_parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    report_parser.add_argument("--out", default="ablations")
    report_parser.add_argument("--window", type=int, default=100, help="smoothing window in steps")

    args = parser.parse_args()
    return launch(args) if args.command == "launch" else report(args)


if __name__ == "__main__":
    sys.exit(main())
