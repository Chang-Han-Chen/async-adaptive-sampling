"""Compare AS-v2 arms at equal compute: pull W&B histories, plot eval metrics against cumulative compute.

Compute is ``compute/cost`` = generated response tokens + 3 x trained response tokens, logged every step by every
arm (DataPreparationActor). Arms process prompts at different rates, so compare at equal cost, not equal steps.

    uv run python scripts/as_v2/compare_runs.py --entity <wandb entity> --project as-v2 \
        --runs ds_grpo_s1_audit1 ds_ngu_s1_audit1 ds_asv2_s1_audit1 --out-dir results/early_signal

Writes <out-dir>/history.csv, one PNG per eval metric, and summary.md with each metric interpolated at matched
compute over the shared range of evaluations. Mixed-version eval rounds are marked approximate.
"""

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fetch(entity: str | None, project: str, run_names: list[str]) -> pd.DataFrame:
    import wandb  # noqa: PLC0415 -- local histories work without W&B

    api = wandb.Api()
    path = f"{entity}/{project}" if entity else project
    frames = []
    for name in run_names:
        runs = list(api.runs(path, filters={"display_name": name}))
        if not runs:
            raise ValueError(f"no W&B run named {name} in {path}")
        if len(runs) != 1:
            raise ValueError(f"{len(runs)} W&B runs named {name} in {path}; use a unique run name")
        run = runs[0]
        rows = list(run.scan_history())
        df = pd.DataFrame(rows)
        df["run"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def fetch_local(root: Path, run_names: list[str]) -> pd.DataFrame:
    rows = []
    for name in run_names:
        directory = root / name / "metrics"
        by_step = {}
        for kind in ("train", "eval"):
            for path in sorted(directory.glob(f"{kind}-*.json")):
                row = json.loads(path.read_text())
                step = int(path.stem.split("-")[-1])
                if row.get("_step") != step:
                    raise ValueError(f"{path}: metric step does not match its filename")
                by_step.setdefault(step, {"run": name}).update(row)
        if not by_step:
            raise ValueError(f"no local scalar metrics for {name} in {directory}")
        rows.extend(by_step.values())
    return pd.DataFrame(rows)


def eval_metrics(columns: list[str], ks: list[int]) -> list[str]:
    pat = re.compile(r"^eval/([^/]+)/pass_at_(\d+)$")
    out = []
    for c in columns:
        m = pat.match(c)
        if m and int(m.group(2)) in ks:
            out.append(c)
    return sorted(out)


def add_policy_costs(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Attach each eval to the training compute at its reported rollout dispatch versions."""
    df = df.sort_values(["run", "_step"]).copy()
    for name, group in df.groupby("run"):
        cost = group.dropna(subset=["compute/cost"]).set_index("_step")["compute/cost"]
        if cost.empty or cost.index.has_duplicates or not np.isfinite(cost).all() or (cost.diff() < 0).any():
            raise ValueError(f"{name}: missing or inconsistent cumulative compute history")
        cost = pd.concat([pd.Series({0: 0.0}), cost[cost.index > 0]])
        evaluations = group.loc[group[metrics].notna().any(axis=1)]
        if evaluations.empty:
            raise ValueError(f"{name}: no evaluation results")
        steps = evaluations[["eval/model_step_min", "eval/model_step_mean", "eval/model_step_max"]]
        lo, mean, hi = steps.to_numpy().T
        if not (np.isfinite(steps).all().all() and np.all((lo <= mean) & (mean <= hi))):
            raise ValueError(f"{name}: incomplete or inconsistent eval dispatch versions")
        for col, versions in (("eval/cost_min", lo), ("eval/cost_mean", mean), ("eval/cost_max", hi)):
            if not (np.isin(np.floor(versions), cost.index).all() and np.isin(np.ceil(versions), cost.index).all()):
                raise ValueError(f"{name}: missing training compute for {col} dispatch versions")
            df.loc[evaluations.index, col] = np.interp(versions, cost.index, cost)
    return df


def shared_budgets(curves: dict[str, pd.DataFrame]) -> tuple[float | None, float]:
    """Largest compute bracketed by measured evaluations of every arm, and half if also bracketed."""
    if any(curve.empty for curve in curves.values()):
        raise ValueError("a requested run is missing this eval metric")
    start = max(curve["eval/cost_mean"].min() for curve in curves.values())
    end = min(curve["eval/cost_mean"].max() for curve in curves.values())
    if start > end:
        raise ValueError("the evaluation curves have no shared compute range")
    return (end / 2 if start <= end / 2 else None), end


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--entity", default=os.environ.get("WANDB_ENTITY") or None)
    p.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "as-v2"))
    p.add_argument("--local-runs-dir", type=Path, help="Read scalar histories from local run directories")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--ks", nargs="+", type=int, default=[1, 32])
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    plt.switch_backend("Agg")

    os.makedirs(args.out_dir, exist_ok=True)
    df = (
        fetch_local(args.local_runs_dir, args.runs)
        if args.local_runs_dir
        else fetch(args.entity, args.project, args.runs)
    )
    metrics = eval_metrics(list(df.columns), args.ks)
    heldout_keys = {"eval/math_deepscaler_heldout_hard/pass_at_1", "eval/math_heldout_hard/pass_at_1"}
    if not metrics or (1 in args.ks and not heldout_keys.intersection(metrics)):
        raise ValueError("missing expected held-out evaluation metrics in run histories")
    df = add_policy_costs(df, metrics)
    policy_columns = [
        f"eval/{name}"
        for name in ("model_step_min", "model_step_mean", "model_step_max", "cost_min", "cost_mean", "cost_max")
    ]
    coverage = [
        c
        for c in df
        if c.startswith("eval/") and c.endswith(("_eligible_prompts", "/graded_draws", "/unresolved_draws"))
    ]
    keep = ["run", "_step", "compute/cost", *policy_columns, *metrics, *coverage] + [
        c for c in ("as/tau", "as/cap") if c in df
    ]
    df[keep].to_csv(os.path.join(args.out_dir, "history.csv"), index=False)

    mixed = (df["eval/model_step_max"] > df["eval/model_step_min"]).sum()
    lines = [
        f"Evaluations spanning multiple dispatch versions: {mixed}.",
        "Each point uses the cost at its round’s mean dispatch version. Horizontal ranges show its first and last "
        "dispatch versions. Mixed rounds are approximate. In-flight weight updates can also affect a running rollout.",
        "",
        "| metric | run | matched cost | score at half | score at matched cost | eligible prompts across evaluations |",
        "|---|---|---:|---:|---:|---|",
    ]
    for metric in metrics:
        curves = {
            name: df[(df["run"] == name) & df[metric].notna()].sort_values("eval/cost_mean") for name in args.runs
        }
        half, end = shared_budgets(curves)
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, sub in curves.items():
            x, y = sub["eval/cost_mean"].to_numpy(), sub[metric].to_numpy()
            if not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
                raise ValueError(f"{name}: invalid or duplicate eval points for {metric}")
            ax.errorbar(x, y, xerr=[x - sub["eval/cost_min"], sub["eval/cost_max"] - x], marker="o", label=name)
            half_score = "—" if half is None else f"{np.interp(half, x, y):.4f}"
            eligible_col = f"{metric}_eligible_prompts"
            eligible = df.loc[df["run"] == name, eligible_col].dropna() if eligible_col in df else []
            coverage_range = f"{int(min(eligible))}–{int(max(eligible))}" if len(eligible) else "—"
            lines.append(
                f"| {metric} | {name} | {end:.0f} | {half_score} | {np.interp(end, x, y):.4f} | {coverage_range} |"
            )
        ax.axvline(end, color="grey", lw=0.8, ls="--")
        ax.set_xlabel("compute/cost (sampled tokens + 3 x trained tokens)")
        ax.set_ylabel(metric)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, metric.replace("/", "_") + ".png"), dpi=150)
        plt.close(fig)
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
