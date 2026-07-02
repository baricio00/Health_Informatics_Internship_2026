"""Aggregate cross-validation hyperparameter-sweep results from MLflow.

The single-fold sweep launches one Azure ML job per (configuration, fold).
Each job logs its hyperparameters as MLflow params and its best validation
Dice as the metric ``fold_<fold>_best_val_dice``. This script reads every run
in the target experiment, groups them by configuration
(loss, base_lr, weight_decay) and averages the best Dice across the folds, so
the configuration with the highest mean cross-validation Dice can be selected.

The hold-out fold (-1) is never part of the sweep; runs with a negative fold
are ignored defensively.

Run with an environment that has ``mlflow`` + ``azureml-mlflow`` installed,
for example::

    .../envs/media-env-macos/bin/python scripts/aggregate_cv_sweep.py \
        --experiment_name myocardium_swin_scratch_sweep
"""
import argparse
import subprocess
import sys

import pandas as pd


DEFAULT_EXPERIMENT = "myocardium_swin_scratch_sweep"
DEFAULT_SUBSCRIPTION = "ab211f7b-463f-4833-9605-d260e596a35a"
DEFAULT_RESOURCE_GROUP = "73da10b4-5dff-54e2-db0d-3a1fab882485"
DEFAULT_WORKSPACE = "73da10b45dff54e2db0d3a1fab882485"
DEFAULT_METRIC = "best_val_dice"
CONFIG_KEYS = ["loss", "base_lr", "weight_decay"]


def resolve_tracking_uri(args):
    if args.tracking_uri:
        return args.tracking_uri
    cmd = [
        "az", "ml", "workspace", "show",
        "--name", args.workspace_name,
        "--resource-group", args.resource_group,
        "--subscription", args.subscription_id,
        "--only-show-errors",
        "--query", "mlflow_tracking_uri",
        "-o", "tsv",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            "Could not resolve the MLflow tracking URI via 'az ml workspace show'. "
            f"Pass --tracking_uri explicitly. Error: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def load_runs(experiment_name):
    import mlflow

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise SystemExit(
            f"Experiment '{experiment_name}' not found on the tracking server."
        )
    return mlflow.search_runs(
        experiment_ids=[experiment.experiment_id], output_format="pandas"
    )


def _param(run, name):
    value = run.get(f"params.{name}")
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return value


def extract_rows(runs_df, metric, min_iterations, only_finished):
    rows = []
    for _, run in runs_df.iterrows():
        status = run.get("status", "")
        if only_finished and status != "FINISHED":
            continue

        fold_raw = _param(run, "fold")
        if fold_raw is None:
            continue
        try:
            fold = int(float(fold_raw))
        except (TypeError, ValueError):
            continue
        if fold < 0:
            continue  # hold-out must never appear in the sweep

        if min_iterations is not None:
            iterations = _param(run, "max_iterations")
            try:
                if iterations is not None and int(float(iterations)) < min_iterations:
                    continue
            except (TypeError, ValueError):
                pass

        value = run.get(f"metrics.fold_{fold}_{metric}")
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue

        rows.append(
            {
                "run_id": run.get("run_id"),
                "run_name": run.get("tags.mlflow.runName", ""),
                "status": status,
                "fold": fold,
                "loss": _param(run, "loss"),
                "base_lr": _param(run, "base_lr"),
                "weight_decay": _param(run, "weight_decay"),
                metric: float(value),
            }
        )

    return pd.DataFrame(rows)


def aggregate(runs_df, metric, expected_folds):
    grouped = runs_df.groupby(CONFIG_KEYS)[metric]
    summary = grouped.agg(
        mean_dice="mean", std_dice="std", best_fold_dice="max", n_folds="count"
    ).reset_index()

    folds_present = (
        runs_df.groupby(CONFIG_KEYS)["fold"]
        .agg(lambda series: ",".join(str(f) for f in sorted(set(series))))
        .reset_index(name="folds")
    )
    summary = summary.merge(folds_present, on=CONFIG_KEYS)
    summary["complete"] = summary["n_folds"] >= expected_folds
    summary = summary.sort_values("mean_dice", ascending=False).reset_index(drop=True)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_name", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--expected_folds", type=int, default=5)
    parser.add_argument(
        "--min_iterations",
        type=int,
        default=None,
        help="Ignore runs whose max_iterations param is below this (filters out smoke tests).",
    )
    parser.add_argument(
        "--include_unfinished",
        action="store_true",
        help="Include runs that are not FINISHED (default keeps only completed runs).",
    )
    parser.add_argument("--tracking_uri", default=None)
    parser.add_argument("--subscription_id", default=DEFAULT_SUBSCRIPTION)
    parser.add_argument("--resource_group", default=DEFAULT_RESOURCE_GROUP)
    parser.add_argument("--workspace_name", default=DEFAULT_WORKSPACE)
    parser.add_argument("--per_run_csv", default=None, help="Optional path to save the per-run table.")
    parser.add_argument("--summary_csv", default=None, help="Optional path to save the ranked summary.")
    return parser.parse_args(argv)


def main(argv=None):
    import mlflow

    args = parse_args(argv)
    tracking_uri = resolve_tracking_uri(args)
    mlflow.set_tracking_uri(tracking_uri)
    print(f"Tracking URI: {tracking_uri}", flush=True)
    print(f"Experiment  : {args.experiment_name}", flush=True)

    raw_runs = load_runs(args.experiment_name)
    print(f"Runs found  : {len(raw_runs)}", flush=True)

    runs_df = extract_rows(
        raw_runs,
        metric=args.metric,
        min_iterations=args.min_iterations,
        only_finished=not args.include_unfinished,
    )
    if runs_df.empty:
        raise SystemExit(
            "No usable runs after filtering. Check --experiment_name, --metric, "
            "run status, or lower --min_iterations."
        )

    runs_df = runs_df.sort_values(["loss", "base_lr", "weight_decay", "fold"])
    print("\n=== Per-run results ===")
    print(runs_df.to_string(index=False))

    summary = aggregate(runs_df, args.metric, args.expected_folds)
    print("\n=== Ranked configurations (mean CV Dice) ===")
    print(summary.to_string(index=False))

    best = summary.iloc[0]
    print("\n=== Best configuration ===")
    print(
        f"loss={best['loss']}  base_lr={best['base_lr']}  weight_decay={best['weight_decay']}"
        f"  ->  mean_dice={best['mean_dice']:.4f}"
        f"  (std={best['std_dice']:.4f}, folds={best['folds']}, complete={bool(best['complete'])})"
    )
    if not bool(best["complete"]):
        print(
            "WARNING: the top configuration is missing some folds; results may be "
            "incomplete. Re-run after all sweep jobs finish.",
            file=sys.stderr,
        )

    if args.per_run_csv:
        runs_df.to_csv(args.per_run_csv, index=False)
        print(f"\nSaved per-run table: {args.per_run_csv}")
    if args.summary_csv:
        summary.to_csv(args.summary_csv, index=False)
        print(f"Saved ranked summary: {args.summary_csv}")


if __name__ == "__main__":
    main()
