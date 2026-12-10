import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FEATURES = ["S", "P", "R", "M", "F"]
ABLATIONS = [
    "Full",
    "No-L1-4",
    "No-L5-8",
    "No-L9-12",
    "Only-L1-4",
    "Only-L5-8",
    "Only-L9-12",
]
NO_BLOCKS = ["No-L1-4", "No-L5-8", "No-L9-12"]
ONLY_BLOCKS = ["Only-L1-4", "Only-L5-8", "Only-L9-12"]
SEEDS = [42, 43, 44]


def load_runs(results_dir):
    records = []
    for path in sorted(results_dir.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "complete":
            continue
        records.append(
            {
                "feature": result["feature"],
                "ablation": result["ablation"],
                "seed": int(result["seed"]),
                "test_accuracy": result["test"]["accuracy"],
                "test_macro_f1": result["test"]["macro_f1"],
                "test_ece": result["test"]["ece"],
                "test_unique_predictions": result["test"]["unique_predictions"],
                "val_macro_f1": result["best_val"]["macro_f1"],
                "runtime_seconds": result["runtime_seconds"],
            }
        )
    df = pd.DataFrame(records)
    expected = {(f, a, s) for f in FEATURES for a in ABLATIONS for s in SEEDS}
    present = set(zip(df.feature, df.ablation, df.seed))
    assert len(df) == 105, f"Expected 105 runs, found {len(df)}"
    assert present == expected, f"Matrix mismatch: missing={expected-present}, extra={present-expected}"
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_runs(results_dir)
    df.to_csv(output_dir / "per_run_metrics.csv", index=False, encoding="utf-8-sig")

    grouped = (
        df.groupby(["feature", "ablation"])["test_macro_f1"]
        .agg(["mean", "std"])
        .reset_index()
    )
    mean_table = grouped.pivot(index="feature", columns="ablation", values="mean")
    std_table = grouped.pivot(index="feature", columns="ablation", values="std")
    mean_table = mean_table.reindex(index=FEATURES, columns=ABLATIONS)
    std_table = std_table.reindex(index=FEATURES, columns=ABLATIONS)
    mean_table.to_csv(output_dir / "main_macro_f1_mean.csv", encoding="utf-8-sig")
    std_table.to_csv(output_dir / "main_macro_f1_std.csv", encoding="utf-8-sig")

    formatted = pd.DataFrame(index=FEATURES, columns=ABLATIONS, dtype=str)
    for feature in FEATURES:
        for ablation in ABLATIONS:
            formatted.loc[feature, ablation] = (
                f"{mean_table.loc[feature, ablation]:.4f} ± {std_table.loc[feature, ablation]:.4f}"
            )
    formatted.to_csv(output_dir / "main_macro_f1_mean_std.csv", encoding="utf-8-sig")

    with (output_dir / "main_macro_f1_table.tex").open("w", encoding="utf-8") as handle:
        handle.write("\\begin{tabular}{lccccccc}\n\\toprule\n")
        handle.write("Input & " + " & ".join(ABLATIONS) + " \\\\\n\\midrule\n")
        for feature in FEATURES:
            cells = [
                f"{mean_table.loc[feature, a]:.3f} $\\pm$ {std_table.loc[feature, a]:.3f}"
                for a in ABLATIONS
            ]
            handle.write(feature + " & " + " & ".join(cells) + " \\\\\n")
        handle.write("\\bottomrule\n\\end{tabular}\n")

    no_records = []
    only_records = []
    for feature in FEATURES:
        feature_df = df[df.feature == feature]
        full = feature_df[feature_df.ablation == "Full"].set_index("seed")
        for ablation in NO_BLOCKS:
            current = feature_df[feature_df.ablation == ablation].set_index("seed")
            for seed in SEEDS:
                no_records.append(
                    {
                        "feature": feature,
                        "ablation": ablation,
                        "seed": seed,
                        "full_macro_f1": full.loc[seed, "test_macro_f1"],
                        "ablated_macro_f1": current.loc[seed, "test_macro_f1"],
                        "delta_macro_f1": current.loc[seed, "test_macro_f1"]
                        - full.loc[seed, "test_macro_f1"],
                    }
                )
        for ablation in ONLY_BLOCKS:
            current = feature_df[feature_df.ablation == ablation].set_index("seed")
            for seed in SEEDS:
                full_score = full.loc[seed, "test_macro_f1"]
                only_score = current.loc[seed, "test_macro_f1"]
                only_records.append(
                    {
                        "feature": feature,
                        "ablation": ablation,
                        "seed": seed,
                        "full_macro_f1": full_score,
                        "only_macro_f1": only_score,
                        "delta_macro_f1": only_score - full_score,
                        "retention_percent": 100 * only_score / full_score,
                    }
                )

    no_df = pd.DataFrame(no_records)
    only_df = pd.DataFrame(only_records)
    no_df.to_csv(output_dir / "paired_no_deltas_per_seed.csv", index=False, encoding="utf-8-sig")
    only_df.to_csv(output_dir / "paired_only_retention_per_seed.csv", index=False, encoding="utf-8-sig")

    no_summary = (
        no_df.groupby(["feature", "ablation"])["delta_macro_f1"]
        .agg(
            mean_delta="mean",
            std_delta="std",
            min_delta="min",
            max_delta="max",
            positive_seeds=lambda x: int((x > 0).sum()),
            negative_seeds=lambda x: int((x < 0).sum()),
        )
        .reset_index()
    )
    no_summary.to_csv(output_dir / "no_delta_summary.csv", index=False, encoding="utf-8-sig")

    only_summary = (
        only_df.groupby(["feature", "ablation"])
        .agg(
            mean_only_macro_f1=("only_macro_f1", "mean"),
            std_only_macro_f1=("only_macro_f1", "std"),
            mean_delta=("delta_macro_f1", "mean"),
            std_delta=("delta_macro_f1", "std"),
            mean_retention_percent=("retention_percent", "mean"),
            positive_seeds=("delta_macro_f1", lambda x: int((x > 0).sum())),
            negative_seeds=("delta_macro_f1", lambda x: int((x < 0).sum())),
        )
        .reset_index()
    )
    only_summary.to_csv(output_dir / "only_retention_summary.csv", index=False, encoding="utf-8-sig")

    full_summary = (
        df[df.ablation == "Full"]
        .groupby("feature")
        .agg(
            accuracy_mean=("test_accuracy", "mean"),
            accuracy_std=("test_accuracy", "std"),
            macro_f1_mean=("test_macro_f1", "mean"),
            macro_f1_std=("test_macro_f1", "std"),
            ece_mean=("test_ece", "mean"),
            ece_std=("test_ece", "std"),
        )
        .reindex(FEATURES)
    )
    full_summary.to_csv(output_dir / "full_model_metrics.csv", encoding="utf-8-sig")

    diversity = (
        df.groupby(["feature", "ablation"])["test_unique_predictions"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    diversity.to_csv(output_dir / "prediction_diversity.csv", index=False, encoding="utf-8-sig")

    sns.set_theme(style="white", context="talk")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})

    fig, ax = plt.subplots(figsize=(14, 5.8))
    sns.heatmap(
        mean_table,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0,
        vmax=float(np.nanmax(mean_table.values)),
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Test Macro-F1"},
        ax=ax,
    )
    ax.set_title("Test Macro-F1 Across Inputs and Layer Conditions (Mean of 3 Seeds)")
    ax.set_xlabel("Layer condition")
    ax.set_ylabel("Input representation")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(output_dir / "fig1_macro_f1_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    no_delta_mean = no_df.pivot_table(
        index="feature", columns="ablation", values="delta_macro_f1", aggfunc="mean"
    ).reindex(index=FEATURES, columns=NO_BLOCKS)
    limit = float(np.nanmax(np.abs(no_delta_mean.values)))
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    sns.heatmap(
        no_delta_mean,
        annot=True,
        fmt="+.3f",
        cmap="RdBu_r",
        center=0,
        vmin=-limit,
        vmax=limit,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Macro-F1 change"},
        ax=ax,
    )
    ax.set_title("Paired Effect of Block Removal (No-* minus Full)")
    ax.set_xlabel("Removed layer block")
    ax.set_ylabel("Input representation")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(output_dir / "fig2_no_delta_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    only_conditions = ["Full"] + ONLY_BLOCKS
    only_mean = grouped.pivot(index="feature", columns="ablation", values="mean").reindex(
        index=FEATURES, columns=only_conditions
    )
    only_std = grouped.pivot(index="feature", columns="ablation", values="std").reindex(
        index=FEATURES, columns=only_conditions
    )
    x = np.arange(len(FEATURES))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    for index, condition in enumerate(only_conditions):
        positions = x + (index - 1.5) * width
        ax.bar(
            positions,
            only_mean[condition],
            width,
            yerr=only_std[condition],
            capsize=3,
            label=condition,
            color=colors[index],
        )
    ax.set_title("Task Capability Retained by Individual Layer Blocks")
    ax.set_xlabel("Input representation")
    ax.set_ylabel("Test Macro-F1 (mean ± SD)")
    ax.set_xticks(x, FEATURES)
    ax.set_ylim(bottom=0)
    ax.legend(ncol=4, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(output_dir / "fig3_only_task_capability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    best_by_feature = {}
    for feature in FEATURES:
        condition = mean_table.loc[feature].idxmax()
        best_by_feature[feature] = {
            "ablation": condition,
            "macro_f1_mean": float(mean_table.loc[feature, condition]),
            "macro_f1_std": float(std_table.loc[feature, condition]),
        }

    only9 = only_df[only_df.ablation == "Only-L9-12"]
    no9 = no_df[no_df.ablation == "No-L9-12"]
    key_summary = {
        "runs": int(len(df)),
        "best_by_feature": best_by_feature,
        "global_best": {
            "feature": mean_table.stack().idxmax()[0],
            "ablation": mean_table.stack().idxmax()[1],
            "macro_f1_mean": float(mean_table.stack().max()),
        },
        "only_l9_12_vs_full": {
            feature: {
                "mean_delta": float(
                    only9[only9.feature == feature].delta_macro_f1.mean()
                ),
                "positive_seeds": int(
                    (only9[only9.feature == feature].delta_macro_f1 > 0).sum()
                ),
                "negative_seeds": int(
                    (only9[only9.feature == feature].delta_macro_f1 < 0).sum()
                ),
            }
            for feature in FEATURES
        },
        "no_l9_12_all_15_deltas_negative": bool((no9.delta_macro_f1 < 0).all()),
        "only_l9_12_all_15_deltas_positive": bool((only9.delta_macro_f1 > 0).all()),
        "minimum_unique_test_predictions": int(df.test_unique_predictions.min()),
        "minimum_unique_run": df.loc[df.test_unique_predictions.idxmin(), [
            "feature", "ablation", "seed", "test_unique_predictions"
        ]].to_dict(),
        "total_runtime_hours": float(df.runtime_seconds.sum() / 3600),
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(key_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(key_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
