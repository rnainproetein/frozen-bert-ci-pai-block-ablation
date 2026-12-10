import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

# Keep aggregation independent of torch/transformers so it can run anywhere.
FEATURES = ("S", "P", "R", "M", "F")
ABLATION_MAP = dict.fromkeys(
    (
        "Full",
        "No-L1-4",
        "No-L5-8",
        "No-L9-12",
        "Only-L1-4",
        "Only-L5-8",
        "Only-L9-12",
    )
)


def mean_std(values):
    values = [float(value) for value in values]
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/runs")
    parser.add_argument("--output_prefix", default="results/summary")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as handle:
            result = json.load(handle)
        if result.get("status") == "complete":
            runs.append((path, result))

    groups = defaultdict(list)
    for path, result in runs:
        experiment = result["experiment"]
        key = (
            result["feature"],
            result["ablation"],
            experiment["max_length"],
            experiment["epochs"],
            experiment["learning_rate"],
            experiment["batch_size"],
            experiment["dry_run"],
        )
        groups[key].append((path, result))

    rows = []
    for key, group in sorted(groups.items()):
        feature, ablation, max_length, epochs, learning_rate, batch_size, dry_run = key
        row = {
            "feature": feature,
            "ablation": ablation,
            "max_length": max_length,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "dry_run": dry_run,
            "n_seeds": len(group),
            "seeds": ";".join(str(result["seed"]) for _, result in group),
        }
        for split_name, source_key in (("val", "best_val"), ("test", "test")):
            for metric in ("accuracy", "macro_f1", "ece"):
                stats = mean_std(result[source_key][metric] for _, result in group)
                row[f"{split_name}_{metric}_mean"] = stats["mean"]
                row[f"{split_name}_{metric}_std"] = stats["std"]
        rows.append(row)

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    json_path = output_prefix.with_suffix(".json")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["feature"])
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    expected = {
        (feature, ablation, seed)
        for feature in FEATURES
        for ablation in ABLATION_MAP
        for seed in args.seeds
    }
    present = {
        (result["feature"], result["ablation"], result["seed"])
        for _, result in runs
        if not result["experiment"]["dry_run"]
    }
    missing = sorted(expected - present)
    print(f"Complete files read: {len(runs)}")
    print(f"Formal matrix coverage: {len(expected & present)}/{len(expected)}")
    print(f"Missing combinations: {len(missing)}")
    for combination in missing[:20]:
        print("  MISSING", *combination)
    if len(missing) > 20:
        print(f"  ... and {len(missing) - 20} more")
    print(f"Saved summary to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
