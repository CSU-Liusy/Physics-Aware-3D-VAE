"""Summarize the supplementary architecture-by-refinement comparison."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


METHODS = ("base_vae", "base_vae_latent", "geovae", "geovae_latent")
METRICS = (
    "blind_iou",
    "blind_dice",
    "hd95",
    "chamfer",
    "brier_blind",
    "hidden_error",
    "observed_mse_truth",
    "observed_error_0p5",
)
SURFACE_METRICS = {"hd95", "chamfer"}
SEEDS = (11, 23, 37)
SAMPLES = 750
PARENTS = 150
REPLICATES = 2000
BOOTSTRAP_SEED = 20261025
EFFECTS = {
    "basic_latent_gain": (("base_vae_latent", 1), ("base_vae", -1)),
    "geovae_latent_gain": (("geovae_latent", 1), ("geovae", -1)),
    "geovae_minus_basic_both_refined": (("geovae_latent", 1), ("base_vae_latent", -1)),
    "geovae_minus_basic_neither_refined": (("geovae", 1), ("base_vae", -1)),
    "difference_of_gains": (
        ("geovae_latent", 1), ("geovae", -1),
        ("base_vae_latent", -1), ("base_vae", 1),
    ),
}


def read_cases(path, wanted_methods, original=False):
    data = {method: {} for method in wanted_methods}
    observed_hits = {}
    metric_columns = {metric: metric for metric in METRICS}
    if original:
        metric_columns["observed_error_0p5"] = "input_error_0p5"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"method", "parent_id", "sample_id", "seed", *metric_columns.values()}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            method = row["method"]
            if method not in data:
                continue
            where = f"{path}:{reader.line_num}"
            parent, sample, seed = row["parent_id"], row["sample_id"], int(row["seed"])
            key = (parent, sample, seed)
            if not parent or not sample or seed not in SEEDS or key in data[method]:
                raise ValueError(f"{where}: missing identity, unexpected seed or duplicate {key}")
            if original and int(row.get("mask_seed", "42")) != 42:
                raise ValueError(f"{where}: original mask seed differs from 42")
            values = {}
            for metric, column in metric_columns.items():
                raw = row[column].strip()
                if metric in SURFACE_METRICS and raw.lower() in {"", "none", "nan"}:
                    values[metric] = None
                    continue
                value = float(raw)
                if not math.isfinite(value) or value < 0 or (metric not in SURFACE_METRICS and value > 1):
                    raise ValueError(f"{where}: invalid {column} {value!r}")
                values[metric] = value
            data[method][key] = values
            hit = row.get("observed_hit", "").strip().lower()
            if hit:
                if hit not in {"true", "false", "1", "0"}:
                    raise ValueError(f"{where}: invalid observed_hit {hit!r}")
                status = hit in {"true", "1"}
                if sample in observed_hits and status != observed_hits[sample]:
                    raise ValueError(f"{where}: observed_hit varies for sample {sample}")
                observed_hits[sample] = status
    return data, observed_hits


def matched_keys(data, observed_hits):
    keys = set(data["base_vae"])
    for method in METHODS:
        current_keys = set(data[method])
        if current_keys != keys:
            raise ValueError(
                f"{method}: {len(keys - current_keys)} missing and "
                f"{len(current_keys - keys)} extra sample/parent/seed keys"
            )
    parent_samples = {(parent, sample) for parent, sample, _ in keys}
    parents = Counter(parent for parent, _ in parent_samples)
    samples = {sample for _, sample in parent_samples}
    expected = {(parent, sample, seed) for parent, sample in parent_samples for seed in SEEDS}
    if (len(samples) != SAMPLES or len(parent_samples) != SAMPLES or len(parents) != PARENTS
            or set(parents.values()) != {5} or keys != expected):
        raise ValueError("The comparison requires 150 parents with five distinct samples and all three seeds each")
    if observed_hits and set(observed_hits) != samples:
        raise ValueError("observed_hit annotations must cover all 750 matched samples")
    return sorted(keys)


def parent_estimate(rows, include_interval=True):
    groups = defaultdict(list)
    for parent, value in rows:
        if value is not None:
            groups[parent].append(value)
    parent_means = {parent: float(np.mean(groups[parent])) for parent in sorted(groups)}
    estimate = {
        "mean": float(np.mean(list(parent_means.values()))) if parent_means else None,
        "independent_parents": len(parent_means),
        "valid_case_runs": sum(map(len, groups.values())),
    }
    if include_interval:
        estimate.update(ci_low=None, ci_high=None)
        if parent_means:
            values = np.asarray(list(parent_means.values()))
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            draws = rng.integers(0, len(values), size=(REPLICATES, len(values)))
            low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
            estimate.update(ci_low=float(low), ci_high=float(high))
    return estimate, parent_means, groups


def mean_score(data, keys, metric, include_interval=True):
    rows = ((key[0], data[key][metric]) for key in keys)
    return parent_estimate(rows, include_interval)[0]


def paired_effect(data, keys, metric, arms):
    for key in keys:
        values = [(data[method][key][metric], sign) for method, sign in arms]
        if all(value is not None for value, _ in values):
            yield key[0], sum(sign * value for value, sign in values)


def summarize(data, observed_hits):
    keys = matched_keys(data, observed_hits)
    seed_keys = {seed: [key for key in keys if key[2] == seed] for seed in SEEDS}
    methods = {}
    for method, cases in data.items():
        methods[method] = {
            "metrics": {metric: mean_score(cases, keys, metric) for metric in METRICS},
            "seed_ious": {str(seed): mean_score(cases, batch, "blind_iou", False)["mean"]
                          for seed, batch in seed_keys.items()},
        }

    effects = {}
    parent_rows = []
    for name, arms in EFFECTS.items():
        effects[name] = {}
        for metric in METRICS:
            estimate, means, groups = parent_estimate(paired_effect(data, keys, metric, arms))
            effects[name][metric] = estimate
            for parent, mean in means.items():
                parent_rows.append({"effect": name, "metric": metric, "parent_id": parent,
                                    "paired_case_runs": len(groups[parent]), "difference": mean})

    hit_groups = {}
    if observed_hits:
        for status, name in ((False, "no_positive_hit"), (True, "positive_hit")):
            group = [key for key in keys if observed_hits[key[1]] == status]
            hit_groups[name] = {
                "test_volumes": len({key[1] for key in group}),
                "independent_parents": len({key[0] for key in group}),
                "blind_iou": {method: mean_score(cases, group, "blind_iou", False)["mean"]
                              for method, cases in data.items()},
            }

    summary = {
        "design": {
            "test_volumes": SAMPLES, "independent_parents": PARENTS, "model_seeds": list(SEEDS),
            "matched_case_runs_per_arm": len(keys), "bootstrap_replicates": REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "estimator": "Mean over valid case and seed pairs within each parent, then equal-parent mean.",
            "interval": "Pointwise 95% percentile parent bootstrap, conditional on the three trained fits.",
            "paired_surface_rule": "A pair contributes only when the surface metric is defined in every arm of the contrast.",
            "effect_sign": "Positive means larger in the candidate. Lower Brier, error and distance scores are preferable.",
        },
        "methods": methods,
        "effects": effects,
        "observed_hit_groups": hit_groups,
    }
    return summary, parent_rows


def write_outputs(out_dir, summary, parent_rows):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "matched_summary.json"
    paired_path = out_dir / "matched_parent_differences.csv"
    paired_tmp = paired_path.with_suffix(".csv.tmp")
    summary_tmp = summary_path.with_suffix(".json.tmp")
    with paired_tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("effect", "metric", "parent_id", "paired_case_runs", "difference"))
        writer.writeheader()
        writer.writerows(parent_rows)
    summary_tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    paired_tmp.replace(paired_path)
    summary_tmp.replace(summary_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-csv", required=True, type=Path)
    parser.add_argument("--new-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    existing, _ = read_cases(args.original_csv, ("base_vae", "geovae", "geovae_latent"), original=True)
    added, observed_hits = read_cases(args.new_csv, ("base_vae_latent",))
    summary, parent_rows = summarize({**existing, **added}, observed_hits)
    write_outputs(args.out_dir, summary, parent_rows)
    print(f"Matched {summary['design']['matched_case_runs_per_arm']} case-seed pairs per arm over {PARENTS} parents")
    for method in METHODS:
        print(f"{method}: blind IoU {summary['methods'][method]['metrics']['blind_iou']['mean']:.6f}")
    for effect, metrics in summary["effects"].items():
        result = metrics["blind_iou"]
        print(f"{effect}: {result['mean']:+.6f} [{result['ci_low']:+.6f}, {result['ci_high']:+.6f}]")


if __name__ == "__main__":
    main()
