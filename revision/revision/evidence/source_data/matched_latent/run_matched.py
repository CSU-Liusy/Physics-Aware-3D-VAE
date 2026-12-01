"""Add matched latent-only refinement to the original Basic VAE checkpoints."""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


SEEDS = (11, 23, 37)
METHOD = "base_vae_latent"
MANIFEST_SHA256 = "48ec0924b76a1cca26715bb77566646dacb5fe9a3252471f8e4690aae8e01030"
OBSERVATIONS = {"num_holes": 8, "samples_per_hole": 12, "mask_seed": 42,
                "heldout_holes": 4, "noise_rate": 0.0}
ADAPTATION = {"mode": "latent", "steps": 25, "lr": 0.03, "prior_weight": 0.01,
              "project_observed": False}
CANDIDATES = tuple(i / 20 for i in range(1, 20))


def require_formal_split(dataset):
    counts = Counter(row["parent_id"] for row in dataset.entries)
    if len(dataset) != 750 or len(counts) != 150 or set(counts.values()) != {5}:
        raise ValueError(f"Unexpected {dataset.split} cohort. Expected 150 parents with five variants each.")


def checked_case(dataset, row, sha256_file):
    root = Path(dataset.manifest_path).parent.resolve()
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root) or sha256_file(path) != row["sha256"]:
        raise ValueError(f"Frozen grid checksum differs for {row['sample_id']}")
    case = dataset.get_case(row["sample_id"])
    if int(case["observed_mask"].sum()) != 96 or int(case["hidden_mask"].sum()) != 48:
        raise ValueError(f"Unexpected mask sizes for {row['sample_id']}")
    return case


def read_prediction(path, digest_path, shape, sha256_file):
    if not path.is_file() or not digest_path.is_file():
        return None
    if sha256_file(path) != digest_path.read_text(encoding="ascii").strip():
        return None
    probability = np.load(path, allow_pickle=False)
    if (probability.dtype != np.float32 or probability.shape != shape
            or not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1))):
        return None
    return probability


def predict(model, case, prediction_path, adapt, torch, sha256_file):
    digest_path = prediction_path.with_suffix(".sha256")
    shape = tuple(case["target"].shape)
    cached = read_prediction(prediction_path, digest_path, shape, sha256_file)
    if cached is not None:
        return cached

    sample_id = case["metadata"]["sample_id"]
    seed_input = f"{OBSERVATIONS['mask_seed']}:{sample_id}:geovae_latent".encode()
    case_seed = int(hashlib.sha256(seed_input).hexdigest()[:8], 16)
    obs = torch.from_numpy(case["obs"]).unsqueeze(0)
    result, _ = adapt(model, obs, seed=case_seed, **ADAPTATION)
    probability = result.detach().cpu().squeeze(0).numpy().astype(np.float32)
    if (probability.shape != shape or
            not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1))):
        raise ValueError(f"Invalid prediction for {sample_id}")

    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    staging = prediction_path.with_suffix(".npy.tmp")
    with staging.open("wb") as stream:
        np.save(stream, probability, allow_pickle=False)
    os.replace(staging, prediction_path)
    digest_staging = digest_path.with_suffix(".tmp")
    digest_staging.write_text(sha256_file(prediction_path) + "\n", encoding="ascii")
    os.replace(digest_staging, digest_path)
    return probability


def validation_curve(probability, case):
    blind = ~case["observed_mask"]
    truth = case["target"][blind] >= 0.5
    values = probability[blind]
    thresholds = np.asarray(CANDIDATES, dtype=np.float32)
    predicted = len(values) - np.searchsorted(np.sort(values), thresholds, side="left")
    positives = np.sort(values[truth])
    intersection = len(positives) - np.searchsorted(positives, thresholds, side="left")
    union = predicted + int(truth.sum()) - intersection
    return np.divide(intersection, union, out=np.ones_like(union, dtype=np.float64), where=union > 0)


def freeze_threshold(parent_scores):
    if len(parent_scores) != 150 or any(len(rows) != 15 for rows in parent_scores.values()):
        raise ValueError("Threshold selection requires every validation variant and seed")
    per_parent = [np.mean(parent_scores[parent], axis=0) for parent in sorted(parent_scores)]
    means = np.mean(per_parent, axis=0)
    winner = min(range(len(CANDIDATES)),
                 key=lambda i: (-float(means[i]), abs(CANDIDATES[i] - 0.5), CANDIDATES[i]))
    return {"threshold": CANDIDATES[winner], "candidates": CANDIDATES,
            "validation_mean_blind_iou": means.tolist(), "seeds": SEEDS,
            "samples": 750, "parents": 150}


def write_case_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def evaluate(args):
    # This is an analysis of a separate output tree using the archived implementation.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.reference_dir.resolve()))
    import torch
    from experiment_data import ProtocolDataset
    from model import adapt_to_observation
    from repro_metrics import volume_metrics
    from repro_pipeline import (_load_checked_model, environment_info, load_config, save_json,
                                select_device, sha256_file, source_hash)
    from revision_numerics import configure_evaluation

    configure_evaluation(phase="base_vae_matched_latent")
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    config_path = args.config or args.manifest.with_name("evaluation_config.yaml")
    config = load_config(config_path)
    manifest_sha = sha256_file(args.manifest)
    if manifest_sha != MANIFEST_SHA256:
        raise ValueError("This comparison requires the original frozen 5,000-grid manifest")
    checkpoint_paths = {seed: args.models_dir / f"seed{seed}" / "best.pt" for seed in SEEDS}
    identity = {
        "schema": 1, "script_sha256": sha256_file(Path(__file__)),
        "reference_source_sha256": source_hash(), "manifest_sha256": manifest_sha,
        "training_config_sha256": sha256_file(config_path),
        "checkpoints_sha256": {str(seed): sha256_file(path) for seed, path in checkpoint_paths.items()},
        "observations": OBSERVATIONS, "optimization": ADAPTATION,
        "device": str(device), "environment": environment_info(),
    }
    identity_path = args.out_dir / "run_identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Existing predictions have a different run identity. Use a new output directory.")
    else:
        if (args.out_dir / "predictions").exists():
            raise ValueError("Prediction cache exists without a verified run identity")
        save_json(identity_path, identity)

    threshold = None
    rows = []
    for split in ("val", "test"):
        dataset = ProtocolDataset(str(args.manifest), split, **OBSERVATIONS)
        require_formal_split(dataset)
        parent_scores = defaultdict(list)
        for seed, checkpoint in checkpoint_paths.items():
            model, _ = _load_checked_model("base_vae", str(checkpoint), manifest_sha, config, seed, device)
            for index, case_row in enumerate(dataset.entries, start=1):
                sample_id, parent = case_row["sample_id"], case_row["parent_id"]
                case = checked_case(dataset, case_row, sha256_file)
                path = args.out_dir / "predictions" / split / f"seed{seed}" / f"{sample_id}.npy"
                probability = predict(model, case, path, adapt_to_observation, torch, sha256_file)
                if split == "val":
                    parent_scores[parent].append(validation_curve(probability, case))
                else:
                    mask = case["observed_mask"]
                    target = case["target"]
                    stats = volume_metrics(probability, target, mask, threshold=threshold,
                                           hidden_mask=case["hidden_mask"].copy())
                    observed = target[mask] >= 0.5
                    rows.append({
                        "sample_id": sample_id, "parent_id": parent, "method": METHOD, "seed": seed,
                        "mask_seed": OBSERVATIONS["mask_seed"], "threshold_used": threshold,
                        **stats,
                        "observed_hit": int(np.any(observed)),
                        "observed_error_0p5": float(np.mean((probability[mask] >= 0.5) != observed)),
                        "prediction_sha256": path.with_suffix(".sha256").read_text(encoding="ascii").strip(),
                    })
                if index % 50 == 0:
                    print(f"{split} seed {seed}: {index}/{len(dataset)}", flush=True)
            del model
        if split == "val":
            resolved = freeze_threshold(parent_scores)
            save_json(args.out_dir / "threshold.json", resolved)
            threshold = resolved["threshold"]
            print(f"Validation-frozen occupancy threshold: {threshold:.2f}", flush=True)
    if len(rows) != 2250:
        raise ValueError("Incomplete test. Expected 2,250 sample-seed rows across three seeds.")
    result_path = args.out_dir / "per_case.csv"
    write_case_csv(result_path, rows)
    print(result_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True,
                        help="Directory with seed11/best.pt, seed23/best.pt and seed37/best.pt for Basic VAE")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Original evaluation YAML, default alongside manifest")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
