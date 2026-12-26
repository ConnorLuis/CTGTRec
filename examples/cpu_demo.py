"""Run a small CTGTRec experiment with no external data or GPU."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.build_continuous_time_adj import process_dataset as build_graph
from preprocessing.build_temporal_split_inter import process_dataset as split_data
from src.main import main as train


def prepare_data(root: Path) -> None:
    """Create two modalities and eight distinct interactions per user."""
    folder = root / "synthetic"
    folder.mkdir(parents=True)
    # Offset adjacent histories by four items. Each of the 32 items occurs
    # in training, and each user has 26 unseen candidates for ranking at 20.
    records = [
        (user, (4 * user + step) % 32, 1.0, 10 * step + user, 0)
        for user in range(8)
        for step in range(8)
    ]
    frame = pd.DataFrame(
        records, columns=["userID", "itemID", "rating", "timestamp", "x_label"]
    )
    frame.to_csv(folder / "synthetic.inter", sep="\t", index=False)
    rng = np.random.default_rng(42)
    for name, width in (("image", 16), ("text", 8)):
        features = rng.standard_normal((32, width)).astype(np.float32)
        np.save(folder / f"{name}_feat.npy", features)

    split_data(root, "synthetic", ".inter", "_temporal.inter", overwrite=False)
    build_graph(
        data_root=root,
        dataset="synthetic",
        input_suffix="_temporal.inter",
        output_dir_name="continuous_time_adj",
        taus=[0.3],
        epsilon=1e-12,
        separator="\t",
        save_edge_values=False,
        overwrite=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        help="New directory for all artifacts (default: a fresh folder in results/).",
    )
    args = parser.parse_args()
    output = args.output or Path("results") / datetime.now().strftime(
        "cpu-demo-%Y%m%d-%H%M%S-%f"
    )
    output = output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"{output} already exists. Choose a new --output directory.")

    prepare_data(output / "data")
    # Use the same entry point, config loader, trainer and evaluator as the
    # benchmark runs. Quote paths for the CLI's YAML override parser.
    options = [
        "--model", "CTGTRec",
        "--dataset", "synthetic",
        "--cpu",
        "--omp-num-threads", "1",
    ]
    for key, directory in (
        ("data_path", "data"),
        ("log_dir", "logs"),
        ("checkpoint_dir", "saved"),
        ("recommend_topk", "rankings"),
        ("result_dir", "results"),
    ):
        options.extend(["--set", f"{key}={json.dumps(str(output / directory))}"])
    train(options)

    summary = output / "results" / "ctgtrec" / "synthetic" / "combo_000" / "summary.json"
    report = json.loads(summary.read_text(encoding="utf-8"))
    print(f"\nCPU demo complete: {len(report['seed_runs'])} seeds on synthetic data.")
    print(f"Metrics: {summary}")
    print(f"Top-20 recommendations: {output / 'rankings'}")


if __name__ == "__main__":
    main()
