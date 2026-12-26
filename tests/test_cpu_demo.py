"""Small-model tests. Lightweight CI runs without installing PyTorch."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from examples.cpu_demo import prepare_data
from models.ctgtrec import CTGTRec
from utils.configurator import Config
from utils.dataloader import TrainDataLoader
from utils.dataset import RecDataset


ROOT = Path(__file__).resolve().parents[1]


def test_cpu_demo(tmp_path: Path) -> None:
    output = tmp_path / "demo run"
    subprocess.run(
        [sys.executable, "-m", "examples.cpu_demo", "--output", str(output)],
        cwd=ROOT,
        check=True,
        timeout=120,
    )
    folder = output / "results" / "ctgtrec" / "synthetic" / "combo_000"
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert report["dataset"] == "synthetic"
    runs = report["seed_runs"]
    assert [run["seed"] for run in runs] == [999, 2024, 3407]
    interactions = pd.read_csv(
        output / "data" / "synthetic" / "synthetic_temporal.inter", sep="\t"
    )
    assert interactions.x_label.value_counts().to_dict() == {0: 48, 1: 8, 2: 8}
    history = interactions[interactions.x_label == 0].groupby("userID").itemID.agg(set)
    targets = interactions[interactions.x_label == 2].set_index("userID").itemID

    for index, run in enumerate(runs):
        checkpoint = Path(run["checkpoint_file"])
        assert checkpoint.parent == output / "saved"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["seed"] == run["seed"]
        assert saved["best_epoch"] == run["best_epoch"] in (0, 1)
        assert saved["best_valid_score"] == run["validation"]["recall@20"]

        # Independently score the exported rankings. Each user has one target.
        (ranking,) = (output / "rankings").glob(f"*-idx{index}-top20-*.csv")
        rows = pd.read_csv(ranking, sep="\t").set_index("id")
        assert sorted(rows.index) == list(range(8))
        ranks = []
        for user, row in rows.iterrows():
            items = row.tolist()
            assert len(set(items)) == len(items) == 20
            assert set(items).issubset(range(32))
            assert set(items).isdisjoint(history[user])
            target = targets[user]
            ranks.append(items.index(target) + 1 if target in items else math.inf)

        for k in (10, 20):
            hits = [rank for rank in ranks if rank <= k]
            ndcg = sum(1 / math.log2(rank + 1) for rank in hits) / len(ranks)
            assert run["test"][f"recall@{k}"] == len(hits) / len(ranks)
            assert run["test"][f"ndcg@{k}"] == pytest.approx(ndcg)

    for split in ("validation", "test"):
        for key, stats in report[split].items():
            values = [run[split][key] for run in runs]
            assert stats["num_seeds"] == len(runs)
            assert stats["mean"] == pytest.approx(statistics.mean(values))
            assert stats["sample_std"] == pytest.approx(statistics.stdev(values))


def test_no_negative_candidate_fails_before_sampling(tmp_path: Path) -> None:
    config = Config("CTGTRec", "synthetic", {"data_path": tmp_path})
    folder = tmp_path / "synthetic"
    folder.mkdir()
    (folder / config["inter_file_name"]).write_text(
        "userID\titemID\tx_label\n0\t0\t0\n0\t1\t0\n1\t1\t0\n",
        encoding="utf-8",
    )
    data = RecDataset(config)
    with pytest.raises(ValueError, match="Cannot sample a negative for user 0"):
        TrainDataLoader(config, data)

    config["use_neg_sampling"] = False
    assert len(TrainDataLoader(config, data)) == 3


def test_trend_reader_respects_train_split(tmp_path: Path) -> None:
    prepare_data(tmp_path)
    config = Config("CTGTRec", "synthetic", {"data_path": tmp_path})
    train, _, _ = RecDataset(config).split()
    model = CTGTRec(config, TrainDataLoader(config, train))
    path = tmp_path / "synthetic" / config["inter_file_name"]
    frame = pd.read_csv(path, sep="\t")
    # Changing every held-out timestamp must leave the trend unchanged.
    frame.loc[frame.x_label != 0, "timestamp"] += 10000
    frame.to_csv(path, sep="\t", index=False)
    trend, metadata = model._build_item_trend()
    assert metadata["train_interactions"] == 48
    torch.testing.assert_close(torch.from_numpy(trend), model.item_trend)

    for column in ("x_label", "itemID"):
        invalid = frame.astype({column: float})
        invalid.loc[0, column] = 0.5
        invalid.to_csv(path, sep="\t", index=False)
        with pytest.raises(ValueError, match="Invalid itemID, timestamp, or x_label"):
            model._build_item_trend()
