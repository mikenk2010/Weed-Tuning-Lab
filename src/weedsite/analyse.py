"""Turn the logged predictions into recall, new-site drop and label-budget tables."""
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .design import ARMS
from .labels import NEGATIVE
from .model import METHODS
from .sites import ROOT

KEYS = ["method", "arm", "species", "site"]


def load(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no results in {folder}; run `make main` first")
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    frame = pd.DataFrame(rows)
    right = [p.get(s, 0) for p, s in zip(frame["predicted"], frame["species"], strict=True)]
    return frame.assign(right=right).drop(columns="predicted")


def recall(frame: pd.DataFrame, keys: Iterable[str] = KEYS) -> pd.DataFrame:
    """Share of photos named correctly, averaged over seeds. For no-weed photos, the false alarms
    are one minus this."""
    keys = list(keys)
    by_seed = frame.groupby([*keys, "seed"])[["right", "n"]].sum()
    share = by_seed["right"] / by_seed["n"]
    return share.groupby(level=keys).mean().rename("recall").reset_index()


def interval(values: np.ndarray, draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% interval for a mean, resampling the weed-at-site tests."""
    picks = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.percentile(np.asarray(values)[picks].mean(1), [2.5, 97.5])
    return float(low), float(high)


def drops(main: pd.DataFrame) -> pd.DataFrame:
    """For each method, how much recall falls from each easier split to a new site."""
    weeds = recall(main[main["species"] != NEGATIVE])
    wide = weeds.pivot_table(index=["method", "species", "site"], columns="arm", values="recall")
    out = []
    for method in [m for m in METHODS if m in wide.index.get_level_values("method")]:
        for arm in [a for a in ARMS[:-1] if a in wide]:
            drop = (wide.loc[method, arm] - wide.loc[method, ARMS[-1]]).dropna()
            low, high = interval(drop.to_numpy())
            out.append({"method": method, "from": arm, "tests": len(drop), "drop": drop.mean(),
                        "low": low, "high": high, "tests_worse": int((drop > 0).sum())})
    return pd.DataFrame(out)


def budget(frame: pd.DataFrame) -> pd.DataFrame:
    """Recall by number of new-site photos, over the tests that reach the largest number."""
    weeds = frame[(frame["kind"] == "budget") & (frame["species"] != NEGATIVE)]
    each = recall(weeds, ["method", "k", "species", "site"])
    most = each.loc[each["k"] == each["k"].max(), ["species", "site"]].drop_duplicates()
    kept = each.merge(most, on=["species", "site"])
    return kept.groupby(["method", "k"])["recall"].agg(["mean", "count"]).reset_index()


def main() -> None:
    folder = ROOT / "results" / "main"
    frame = load(folder)
    main_rows = frame[frame["kind"] == "main"]
    tables = {"recall": recall(main_rows), "drops": drops(main_rows), "budget": budget(frame)}
    for name, table in tables.items():
        table.round(4).to_csv(ROOT / "results" / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
