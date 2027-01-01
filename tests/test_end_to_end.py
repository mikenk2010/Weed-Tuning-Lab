"""The whole pipeline on a tiny model, then the analysis on results with a known answer."""
import json

import pandas as pd
import pytest
import torch
from test_model import SMALL, tiny

from weedsite import analyse, experiment
from weedsite.design import folds


def noise(names):
    torch.manual_seed(len(names))
    return torch.randint(0, 255, (len(names), 3, 32, 32), dtype=torch.uint8)


@pytest.mark.parametrize("method", ["head", "lora"])
def test_one_fit_is_logged_and_not_repeated(rows, tmp_path, method, capsys):
    fold = next(f for f in folds("new-site", rows, 0) if f.name == "Paluma")
    todo = [(experiment.Fit(method, "new-site", "Paluma", 0), fold)]
    args = (rows, tiny, noise, SMALL, "cpu", tmp_path)
    experiment.run(todo, *args)
    lines = [json.loads(x) for x in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    main = [x for x in lines if x["kind"] == "main"]
    assert sum(x["n"] for x in main) == len(fold.test)
    assert all(sum(x["predicted"].values()) == x["n"] for x in lines)
    assert {x["k"] for x in lines if x["kind"] == "budget"} == {0, 5, 10, 20}
    assert {x["species"] for x in lines if x["kind"] == "budget"} == {"Snake weed", "Negative"}
    capsys.readouterr()
    experiment.run(todo, *args)
    assert capsys.readouterr().out == ""


def test_the_full_grid_has_every_combination(rows):
    fits = [f for f, _ in experiment.grid(rows)]
    assert len(fits) == len(set(fits)) == 3 * 3 * (2 + 2 + 7)


def results(tmp_path):
    rows = []
    for seed in (0, 1):
        for site, new in (("Kelso", 40), ("Douglas", 60)):
            for arm, right in (("random", 90), ("other-half", 80), ("new-site", new)):
                rows.append(dict(method="lora", arm=arm, fold=site, seed=seed, kind="main", k=0,
                                 species="Parthenium", site=site, visit=1, n=100,
                                 predicted={"Parthenium": right, "Negative": 100 - right}))
            for k, right in ((0, new), (5, 70)):
                rows.append(dict(method="lora", arm="new-site", fold=site, seed=seed, kind="budget",
                                 k=k, species="Parthenium", site=site, visit=1, n=100,
                                 predicted={"Parthenium": right, "Lantana": 100 - right}))
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return analyse.load(tmp_path)


def test_drops_and_budget_match_hand_calculation(tmp_path):
    frame = results(tmp_path)
    drops = analyse.drops(frame[frame["kind"] == "main"]).set_index("from")
    assert drops.loc["random", "drop"] == pytest.approx(0.40)
    assert drops.loc["other-half", "drop"] == pytest.approx(0.30)
    assert drops.loc["random", ["low", "high"]].tolist() == pytest.approx([0.30, 0.50])
    assert drops["tests_worse"].tolist() == [2, 2]
    curve = analyse.budget(frame).set_index("k")["mean"]
    assert curve.tolist() == pytest.approx([0.50, 0.70])


def test_missing_results_are_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="make main"):
        analyse.load(tmp_path)


def test_recall_averages_seeds_not_photos():
    frame = pd.DataFrame([dict(seed=0, species="a", right=1, n=1),
                          dict(seed=1, species="a", right=0, n=99)])
    assert analyse.recall(frame, ["species"])["recall"].item() == 0.5
