"""Train and score every model in the grid. One JSON line per test visit. Resumable."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch

from .design import (
    ARMS,
    CLASSES,
    PER_SPECIES,
    Fold,
    cells,
    few_from_site,
    folds,
    scored,
    training_set,
)
from .labels import NEGATIVE
from .model import (
    BACKBONE,
    METHODS,
    REVISION,
    Classifier,
    Loader,
    Settings,
    embed,
    fit_head,
    load_photos,
    trainable,
    tune,
)
from .sites import ROOT, Placed, read

BUDGETS = (0, 5, 10, 20, 40)
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Fit:
    method: str
    arm: str
    fold: str
    seed: int

    def path(self, out: Path) -> Path:
        return out / f"{self.method}_{self.arm}_{self.fold.replace(' ', '-')}_{self.seed}.jsonl"


def label(rows: Iterable[Placed]) -> torch.Tensor:
    return torch.tensor([CLASSES.index(r.photo.species) for r in rows])


def names(rows: Iterable[Placed]) -> list[str]:
    return [r.photo.name for r in rows]


def tally(rows: Sequence[Placed], predicted: torch.Tensor, **extra) -> list[dict]:
    """What the model said, counted for each weed in each test visit."""
    groups: dict[tuple, Counter] = defaultdict(Counter)
    for r, p in zip(rows, predicted.tolist(), strict=True):
        groups[r.photo.species, r.site, r.visit][CLASSES[p]] += 1
    return [{**extra, "species": s, "site": site, "visit": v, "n": sum(c.values()),
             "predicted": dict(c)} for (s, site, v), c in groups.items()]


def run_fit(fit: Fit, fold: Fold, rows: Sequence[Placed], backbone: Callable, load: Loader,
            settings: Settings, device: str) -> tuple[list[dict], dict]:
    torch.manual_seed(fit.seed)
    train, started = training_set(fold.pool, fit.seed), time.time()
    model = Classifier(backbone(), fit.method, len(CLASSES), settings.rank)
    y = label(train)
    info = {"trainable": trainable(model), "train_photos": len(train)}
    if fit.method != "head":
        info["loss"] = tune(model, load, names(train), y.tolist(), settings, fit.seed, device)
    see = partial(embed, model, load, settings=settings, device=device)
    x = see(names(train))
    seen = torch.tensor([c in {r.photo.species for r in train} for c in CLASSES])
    test = see(names(fold.test))
    if fit.method == "head":
        predicted = fit_head(x, y, len(CLASSES))(test)
    else:
        with torch.no_grad():
            predicted = model.head.cpu()(test).masked_fill(~seen, -1e9).argmax(1)
    out = tally(fold.test, predicted, kind="main", k=0)
    if fit.arm == "new-site":
        out += budget_curve(fit, rows, x, y, see)
    return out, {**info, "seconds": round(time.time() - started, 1)}


def budget_curve(fit: Fit, rows: Sequence[Placed], x: torch.Tensor, y: torch.Tensor,
                 see: Callable[[Sequence[str]], torch.Tensor]) -> list[dict]:
    """Refit only the head after adding k labelled photos per class from the new site.

    Only the target weeds are scored. A weed found nowhere else is unknown until it is labelled, so
    counting it would make a few photos look far more useful than they are.
    """
    out, targets = [], cells(rows)
    for k in BUDGETS:
        few, rest = few_from_site(rows, fit.fold, k, fit.seed)
        rest = scored(rest, targets)
        if all(r.photo.species == NEGATIVE for r in rest):
            continue
        # The few new photos of a class count as much as all of its old ones.
        weight = torch.cat([torch.ones(len(y)), torch.full((len(few),), PER_SPECIES / max(k, 1))])
        both = torch.cat([x, see(names(few))]) if few else x
        predict = fit_head(both, torch.cat([y, label(few)]) if few else y, len(CLASSES), weight)
        out += tally(rest, predict(see(names(rest))), kind="budget", k=k)
    return out


def grid(rows: Sequence[Placed], methods: Sequence[str] = METHODS, arms: Sequence[str] = ARMS,
         seeds: Sequence[int] = SEEDS) -> list[tuple[Fit, Fold]]:
    return [(Fit(m, a, f.name, s), f)
            for s in seeds for a in arms for f in folds(a, rows, s) for m in methods]


def run(todo: Sequence[tuple[Fit, Fold]], rows: Sequence[Placed], backbone: Callable, load: Loader,
        settings: Settings, device: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for i, (fit, fold) in enumerate(todo, 1):
        path = fit.path(out)
        if path.exists():
            continue
        results, info = run_fit(fit, fold, rows, backbone, load, settings, device)
        part = path.with_suffix(".part")     # a half-written file never looks finished
        part.write_text("".join(json.dumps({**asdict(fit), **info, **r}) + "\n" for r in results))
        part.rename(path)
        print(f"{i}/{len(todo)} {path.stem} {info}", flush=True)


def pretrained():
    from transformers import AutoModel
    return AutoModel.from_pretrained(BACKBONE, revision=REVISION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "raw" / "images")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "main")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--steps", type=int, default=Settings.steps)
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f"no photos in {args.images}; run `make data` first")
    rows = read()
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    run(grid(rows, args.methods, seeds=args.seeds), rows, pretrained,
        partial(load_photos, args.images), Settings(steps=args.steps), device, args.out)


if __name__ == "__main__":
    main()
