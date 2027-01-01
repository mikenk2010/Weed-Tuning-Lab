"""Which photos train and test each model.

Three ways of splitting the same photos, each asking more of the model than the last:
  random    a shuffled half of every species, as the published benchmark does
  other-half  the earlier or later half of each shoot, so near-identical frames are not shared
  new-site  every photo that could be from the test site is removed from training
"""
from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .labels import NEGATIVE
from .sites import Placed
from .trace import PUBLISHED, SITES

CLASSES = tuple(PUBLISHED)
ARMS = ("random", "other-half", "new-site")
PER_SPECIES = 130      # every arm trains on this many photos per weed, so size is not a factor
NEGATIVE_RATIO = 3
MIN_TEST = 30


@dataclass(frozen=True)
class Cell:
    """One weed at one test site."""

    species: str
    site: str


@dataclass(frozen=True)
class Fold:
    arm: str
    name: str
    pool: tuple[Placed, ...]
    test: tuple[Placed, ...]


def cells(rows: Sequence[Placed]) -> list[Cell]:
    """Weeds with enough certain photos at a site, and enough elsewhere to learn from."""
    out = []
    for species in CLASSES:
        of = [r for r in rows if r.photo.species == species]
        for site in SITES:
            here = sum(r.site == site for r in of)
            elsewhere = sum(site not in r.possible for r in of)
            if species != NEGATIVE and here >= MIN_TEST and elsewhere >= PER_SPECIES:
                out.append(Cell(species, site))
    return out


def scored(rows: Iterable[Placed], targets: Sequence[Cell]) -> list[Placed]:
    """Photos that count towards the result: the target cells and certain no-weed photos."""
    wanted, sites = {(c.species, c.site) for c in targets}, {c.site for c in targets}
    return [r for r in rows if (r.photo.species, r.site) in wanted
            or (r.photo.species == NEGATIVE and r.site in sites)]


def _halves(groups: Iterable[list[Placed]]) -> tuple[list[Placed], list[Placed]]:
    first, second = [], []
    for group in groups:
        middle = len(group) // 2
        first += group[:middle]
        second += group[middle:]
    return first, second


def folds(arm: str, rows: Sequence[Placed], seed: int) -> list[Fold]:
    targets = cells(rows)
    if arm == "new-site":
        sites = [s for s in SITES if any(c.site == s for c in targets)]
        return [Fold(arm, s, tuple(r for r in rows if s not in r.possible),
                     tuple(r for r in scored(rows, targets) if r.site == s)) for s in sites]
    groups: dict[tuple, list[Placed]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.photo.name):
        groups[(r.photo.species,) if arm == "random" else (r.photo.species, r.possible)].append(r)
    if arm == "random":
        rng = random.Random(seed)
        groups = {k: rng.sample(v, len(v)) for k, v in groups.items()}
    elif arm != "other-half":
        raise ValueError(f"unknown arm: {arm}")
    a, b = _halves(groups.values())
    return [Fold(arm, "first", tuple(a), tuple(scored(b, targets))),
            Fold(arm, "second", tuple(b), tuple(scored(a, targets)))]


def training_set(pool: Sequence[Placed], seed: int) -> list[Placed]:
    """The same number of photos per weed in every arm, and three times as many without a weed."""
    rng, out = random.Random(seed), []
    for species in CLASSES:
        of = [r for r in pool if r.photo.species == species]
        size = PER_SPECIES * (NEGATIVE_RATIO if species == NEGATIVE else 1)
        out += rng.sample(of, min(size, len(of)))
    return out


def few_from_site(rows: Sequence[Placed], site: str, k: int, seed: int
                  ) -> tuple[list[Placed], list[Placed]]:
    """k labelled photos per class from the first half of a site's shoot, and the second half.

    A class with fewer than k photos in its first half is left out of both lists.
    """
    rng, few, rest = random.Random(seed), [], []
    for species in CLASSES:
        of = sorted((r for r in rows if r.photo.species == species and r.site == site),
                    key=lambda r: r.photo.name)
        first, second = _halves([of])
        if len(first) >= max(k, 1):
            few += rng.sample(first, k)
            rest += second
    return few, rest
