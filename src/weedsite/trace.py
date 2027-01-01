"""Work out where each DeepWeeds photo was taken.

The dataset gives no location per photo, but the paper publishes a species-by-site count table. If
each visit happened at one site, only some assignments of visits to sites add up to that table.
This module finds every site each visit could have, so later steps can use only the certain ones.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .labels import NEGATIVE, Photo, Visit, visits

SITES = ("Black River", "Charters Towers", "Cluden", "Douglas", "Hervey Range", "Kelso",
         "McKinlay", "Paluma")
# Table 1 of Olsen et al. (2019), https://arxiv.org/abs/1810.05726
PUBLISHED = {
    "Chinee apple": (0, 0, 0, 718, 340, 20, 0, 47),
    "Lantana": (0, 0, 0, 9, 0, 0, 0, 1055),
    "Parkinsonia": (0, 0, 1031, 0, 0, 0, 0, 0),
    "Parthenium": (0, 246, 0, 0, 0, 776, 0, 0),
    "Prickly acacia": (0, 0, 132, 1, 0, 0, 929, 0),
    "Rubber vine": (0, 188, 1, 815, 0, 5, 0, 0),
    "Siam weed": (1072, 0, 0, 0, 0, 0, 0, 2),
    "Snake weed": (10, 0, 0, 928, 1, 34, 0, 43),
    "Negative": (1200, 605, 1234, 2606, 471, 893, 943, 1154),
}
# No visit explains the 5 Rubber vine photos listed at Kelso. Without them the 13 September 2017
# visits are 5 photos over the Charters Towers count, so they are counted there. See the README.
ADJUSTED = {**PUBLISHED, "Rubber vine": (0, 193, 1, 815, 0, 0, 0, 0)}
PAUSES = (60, 40, 30, 20)


@dataclass(frozen=True)
class Trace:
    pause_minutes: float
    visits: tuple[Visit, ...]
    possible: tuple[frozenset[str], ...]


def allowed(visit: Visit, table: Mapping[str, Sequence[int]]) -> list[int]:
    """Sites whose published counts could hold this whole visit."""
    return [j for j in range(len(SITES))
            if all(table[s][j] >= n for s, n in visit.counts.items())]


def split_impossible(found: Sequence[Visit], table: Mapping[str, Sequence[int]]) -> list[Visit]:
    """Split a visit by species when no single site could hold it: two teams were out at once."""
    out: list[Visit] = []
    for visit in found:
        if allowed(visit, table):
            out.append(visit)
        else:
            out.extend(Visit(tuple(p for p in visit.photos if p.species == s))
                       for s in sorted(visit.counts))
    return out


class _Problem:
    """Each visit gets exactly one site, and every cell of the table must add up exactly."""

    def __init__(self, found: Sequence[Visit], table: Mapping[str, Sequence[int]]):
        self.n, self.width = len(found), len(SITES)
        species = list(table)
        rows = self.n + len(species) * self.width
        matrix, self.target = lil_matrix((rows, self.n * self.width)), np.zeros(rows)
        self.upper = np.zeros(self.n * self.width)
        for i, visit in enumerate(found):
            matrix[i, i * self.width:(i + 1) * self.width] = 1
            self.target[i] = 1
            for j in allowed(visit, table):
                self.upper[i * self.width + j] = 1
            for name, count in visit.counts.items():
                row = self.n + species.index(name) * self.width
                for j in range(self.width):
                    matrix[row + j, i * self.width + j] = count
        for k, name in enumerate(species):
            start = self.n + k * self.width
            self.target[start:start + self.width] = table[name]
        self.matrix = matrix.tocsr()

    def solve(self, forced: int | None = None, seconds: float = 10) -> np.ndarray | None:
        """One valid assignment, or None if there is none. Running out of time is an error."""
        lower = np.zeros(len(self.upper))
        if forced is not None:
            lower[forced] = 1
        result = milp(np.zeros(len(self.upper)), integrality=np.ones(len(self.upper)),
                      constraints=LinearConstraint(self.matrix, self.target, self.target),
                      bounds=Bounds(lower, self.upper), options={"time_limit": seconds})
        if result.status == 2:
            return None
        if result.status != 0:
            raise TimeoutError(f"the solver stopped early: {result.message}")
        return result.x.round().astype(int)


def trace(photos: Sequence[Photo], table: Mapping[str, Sequence[int]] = ADJUSTED) -> Trace:
    """Use the longest pause that fits the table exactly, then list every possible site."""
    for pause in PAUSES:
        found = split_impossible(visits(photos, pause), table)
        problem = _Problem(found, table)
        first = problem.solve()
        if first is not None:
            return Trace(pause, tuple(found), _possible(problem, first))
    raise ValueError("no way of splitting the photos into visits matches the published table")


def _possible(problem: _Problem, first: np.ndarray) -> tuple[frozenset[str], ...]:
    """Every site each visit takes in at least one exact solution."""
    seen = first.astype(bool)
    for k in np.flatnonzero(problem.upper):
        if seen[k]:
            continue
        solution = problem.solve(forced=int(k))
        if solution is not None:
            seen |= solution.astype(bool)
    grid = seen.reshape(problem.n, problem.width)
    return tuple(frozenset(SITES[j] for j in np.flatnonzero(row)) for row in grid)


def site_only_accuracy(table: Mapping[str, Sequence[int]] = PUBLISHED) -> float:
    """Share of weed photos named correctly by always guessing the commonest weed at the site."""
    weeds = np.array([counts for name, counts in table.items() if name != NEGATIVE])
    return float(weeds.max(axis=0).sum() / weeds.sum())
