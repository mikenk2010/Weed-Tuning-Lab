"""Write and read data/sites.csv: one row per photo, with every site it could come from."""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .labels import Photo, read_labels
from .trace import PUBLISHED, SITES, Trace, trace

ROOT = Path(__file__).resolve().parents[2]
SITES_CSV = ROOT / "data" / "sites.csv"


@dataclass(frozen=True)
class Placed:
    photo: Photo
    visit: int
    possible: frozenset[str]

    @property
    def site(self) -> str | None:
        """The site, when only one is possible."""
        return next(iter(self.possible)) if len(self.possible) == 1 else None


def place(result: Trace) -> list[Placed]:
    return [Placed(photo, i, sites)
            for i, (visit, sites) in enumerate(zip(result.visits, result.possible, strict=True))
            for photo in visit.photos]


def write(rows: Sequence[Placed], path: Path = SITES_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["filename", "species", "visit", "possible_sites"])
        out.writerows([r.photo.name, r.photo.species, r.visit, "|".join(sorted(r.possible))]
                      for r in rows)


def read(path: Path = SITES_CSV) -> list[Placed]:
    with path.open(newline="") as f:
        return [Placed(Photo(r["filename"], r["species"]), int(r["visit"]),
                       frozenset(r["possible_sites"].split("|"))) for r in csv.DictReader(f)]


def certain_counts(rows: Iterable[Placed]) -> dict[str, Counter]:
    """Photos with one possible site, counted by species and site."""
    table: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r.site:
            table[r.photo.species][r.site] += 1
    return table


def summary(rows: Sequence[Placed]) -> str:
    table, total = certain_counts(rows), Counter(r.photo.species for r in rows)
    lines = [f"{s:15s} {sum(table[s].values()):5d} of {total[s]:5d}  "
             + ", ".join(f"{site} {table[s][site]}" for site in SITES if table[s][site])
             for s in PUBLISHED]
    return "\n".join(lines)


def main() -> None:
    """Read labels.csv from standard input and write data/sites.csv."""
    result = trace(read_labels(sys.stdin))
    rows = place(result)
    write(rows)
    print(f"{len(result.visits)} visits, pause of {result.pause_minutes} minutes\n{summary(rows)}")


if __name__ == "__main__":
    main()
