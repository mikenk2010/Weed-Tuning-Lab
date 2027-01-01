"""Read the DeepWeeds label list and group its photos into visits."""
from __future__ import annotations

import csv
import datetime as dt
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

NEGATIVE = "Negative"


@dataclass(frozen=True)
class Photo:
    name: str
    species: str

    @property
    def taken(self) -> dt.datetime:
        """File names are YYYYMMDD-HHMMSS-camera.jpg."""
        return dt.datetime.strptime(self.name[:15], "%Y%m%d-%H%M%S")


@dataclass(frozen=True)
class Visit:
    """A run of photos with no long pause, taken to be one site."""

    photos: tuple[Photo, ...]

    @property
    def start(self) -> dt.datetime:
        return self.photos[0].taken

    @property
    def counts(self) -> Counter:
        return Counter(p.species for p in self.photos)


def read_labels(lines: Iterable[str]) -> list[Photo]:
    photos = [Photo(r["Filename"], r["Species"].replace("Negatives", NEGATIVE))
              for r in csv.DictReader(lines)]
    if not photos:
        raise ValueError("the label list is empty")
    if len({p.name for p in photos}) != len(photos):
        raise ValueError("the label list repeats a file name")
    return sorted(photos, key=lambda p: p.name)


def visits(photos: Sequence[Photo], pause_minutes: float) -> list[Visit]:
    """Split the photos wherever the day changes or the cameras pause for too long."""
    groups: list[list[Photo]] = []
    for photo in sorted(photos, key=lambda p: p.name):
        last = groups[-1][-1].taken if groups else None
        pause = dt.timedelta(minutes=pause_minutes)
        is_new = (last is None or photo.taken.date() != last.date()
                  or photo.taken - last > pause)
        if is_new:
            groups.append([photo])
        else:
            groups[-1].append(photo)
    return [Visit(tuple(g)) for g in groups]
