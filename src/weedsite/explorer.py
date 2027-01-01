"""Write docs/explorer.html, a self-contained page for browsing the traced visits."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from .sites import ROOT, Placed, read
from .trace import SITES

TEMPLATE = Path(__file__).with_name("explorer.html")


def page(rows: Sequence[Placed]) -> str:
    groups: dict[int, list[Placed]] = defaultdict(list)
    for r in rows:
        groups[r.visit].append(r)
    visits = [{"start": g[0].photo.taken.isoformat(timespec="minutes"),
               "counts": dict(Counter(r.photo.species for r in g)),
               "sites": [s for s in SITES if s in g[0].possible]} for g in groups.values()]
    return (TEMPLATE.read_text().replace("__SITES__", json.dumps(SITES))
            .replace("__VISITS__", json.dumps(visits)))


if __name__ == "__main__":
    (ROOT / "docs" / "explorer.html").write_text(page(read()))
