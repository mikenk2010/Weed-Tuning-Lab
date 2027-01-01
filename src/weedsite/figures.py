"""Draw the README charts from the published counts and the traced sites."""
from __future__ import annotations

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from PIL import Image

from .design import cells
from .labels import NEGATIVE
from .sites import ROOT, certain_counts, read
from .trace import PUBLISHED, SITES, site_only_accuracy

OUT = ROOT / "docs" / "figures"
IMAGES = ROOT / "data" / "raw" / "images"
INK, SOFT, LINE, BLUE, GREY = "#191919", "#666666", "#e7e7e7", "#257de0", "#d5d3cc"
RAMP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
WEEDS = [s for s in PUBLISHED if s != NEGATIVE]
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.edgecolor": LINE, "figure.facecolor": "white"})


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dpi = 150 if name.endswith("jpg") else 180
    fig.savefig(OUT / name, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _title(fig: plt.Figure, title: str, note: str) -> None:
    fig.text(0.0, 1.07, title, fontsize=15, fontweight="bold", transform=fig.transFigure)
    fig.text(0.0, 1.015, note, fontsize=11, color=SOFT, transform=fig.transFigure)


def weed_by_site() -> None:
    """Photos of each weed at each site, as published."""
    order = ["Siam weed", "Parkinsonia", "Lantana", "Prickly acacia", "Parthenium", "Rubber vine",
             "Snake weed", "Chinee apple"]
    sites = ["Black River", "Cluden", "Paluma", "McKinlay", "Kelso", "Charters Towers", "Douglas",
             "Hervey Range"]
    counts = np.array([[PUBLISHED[w][SITES.index(s)] for s in sites] for w in order])
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    shown = np.ma.masked_equal(counts, 0)
    ax.pcolormesh(shown, cmap=RAMP, norm=LogNorm(1, 1100), edgecolor="white", linewidth=2)
    for (i, j), n in np.ndenumerate(counts):
        ax.text(j + 0.5, i + 0.5, f"{n:,}" if n else "·", ha="center", va="center",
                color="white" if n > 100 else (INK if n else "#b5b3ac"))
    ax.set_xticks(np.arange(len(sites)) + 0.5, [s.replace(" ", "\n", 1) for s in sites])
    ax.set_yticks(np.arange(len(order)) + 0.5, order)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    _title(fig, "Each weed was photographed mostly at one or two sites",
           f"Photos per weed and site. Guessing from the site alone names "
           f"{site_only_accuracy():.0%} of weed photos correctly.")
    _save(fig, "weed-by-site.png")


def traced_photos() -> None:
    """How many photos of each kind have exactly one possible site."""
    rows = read()
    table, total = certain_counts(rows), Counter(r.photo.species for r in rows)
    order = sorted(WEEDS, key=lambda s: sum(table[s].values()) / total[s]) + [NEGATIVE]
    order = [NEGATIVE, *order[:-1]]
    share = np.array([sum(table[s].values()) / total[s] for s in order])
    fig, ax = plt.subplots(figsize=(9.5, 4.2), layout="constrained")
    ax.barh(order, share, color=BLUE, height=0.62)
    ax.barh(order, 1 - share - 0.003, left=share + 0.003, color=GREY, height=0.62)
    for i, s in enumerate(order):
        ax.text(1.015, i, f"{sum(table[s].values()):,} of {total[s]:,}", va="center", color=SOFT)
    ax.set_yticks(range(len(order)), ["No weed" if s == NEGATIVE else s for s in order])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    weeds = sum(sum(table[s].values()) for s in WEEDS)
    everything = sum(total[s] for s in WEEDS)
    _title(fig, f"{weeds / everything:.0%} of weed photos can be traced to one site",
           "Blue: only one site fits the published counts. Grey: more than one could.")
    _save(fig, "traced-photos.png")


def same_weed_two_sites(each: int = 3) -> None:
    """Photos of the five tested weeds at both of their sites, evenly spaced through each shoot."""
    rows = read()
    tests = cells(rows)
    weeds = sorted({c.species for c in tests})
    fig, axes = plt.subplots(len(weeds), 2 * each + 1, figsize=(9.5, 8.3), layout="constrained",
                             width_ratios=[1] * each + [0.12] + [1] * each)
    for line, weed in zip(axes, weeds, strict=True):
        line[each].axis("off")
        line[0].set_ylabel(weed, color=INK, fontsize=11)
        for side, site in enumerate(c.site for c in tests if c.species == weed):
            here = sorted((r.photo.taken, r.photo.name) for r in rows
                          if r.photo.species == weed and r.site == site)
            start = side * (each + 1)
            line[start].set_title(site, loc="left", fontsize=10, color=SOFT, pad=3)
            for j in range(each):
                name = here[(2 * j + 1) * len(here) // (2 * each)][1]
                line[start + j].imshow(Image.open(IMAGES / name))
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    _title(fig, "The same weed can look very different at another site",
           "Three photos per weed and site, evenly spaced in time. Photos: DeepWeeds, CC BY 4.0.")
    _save(fig, "same-weed-two-sites.jpg")


if __name__ == "__main__":
    weed_by_site()
    traced_photos()
    if IMAGES.is_dir():
        same_weed_two_sites()
