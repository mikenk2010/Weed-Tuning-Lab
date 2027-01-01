# Weed Tuning Lab

**Does a tuned weed classifier recognise the weed, or the place it was photographed?**

Weed-spraying robots rely on image classifiers. [DeepWeeds](https://arxiv.org/abs/1810.05726), a
public set of 17,509 photos from eight sites in northern Queensland, is a common test for them, and
its authors report 95.7% accuracy. That score comes from shuffling all the photos together, so every
site appears in both training and test. A robot sent to a new property does not get that help.

This project measures what happens at a site the model has never seen, which way of tuning holds up
best, and how many new labelled photos repair it.

> **Status:** the site tracing below is finished, and all 17,509 photos are downloaded and checked. No
> model has been trained on them yet, so there are no accuracy results here. They will be added
> whichever way they fall.

## Why the site matters

![Photos of each weed at each site](docs/figures/weed-by-site.png)

These are the dataset's own published counts. Every Parkinsonia photo is from Cluden, and 1,072 of
1,074 Siam weed photos are from Black River. Someone who knew only the site, and always guessed its
most common weed, would name **76% of the weed photos correctly without looking at a plant**.

That does not prove a model takes this shortcut. It shows that a shuffled test cannot rule it out, and
shuffled tests are still in use: [a 2026 study](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2026.1747863/full)
splits the same photos 80:20 by weed, without separating sites.

Light, colour and ground cover change as well, both between sites and within them. These are the five
weeds this project tests, each at two sites:

![The same five weeds at two sites each](docs/figures/same-weed-two-sites.jpg)

## Finding out where each photo was taken

Testing on an unseen site needs the site of every photo, and the dataset does not include it. It can
be worked out:

1. File names hold the date and time, so photos can be grouped into visits.
2. The paper publishes how many photos of each weed came from each site.
3. If each visit was at one site, only some ways of assigning 99 visits to eight sites add up to that
   table. A solver finds every site each visit could have.

For example, one visit on 9 January 2018 has 893 photos without a weed and 17 of Snake weed. The
paper lists exactly 893 no-weed photos at Kelso.

![Share of photos traced to one site](docs/figures/traced-photos.png)

**8,189 of the 8,403 weed photos have exactly one possible site.** Most no-weed photos do not, so
only the certain ones are scored.

[`docs/explorer.html`](docs/explorer.html) shows every visit. Download it and open it in a browser.

![The visit explorer](docs/figures/explorer.png)

### Use the site list

[`data/sites.csv`](data/sites.csv) has one row per photo, and works with any DeepWeeds project:

```python
import pandas as pd

sites = pd.read_csv("data/sites.csv")
certain = sites[~sites["possible_sites"].str.contains("|", regex=False)]
kelso = certain[certain["possible_sites"] == "Kelso"]
```

## The experiment

```mermaid
flowchart TD
    A[Traced photos] --> B[Random split<br/>the usual benchmark]
    A --> C[Other half of the shoot<br/>same site, new frames]
    A --> D[New site<br/>never seen in training]
    B & C & D --> E[Tune DINOv2-small<br/>head, LoRA or every weight]
    E --> F[Recall on the same test photos]
    D --> G[Add 5 to 40 labelled photos<br/>from the new site]
    G --> H[Recall on the later half<br/>of that site's photos]
```

Five weeds were photographed often enough at two or more sites to be tested this way, which gives ten
weed-at-a-new-site tests. All three splits score the same photos and train on the same number of
photos per tested weed, so a drop cannot be blamed on a smaller training set.

The measures, the limits and four predictions are in [docs/protocol.md](docs/protocol.md), written
before any training.

## Run it

Needs Python 3.11+. The photos are a 468 MB download.

```bash
make setup
make test       # tiny model and generated images, no downloads
make data       # labels and photos from the authors' links
make trace      # rebuilds data/sites.csv
make main       # 99 fits, resumable
make analyse    # recall, new-site drop and label-budget tables
```

| File | What it does |
| --- | --- |
| [`trace.py`](src/weedsite/trace.py) | Finds every site each visit could have |
| [`design.py`](src/weedsite/design.py) | Builds the three splits and the ten tests |
| [`model.py`](src/weedsite/model.py) | Head, LoRA and full tuning |
| [`experiment.py`](src/weedsite/experiment.py) | Runs the grid and logs every prediction count |
| [`analyse.py`](src/weedsite/analyse.py) | Turns the logs into tables |

## Limits of the site tracing

- It assumes that photos taken less than 40 minutes apart are from the same site. That is the longest
  pause tried that matches the published table.
- On 13 November 2017, Siam weed and Rubber vine photos overlap in time, but the paper lists no site
  with that many of both. That visit is split by weed.
- The paper lists 5 Rubber vine photos at Kelso that no visit explains. They are probably among the
  193 taken on 13 September 2017, which are all counted as Charters Towers here.
- The sites are inferred from counts. The dataset's authors have not confirmed them.

## Data and licence

DeepWeeds photos and labels: Olsen, A. et al. (2019), *DeepWeeds: A Multiclass Weed Species Image
Dataset for Deep Learning*, Scientific Reports 9, 2058, released under
[CC BY 4.0](https://github.com/AlexOlsen/DeepWeeds). `data/sites.csv` is derived from their labels and
Table 1 and is shared under the same licence. The photo figure above shows 30 of their photos,
resized. No other photos are copied into this repository.

Code: [Apache-2.0](LICENSE).
