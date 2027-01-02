# Weed Tuning Lab

**Does a tuned weed classifier recognise the weed, or the place it was photographed?**

Weed-spraying robots rely on image classifiers. [DeepWeeds](https://arxiv.org/abs/1810.05726), a
public set of 17,509 photos from eight sites in northern Queensland, is a common test for them, and
its authors report 95.7% accuracy. That score comes from shuffling all the photos together, so every
site appears in both training and test. A robot sent to a new property does not get that help.

This project measures what happens at a site the model has never seen, which way of tuning holds up
best, and how many new labelled photos repair it.

> **Status:** the site tracing is finished, and all 17,509 photos are downloaded and checked. The 99
> training runs have not finished, so there are no accuracy results here yet. They will be added
> whichever way they fall.

| | |
| --- | --- |
| **Data** | 17,509 real field photos, eight weeds plus "no weed", eight sites |
| **Done** | A site for 8,189 of the 8,403 weed photos, which the dataset does not provide |
| **Next** | Three ways of tuning DINOv2-small, scored on ten weed-at-a-new-site tests |
| **You can reuse** | [`data/sites.csv`](data/sites.csv), the site list, with any DeepWeeds project |

**Contents:** [Why the site matters](#why-the-site-matters) ·
[Finding the sites](#finding-out-where-each-photo-was-taken) · [The experiment](#the-experiment) ·
[Results](#results) · [Run it](#run-it) · [Limits](#limits)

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

### Browse the visits

[`docs/explorer.html`](docs/explorer.html) shows every visit on one page. Download it and open it in a
browser; it needs no server or internet connection.

![The visit explorer with all photos shown](docs/figures/explorer.png)

Choose a weed, or "Negative" for the photos without one, then point at a circle to see what was
photographed. This is the Kelso visit from the example above:

![The explorer showing the Kelso visit of 9 January 2018](docs/figures/explorer-visit.png)

The same visits are also listed as a table, with every site each one could have:

![The explorer's table of Snake weed visits](docs/figures/explorer-table.png)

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

### The ten tests

A weed is tested at a site when at least 30 photos are certain to be from there and at least 130 are
from elsewhere. Five weeds qualify, each at two sites.

| Weed | New site | Photos scored | Photos from other sites |
| --- | --- | ---: | ---: |
| Chinee apple | Douglas | 602 | 333 |
| Chinee apple | Hervey Range | 313 | 758 |
| Parthenium | Charters Towers | 246 | 776 |
| Parthenium | Kelso | 776 | 246 |
| Prickly acacia | Cluden | 132 | 930 |
| Prickly acacia | McKinlay | 929 | 133 |
| Rubber vine | Charters Towers | 193 | 816 |
| Rubber vine | Douglas | 815 | 194 |
| Snake weed | Kelso | 34 | 982 |
| Snake weed | Paluma | 42 | 971 |

### Three ways to split the same photos

| Split | Trained on | What the score means |
| --- | --- | --- |
| Random | A shuffled half of each class | The usual benchmark |
| Other half | The earlier or later half of each shoot | Same site, without near-identical frames |
| New site | Nothing that could be from the test site | The weed somewhere new |

All three score the same photos and train on 130 photos of each tested weed, so a drop cannot be
blamed on a smaller training set. Each model also sees 390 photos without a weed.

Removing a site can also remove most of a weed that is not tested there. Without Cluden there is no
Parkinsonia left to learn from, for example. Those weeds are not scored at that site.

### Three ways to tune the same model

Each starts from the same [DINOv2-small](https://huggingface.co/facebook/dinov2-small) weights.

| Method | What changes | Trained weights |
| --- | --- | ---: |
| Head | Only a linear classifier on top of the frozen model | 6,921 |
| LoRA | The classifier and small rank-8 additions to the attention layers | 154,377 |
| Full | Every weight | 22,063,497 |

LoRA and full tuning both run for 300 steps of 32 photos. With three seeds, that makes 99 training runs.

### Repairing a model with a few labels

Someone arriving at a new property could label a few photos first. To measure what that buys, the
classifier is refitted with 5, 10, 20 or 40 labelled photos per class from the first half of the new
site's shoot, then scored on the second half. Snake weed has too few photos for the larger amounts, so
the average across amounts uses the other eight tests.

## Results

The training runs have not finished, so this table has no answers yet. The predictions were written
before any training, in [docs/protocol.md](docs/protocol.md), along with the measures.

| Prediction | Result |
| --- | --- |
| Recall falls from random to other half to new site, for all three methods | Pending |
| The average drop from random to new site is at least 10 points | Pending |
| Full tuning drops the most and the frozen model the least | Pending |
| Twenty labelled photos per class win back at least half of the drop | Pending |

## Run it

Needs Python 3.11+. The photos are a 468 MB download.

```bash
make setup
make test       # tiny model and generated images, no downloads
make data       # labels and photos from the authors' links
make trace      # rebuilds data/sites.csv
make main       # 99 fits, resumable
make analyse    # recall, new-site drop and label-budget tables
make figures    # the charts and the explorer
```

`make trace` takes about 10 seconds on a laptop and prints where the certain photos came from:

```text
99 visits, pause of 40 minutes
Chinee apple      935 of  1125  Douglas 602, Hervey Range 313, Kelso 20
Lantana          1042 of  1064  Douglas 3, Paluma 1039
Parkinsonia      1031 of  1031  Cluden 1031
Parthenium       1022 of  1022  Charters Towers 246, Kelso 776
Prickly acacia   1062 of  1062  Cluden 132, Douglas 1, McKinlay 929
Rubber vine      1009 of  1009  Charters Towers 193, Cluden 1, Douglas 815
Siam weed        1074 of  1074  Black River 1072, Paluma 2
Snake weed       1013 of  1016  Black River 10, Douglas 926, Hervey Range 1, Kelso 34, Paluma 42
Negative         1668 of  9106  Black River 599, Cluden 8, Douglas 24, Kelso 893, McKinlay 76, Paluma 68
```

| File | What it does |
| --- | --- |
| [`trace.py`](src/weedsite/trace.py) | Finds every site each visit could have |
| [`design.py`](src/weedsite/design.py) | Builds the three splits and the ten tests |
| [`model.py`](src/weedsite/model.py) | Head, LoRA and full tuning |
| [`experiment.py`](src/weedsite/experiment.py) | Runs the grid and logs every prediction count |
| [`analyse.py`](src/weedsite/analyse.py) | Turns the logs into tables |
| [`figures.py`](src/weedsite/figures.py), [`explorer.py`](src/weedsite/explorer.py) | Draw the charts and the explorer |

## Limits

Of the site tracing:

- It assumes that photos taken less than 40 minutes apart are from the same site. That is the longest
  pause tried that matches the published table.
- On 13 November 2017, Siam weed and Rubber vine photos overlap in time, but the paper lists no site
  with that many of both. That visit is split by weed.
- The paper lists 5 Rubber vine photos at Kelso that no visit explains. They are probably among the
  193 taken on 13 September 2017, which are all counted as Charters Towers here.
- The sites are inferred from counts. The dataset's authors have not confirmed them.

Of the experiment:

- Ten tests over five weeds is a small sample, and a weed's two tests are not independent.
- A new site also means a new date, season and sometimes camera. This study cannot separate them.
- Most of the certain no-weed photos are from Kelso and Black River, so false alarms are measured
  mainly there.
- It uses one pretrained model, one image size and one training length.

## Data and licence

DeepWeeds photos and labels: Olsen, A. et al. (2019), *DeepWeeds: A Multiclass Weed Species Image
Dataset for Deep Learning*, Scientific Reports 9, 2058, released under
[CC BY 4.0](https://github.com/AlexOlsen/DeepWeeds). `data/sites.csv` is derived from their labels and
Table 1 and is shared under the same licence. The photo figure above shows 30 of their photos,
resized. No other photos are copied into this repository.

Code: [Apache-2.0](LICENSE).
