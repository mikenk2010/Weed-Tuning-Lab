# Study plan

Written on 1 January 2027, before any photo was downloaded or any model trained. Later changes are
listed in the README, not edited in here.

## Question

A weed classifier tuned on photos from known sites scores well on more photos from those sites. Does
it still recognise the same weeds at a site it has never seen? Which way of tuning holds up best, and
how many labelled photos from the new site repair it?

## Data

DeepWeeds (Olsen et al., 2019): 17,509 photos of eight weeds and "no weed" from eight sites in
northern Queensland. `data/sites.csv` lists the sites each photo could come from. Only photos with
one possible site are scored. A photo is kept out of new-site training if it *could* be from the test
site.

## The ten tests

A weed is tested at a site when at least 30 certain photos exist there and at least 130 exist
elsewhere. That gives ten tests over five weeds and seven sites.

| Weed | Tested at (photos) |
| --- | --- |
| Chinee apple | Douglas (602), Hervey Range (313) |
| Parthenium | Charters Towers (246), Kelso (776) |
| Prickly acacia | Cluden (132), McKinlay (929) |
| Rubber vine | Charters Towers (193), Douglas (815) |
| Snake weed | Kelso (34), Paluma (42) |

## Three ways to split the same photos

| Split | Training photos | What it measures |
| --- | --- | --- |
| `random` | A shuffled half of each class | The usual benchmark score |
| `other-half` | The earlier or later half of each shoot | The same site, without near-identical frames |
| `new-site` | Nothing that could be from the test site | Recognising the weed somewhere new |

Every split scores the same test photos. Every model trains on 130 photos of each weed and 390
without a weed, where that many exist, so the splits do not differ in training size for a scored weed.

## Models

DINOv2-small, tuned three ways, three seeds each, 99 fits in total:

- `head`: the pretrained model is frozen and only a linear classifier is fitted
- `lora`: rank-8 adapters on the attention query and value layers, plus the classifier
- `full`: every weight, plus the classifier

LoRA and full tuning run for 300 steps of 32 photos in every split.

## Measures

- **Recall**: the share of a weed's photos given the right name, averaged over the ten tests. This is
  the main measure.
- **False alarms**: the share of certain no-weed photos called a weed.
- **New-site drop**: recall in an easier split minus recall at the new site, test by test, with a 95%
  interval from resampling the ten tests.
- **Repair**: recall on the second half of the new site's photos after refitting the classifier with
  0, 5, 10, 20 or 40 labelled photos per class from the first half.

## Predictions

1. Recall falls from `random` to `other-half` to `new-site` for all three ways of tuning.
2. The average drop from `random` to `new-site` is at least 10 percentage points.
3. Full tuning has the largest new-site drop and the frozen model the smallest.
4. Twenty labelled photos per class recover at least half of the drop.

## Known limits

- Ten tests over five weeds is a small sample, and the two directions of a weed are not independent.
- A new site also means a new date, season and sometimes camera. The study cannot separate these.
- Certain no-weed photos are unevenly spread: most are from Kelso and Black River.
- One pretrained model, one image size and one training length.
