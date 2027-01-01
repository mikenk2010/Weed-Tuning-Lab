"""The site tracer, on small made-up tables and on the real photo list."""
from collections import Counter

import pytest

from weedsite import trace as t
from weedsite.labels import Photo, read_labels, visits
from weedsite.sites import certain_counts, place, read, write


def shoot(day, hour, species, n, camera=0):
    return [Photo(f"{day}-{hour:02d}{m:02d}00-{camera}.jpg", species) for m in range(n)]


def table(**cells):
    empty = {s: [0] * 8 for s in t.PUBLISHED}
    for name, counts in cells.items():
        for site, n in counts.items():
            empty[name.replace("_", " ")][t.SITES.index(site)] = n
    return empty


def test_visits_split_on_a_new_day_or_a_long_pause():
    photos = shoot("20170101", 9, "Lantana", 3) + shoot("20170101", 11, "Lantana", 2)
    photos += shoot("20170102", 9, "Lantana", 1)
    assert [len(v.photos) for v in visits(photos, 40)] == [3, 2, 1]
    assert [len(v.photos) for v in visits(photos, 180)] == [5, 1]


def test_counts_that_differ_give_one_answer():
    photos = shoot("20170101", 9, "Lantana", 3) + shoot("20170102", 9, "Lantana", 5)
    found = t.trace(photos, table(Lantana={"Douglas": 3, "Paluma": 5}))
    assert found.possible == (frozenset({"Douglas"}), frozenset({"Paluma"}))


def test_equal_counts_stay_undecided():
    photos = shoot("20170101", 9, "Lantana", 4) + shoot("20170102", 9, "Lantana", 4)
    found = t.trace(photos, table(Lantana={"Douglas": 4, "Paluma": 4}))
    assert set(found.possible) == {frozenset({"Douglas", "Paluma"})}


def test_a_second_species_settles_an_undecided_visit():
    photos = shoot("20170101", 9, "Lantana", 4) + shoot("20170102", 9, "Lantana", 4)
    photos += shoot("20170101", 9, "Snake weed", 1, camera=1)
    found = t.trace(photos, table(Lantana={"Douglas": 4, "Paluma": 4}, Snake_weed={"Kelso": 0,
                                                                                 "Paluma": 1}))
    assert found.possible == (frozenset({"Paluma"}), frozenset({"Douglas"}))


def test_two_teams_at_once_are_separated():
    photos = shoot("20170101", 9, "Siam weed", 3) + shoot("20170101", 9, "Rubber vine", 2, camera=1)
    found = t.trace(photos, table(Siam_weed={"Black River": 3}, Rubber_vine={"Douglas": 2}))
    assert Counter(found.possible) == {frozenset({"Black River"}): 1, frozenset({"Douglas"}): 1}


def test_a_table_that_cannot_fit_is_an_error():
    with pytest.raises(ValueError, match="no way"):
        t.trace(shoot("20170101", 9, "Lantana", 3), table(Lantana={"Douglas": 2, "Paluma": 1}))


def test_bad_label_lists_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        read_labels(["Filename,Label,Species"])
    with pytest.raises(ValueError, match="repeats"):
        read_labels(["Filename,Label,Species", "a.jpg,1,Lantana", "a.jpg,1,Lantana"])


def test_site_file_survives_a_round_trip(tmp_path):
    photos = shoot("20170101", 9, "Lantana", 3) + shoot("20170102", 9, "Lantana", 5)
    placed = place(t.trace(photos, table(Lantana={"Douglas": 3, "Paluma": 5})))
    write(placed, tmp_path / "sites.csv")
    assert read(tmp_path / "sites.csv") == placed


def test_committed_file_matches_a_fresh_trace(rows):
    """Re-solves the real problem from the photo list, so the published site file cannot drift."""
    assert place(t.trace([r.photo for r in rows])) == rows


def test_every_species_total_matches_the_paper(rows):
    assert Counter(r.photo.species for r in rows) == {s: sum(c) for s, c in t.PUBLISHED.items()}


def test_certain_counts_never_exceed_the_paper(rows):
    for species, sites in certain_counts(rows).items():
        for site, n in sites.items():
            assert n <= t.ADJUSTED[species][t.SITES.index(site)]


def test_site_only_accuracy_matches_hand_count():
    best = 1072 + 246 + 1031 + 928 + 340 + 776 + 929 + 1055     # the commonest weed at each site
    assert t.site_only_accuracy() == pytest.approx(best / 8403)


def test_explorer_page_holds_every_photo(rows):
    import json
    import re

    from weedsite.explorer import page
    found = json.loads(re.search(r"VISITS = (\[.*?\]);\n", page(rows)).group(1))
    assert sum(sum(v["counts"].values()) for v in found) == len(rows)
    assert all(v["sites"] for v in found)
