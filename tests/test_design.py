"""No split may leak a test photo, and the new-site split may not leak the site."""
from collections import Counter

import pytest

from weedsite.design import (
    ARMS,
    NEGATIVE_RATIO,
    PER_SPECIES,
    cells,
    few_from_site,
    folds,
    training_set,
)
from weedsite.labels import NEGATIVE


def test_ten_tests_over_five_weeds(rows):
    found = cells(rows)
    assert len(found) == 10
    assert len({c.species for c in found}) == 5


@pytest.mark.parametrize("arm", ARMS)
def test_no_photo_is_in_both_training_and_test(rows, arm):
    for fold in folds(arm, rows, 0):
        assert not {r.photo.name for r in fold.pool} & {r.photo.name for r in fold.test}


def test_new_site_training_never_includes_a_photo_that_could_be_from_there(rows):
    for fold in folds("new-site", rows, 0):
        assert all(fold.name not in r.possible for r in fold.pool)
        assert {r.site for r in fold.test} == {fold.name}


def test_every_arm_scores_the_same_photos(rows):
    scored = [sorted(r.photo.name for f in folds(a, rows, 0) for r in f.test) for a in ARMS]
    assert scored[0] == scored[1] == scored[2]


def test_scored_weeds_get_the_same_number_of_training_photos_in_every_arm(rows):
    for arm in ARMS:
        for fold in folds(arm, rows, 1):
            count = Counter(r.photo.species for r in training_set(fold.pool, 1))
            assert {count[r.photo.species] for r in fold.test} <= {
                PER_SPECIES, PER_SPECIES * NEGATIVE_RATIO}
            assert count[NEGATIVE] == PER_SPECIES * NEGATIVE_RATIO


def test_other_half_split_keeps_time_order(rows):
    first, second = folds("other-half", rows, 0)
    for species, site in {(r.photo.species, r.site) for r in second.test}:
        def of(pool, species=species, site=site):
            return [r.photo.name for r in pool if (r.photo.species, r.site) == (species, site)]
        assert max(of(first.pool)) < min(of(second.pool))


def test_few_photos_come_from_the_first_half_only(rows):
    few, rest = few_from_site(rows, "Kelso", 10, 0)
    assert not {r.photo.name for r in few} & {r.photo.name for r in rest}
    assert set(Counter(r.photo.species for r in few).values()) == {10}
    few, rest = few_from_site(rows, "Kelso", 40, 0)
    assert "Snake weed" not in {r.photo.species for r in few + rest}


def test_sampling_is_repeatable_and_changes_with_the_seed(rows):
    pool = folds("random", rows, 0)[0].pool
    assert training_set(pool, 3) == training_set(pool, 3) != training_set(pool, 4)


def test_unknown_arm_is_an_error(rows):
    with pytest.raises(ValueError, match="unknown arm"):
        folds("magic", rows, 0)
