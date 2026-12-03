import pytest

import config
from detectors.age_gender import AgeGender, weighted_median


@pytest.fixture(scope="module")
def model():
    return AgeGender(config.AGE_GENDER_MODEL, min_samples=3, display_tolerance=1.5)


def test_weighted_median_ignores_low_weight_outlier():
    assert weighted_median([30, 31, 60], [1.0, 1.0, 0.1]) == 31
    assert weighted_median([30, 60], [0.2, 1.0]) == 60


def test_waits_for_min_samples(model):
    assert model._aggregate(1, 30.0, "Male", 1.0) == (None, None)
    assert model._aggregate(1, 31.0, "Male", 1.0) == (None, None)
    assert model._aggregate(1, 32.0, "Male", 1.0) == (31.0, "Male")


def test_small_changes_do_not_move_displayed_age(model):
    for age in [40, 41, 42]:
        model._aggregate(2, age, "Female", 1.0)

    for age in [42, 42, 40, 41, 42]:
        shown, _ = model._aggregate(2, age, "Female", 1.0)
        assert shown == 41.0


def test_gender_is_weighted_vote(model):
    model._aggregate(3, 30.0, "Male", 0.1)
    model._aggregate(3, 30.0, "Male", 0.1)
    _, gender = model._aggregate(3, 30.0, "Female", 1.0)
    assert gender == "Female"
