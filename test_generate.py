import numpy as np

from fruitgrade.generate import (GRADES, IMG_SIZE, IN_CONDITION_LIGHTING, UNSEEN_LIGHTING,
                                 build_plan, render_image, split_counts)


def test_default_split_counts():
    assert split_counts(3450) == (2300, 1150)


def test_plan_size_and_splits():
    plan = build_plan(3450, seed=1)
    assert len(plan) == 3450
    splits = {s: sum(r["split"] == s for r in plan) for s in ("train", "val", "test_in", "test_unseen")}
    assert splits["test_unseen"] == 1150
    assert splits["train"] + splits["val"] + splits["test_in"] == 2300


def test_unseen_lighting_never_in_training_splits():
    plan = build_plan(600, seed=3)
    for r in plan:
        if r["split"] == "test_unseen":
            assert r["lighting"] in UNSEEN_LIGHTING
        else:
            assert r["lighting"] in IN_CONDITION_LIGHTING


def test_grades_are_balanced():
    plan = build_plan(3450, seed=2)
    counts = [sum(r["grade"] == g for r in plan) for g in GRADES]
    assert max(counts) - min(counts) <= 2


def test_render_shape_dtype():
    img, _ = render_image("B", "neutral", "none", np.random.default_rng(0))
    assert img.shape == (IMG_SIZE, IMG_SIZE, 3) and img.dtype == np.uint8


def test_render_is_deterministic():
    a, _ = render_image("C", "dim", "motion", np.random.default_rng(5))
    b, _ = render_image("C", "dim", "motion", np.random.default_rng(5))
    assert np.array_equal(a, b)


def test_label_follows_defect_parameters():
    for seed in range(20):
        _, n_a = render_image("A", "neutral", "none", np.random.default_rng(seed))
        _, n_b = render_image("B", "neutral", "none", np.random.default_rng(seed))
        _, n_c = render_image("C", "neutral", "none", np.random.default_rng(seed))
        assert n_a == 0
        assert n_b >= 1
        assert n_c >= 2
