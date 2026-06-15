import numpy as np

from src import ab_testing, data_gen


def test_compare_detects_difference():
    rng = np.random.default_rng(0)
    control = rng.normal(5.0, 1.0, 300)
    treatment = rng.normal(6.0, 1.0, 300)
    res = ab_testing.compare(control, treatment)
    assert res.abs_lift > 0
    assert res.significant
    assert res.ci_low < res.abs_lift < res.ci_high


def test_compare_no_difference():
    rng = np.random.default_rng(1)
    control = rng.normal(5.0, 1.0, 300)
    treatment = rng.normal(5.0, 1.0, 300)
    res = ab_testing.compare(control, treatment)
    assert not res.significant


def test_compare_by_threshold():
    df = data_gen.generate(n_rows=2000, seed=7)
    res = ab_testing.compare_by_threshold(df, "fertilizer_n", 100)
    assert res.n_control > 0
    assert res.n_treatment > 0
