"""A/B testing framework for comparing fertilizer (or other) strategies.

Given two groups of yield observations, computes the difference in means, a
Welch's t-test, Cohen's d effect size and a confidence interval on the lift.
Also supports a model-driven comparison: hold all inputs fixed and vary a
single fertilizer lever to estimate the causal-style effect under the model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import Pipeline

from src import model as model_module


@dataclass
class ABResult:
    """Outcome of an A/B comparison between a control and treatment group."""

    n_control: int
    n_treatment: int
    mean_control: float
    mean_treatment: float
    abs_lift: float
    pct_lift: float
    t_statistic: float
    p_value: float
    cohens_d: float
    ci_low: float
    ci_high: float
    significant: bool

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled_var = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    if pooled_var == 0:
        return 0.0
    return float((b.mean() - a.mean()) / np.sqrt(pooled_var))


def compare(control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05) -> ABResult:
    """Compare two arrays of yield values (treatment vs control)."""
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    if len(control) < 2 or len(treatment) < 2:
        raise ValueError("Each group needs at least 2 observations.")

    mean_c, mean_t = control.mean(), treatment.mean()
    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)

    # Welch confidence interval on the difference of means.
    se = np.sqrt(control.var(ddof=1) / len(control) + treatment.var(ddof=1) / len(treatment))
    df = (se**4) / (
        (control.var(ddof=1) / len(control)) ** 2 / (len(control) - 1)
        + (treatment.var(ddof=1) / len(treatment)) ** 2 / (len(treatment) - 1)
    )
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    diff = mean_t - mean_c

    return ABResult(
        n_control=len(control),
        n_treatment=len(treatment),
        mean_control=round(float(mean_c), 4),
        mean_treatment=round(float(mean_t), 4),
        abs_lift=round(float(diff), 4),
        pct_lift=round(float(diff / mean_c * 100) if mean_c else 0.0, 3),
        t_statistic=round(float(t_stat), 4),
        p_value=round(float(p_value), 6),
        cohens_d=round(_cohens_d(control, treatment), 4),
        ci_low=round(float(diff - t_crit * se), 4),
        ci_high=round(float(diff + t_crit * se), 4),
        significant=bool(p_value < alpha),
    )


def compare_by_threshold(
    df: pd.DataFrame, lever: str, threshold: float, target: str = "yield_t_per_ha"
) -> ABResult:
    """Split observations by a fertilizer threshold and compare yields.

    Control = ``lever <= threshold``; treatment = ``lever > threshold``.
    """
    if lever not in df.columns:
        raise ValueError(f"Unknown lever column: {lever}")
    control = df.loc[df[lever] <= threshold, target].to_numpy()
    treatment = df.loc[df[lever] > threshold, target].to_numpy()
    return compare(control, treatment)


def compare_strategies_with_model(
    base_row: pd.DataFrame,
    lever: str,
    control_value: float,
    treatment_value: float,
    fitted_model: Pipeline | None = None,
    n_samples: int = 200,
    jitter: float = 0.05,
) -> ABResult:
    """Model-driven comparison of two fertilizer levels for one field profile.

    The base field profile is replicated ``n_samples`` times with small random
    jitter on numeric inputs, then scored under the two fertilizer levels so the
    A/B test reflects model uncertainty.
    """
    if fitted_model is None:
        fitted_model = model_module.load_model()

    rng = np.random.default_rng(0)
    base = pd.concat([base_row] * n_samples, ignore_index=True)
    numeric_cols = base.select_dtypes(include="number").columns
    for col in numeric_cols:
        if col == lever:
            continue
        base[col] = base[col] * (1 + rng.normal(0, jitter, len(base)))

    control_df = base.copy()
    control_df[lever] = control_value
    treatment_df = base.copy()
    treatment_df[lever] = treatment_value

    control_pred = model_module.predict_with_interval(fitted_model, control_df)["prediction"]
    treatment_pred = model_module.predict_with_interval(fitted_model, treatment_df)[
        "prediction"
    ]
    return compare(control_pred.to_numpy(), treatment_pred.to_numpy())
