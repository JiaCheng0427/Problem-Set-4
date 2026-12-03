
"""Three identification strategies for ECON 5200 PS4."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from scipy.special import expit
from statsmodels.sandbox.regression.gmm import IV2SLS
from rdrobust import rdrobust


def selection_on_observables(data: pd.DataFrame) -> float:
    """Estimate the ATE using observed covariates."""

    model = smf.ols(
        'Y ~ D * (prior_earnings + education + experience + eligible)',
        data=data
    ).fit()

    y1 = model.predict(data.assign(D=1))
    y0 = model.predict(data.assign(D=0))

    return float((y1 - y0).mean())


def instrumental_variables(data: pd.DataFrame) -> float:
    """Estimate LATE using distance as an instrument."""

    X = sm.add_constant(data[['D']])
    Z = sm.add_constant(data[['distance']])

    model = IV2SLS(data['Y'], X, Z).fit()

    return float(model.params['D'])


def fuzzy_rd(
    data: pd.DataFrame,
    cutoff: float = 20000,
    bandwidth: float | None = None
) -> float:
    """Estimate the complier effect at the cutoff."""

    x = cutoff - data['prior_earnings']

    model = rdrobust(
        y=data['Y'],
        x=x,
        fuzzy=data['D'],
        c=0,
        p=1,
        h=bandwidth
    )

    return float(model.coef.iloc[0, 0])


def estimate(
    data: pd.DataFrame,
    method: str,
    cutoff: float = 20000,
    bandwidth: float | None = None
) -> float:
    """Shared interface for the three estimators."""

    if method == 'ols':
        return selection_on_observables(data)

    if method == 'iv':
        return instrumental_variables(data)

    if method == 'rd':
        return fuzzy_rd(data, cutoff, bandwidth)

    raise ValueError("Unknown estimation method")


def self_test() -> None:
    """Test each estimator against its own true effect."""

    rng = np.random.default_rng(2026)
    n = 80000
    cutoff = 20000

    prior = cutoff + rng.uniform(-4000, 4000, n)
    education = rng.normal(14, 2, n)
    experience = rng.uniform(1, 25, n)
    eligible = (prior < cutoff).astype(int)
    distance = rng.choice([2.0, 12.0], n)

    u = rng.random(n)
    hidden = rng.normal(0, 1, n)
    error = rng.normal(0, 100, n)

    # Heterogeneous treatment effects
    tau = 1200 + 0.2 * (prior - cutoff)

    base = (
        20000
        + 0.6 * (prior - cutoff)
        + 200 * (education - 14)
        + 50 * experience
    )

    # Test 1: Selection on observables holds
    probability = expit(
        0.2
        + 0.3 * (education - 14)
        - 0.0002 * (prior - cutoff)
    )

    D = (u < probability).astype(int)

    clean = pd.DataFrame({
        'prior_earnings': prior,
        'education': education,
        'experience': experience,
        'eligible': eligible,
        'distance': distance,
        'D': D,
        'Y': base + D * tau + error
    })

    true_ate = tau.mean()
    ols_result = estimate(clean, 'ols')

    assert abs(ols_result - true_ate) < 100

    print("OLS test passed:", ols_result, true_ate)

    # Test 2: Valid instrument with hidden confounding
    p_far = (
        0.10
        + 0.15 * (hidden > 0)
        + 0.20 * eligible
    )

    p_near = p_far + 0.15 + 0.30 * eligible

    D_near = (u < p_near).astype(int)
    D_far = (u < p_far).astype(int)

    D = np.where(distance == 2, D_near, D_far)

    endogenous = clean.assign(
        D=D,
        Y=base + 800 * hidden + D * tau + error
    )

    compliers = (D_near == 1) & (D_far == 0)

    true_late = tau[compliers].mean()
    iv_result = estimate(endogenous, 'iv')

    assert abs(iv_result - true_late) < 150

    print("IV test passed:", iv_result, true_late)

    # Test 3: Valid fuzzy RD
    true_rd = 1200.0

    rd_result = estimate(
        endogenous,
        'rd',
        cutoff=cutoff,
        bandwidth=1500
    )

    assert abs(rd_result - true_rd) < 200

    print("RD test passed:", rd_result, true_rd)

    print("All tests passed.")


if __name__ == "__main__":
    self_test()
