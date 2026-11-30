"""Here I hide absolutely abyssmal generator functions ripped of pymc documentation."""

from collections.abc import Sequence

import pandas as pd
from scipy.stats import bernoulli, expon


def generate_binomial_data(
    variants: list[str], true_rates: list[float], samples_per_variant: int = 10000
) -> pd.DataFrame | pd.Series:
    data = {}

    for variant, p in zip(variants, true_rates):
        data[variant] = bernoulli.rvs(p, size=samples_per_variant)

    agg = (
        pd.DataFrame(data)
        .aggregate(["count", "sum"])
        .rename(index={"count": "trials", "sum": "successes"})
    )

    return agg


def generate_exponential_data(
    variants: Sequence[str],
    true_conversion_rates: Sequence[float],
    true_mean_purchase: Sequence[float],
    samples_per_variant: int = 10000,
) -> pd.DataFrame | pd.Series:
    converted = {}
    mean_purchase = {}

    for variant, p, mp in zip(variants, true_conversion_rates, true_mean_purchase):
        converted[variant] = bernoulli.rvs(p, size=samples_per_variant)
        mean_purchase[variant] = expon.rvs(scale=mp, size=samples_per_variant)

    converted = pd.DataFrame(converted)
    mean_purchase = pd.DataFrame(mean_purchase)
    revenue = converted * mean_purchase

    agg = pd.concat(
        [
            converted.agg(["count", "sum"]).rename(
                index={"count": "players", "sum": "payers"}
            ),
            revenue.agg(["sum"]).rename(index={"sum": "total_revenue"}),
        ]
    )

    return agg
