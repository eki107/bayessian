from model.retention import RetentionTest, RetentionTestGroup
import arviz as az
import numpy as np
from scipy.stats import bernoulli
import pandas as pd
from tqdm import tqdm
import logging

logging.getLogger("pymc").setLevel(logging.ERROR)


RANDOM_SEED = 107
rng = np.random.default_rng(RANDOM_SEED)


# generate data
def generate_binomial_data(
    variants: list[str], true_rates: list[float], samples_per_variant: int = 100000
) -> pd.DataFrame:
    data = {}

    for variant, p in zip(variants, true_rates):
        data[variant] = bernoulli.rvs(p, size=samples_per_variant)

    agg = (
        pd.DataFrame(data)
        .aggregate(["count", "sum"])
        .rename(index={"count": "trials", "sum": "successes"})
    )

    return agg


def run_experiment():
    true_rates = [0.19, 0.20]
    variants = ["A", "B"]
    repeat = 10

    for i in tqdm(range(repeat)):
        # print("(Variant, True Rate): ", list(zip(variants, true_rates)))

        generated_data = generate_binomial_data(
            variants=variants, true_rates=true_rates
        )
        # print(generated_data)

        group_a = RetentionTestGroup(
            generated_data.loc["successes", "A"], generated_data.loc["trials", "A"]
        )
        group_b = RetentionTestGroup(
            generated_data.loc["successes", "B"], generated_data.loc["trials", "B"]
        )

        retention_test = RetentionTest(group_a, group_b)
        idata = retention_test.evaluate()

        rope = (-0.01, 0.01)
        epsilon = 0.01
        gain = idata.posterior["gain_b"].mean().item()
        loss = idata.posterior["loss_b"].mean().item()
        prob = idata.posterior["p_b_better"].mean().item()
        hdi_95 = az.hdi(
            idata.posterior["uplift_abs"],
            prob=0.95,
            var_names=["p"],
        )

        hdi_lo, hdi_hi = (
            hdi_95.sel(ci_bound="lower").item(),
            hdi_95.sel(ci_bound="upper").item(),
        )

        # print("hdi_lo: ", hdi_lo, "hdi_hi: ", hdi_hi)
        # print(f"uplift: {gain:.4f}, loss: {loss:.4f}, proba: {prob:.4%}")

        # decision_strategy_work(gain_b=gain, loss_b=loss, epsilon=epsilon)
        decision_strategy_3(rope=rope, hdis=(hdi_lo, hdi_hi))


# decision strategy 1.
# decide upon uplift > epsilon, loss < epsilon, probability > 80% [95%]
def decision_strategy_loss_b(gain_b, loss_b, epsilon, variants=("A", "B")):
    if loss_b < epsilon:
        return variants[1]
    elif gain_b < epsilon:
        return variants[0]
    else:
        return None


# decision strategy 2
# porbability above 95%. 99%
def decision_strategy_proba(proba_b, proba_threshold, variants=("A", "B")):
    if proba_b > proba_threshold:
        return variants[1]
    elif 1 - proba_b < proba_threshold:
        return variants[0]
    else:
        return None


# decision strategy 3
# ROPE
def decision_strategy_3(
    rope: tuple[float, float],
    hdis: tuple[float, float],
    variants: tuple[str, str] = ("A", "B"),
):
    rope_lo, rope_hi = rope
    hdi_lo, hdi_hi = hdis

    if hdi_hi > rope_hi and hdi_lo > rope_hi:
        print("B significantly better")
    elif hdi_lo < rope_lo and hdi_hi < rope_lo:
        print("B significantly worse")
    elif hdi_hi > rope_hi and rope_lo < hdi_lo <= rope_hi:
        print("better?")
    elif hdi_lo < rope_lo and rope_lo <= hdi_hi < rope_hi:
        print("worse?")
    elif hdi_lo < rope_lo and hdi_hi > rope_hi:
        print("undecided")
    elif rope_lo <= hdi_lo <= rope_hi and rope_lo <= hdi_hi <= rope_hi:
        print("insignificant/same")
    else:
        print("a")


def decision_strategy_work(
    gain_b: float, loss_b: float, epsilon: float, variants=("A", "B")
):
    if gain_b > epsilon and loss_b < epsilon:
        return variants[1]
    elif gain_b < epsilon and loss_b > epsilon:
        return variants[0]
    else:
        print("undecided")


run_experiment()
