import logging

import arviz as az
import numpy as np
from tqdm import tqdm

from abtest.data.generate import generate_binomial_data
from abtest.decision import decision_strategy_rope
from abtest.model.retention import RetentionTest, RetentionTestGroup

logging.getLogger("pymc").setLevel(logging.ERROR)


RANDOM_SEED = 107
rng = np.random.default_rng(RANDOM_SEED)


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

        # build model and pass data to it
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
        decision_strategy_rope(rope=rope, hdis=(hdi_lo, hdi_hi))

run_experiment()
