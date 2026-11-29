from abtest.data.generate import generate_exponential_data
from abtest.model.arpu_exp import (
    ARPUTestExponential,
    ARPUTestGroup,
    BetaPrior,
    GammaPrior,
)

import arviz as az


def run_experiment():
    generated_data = generate_exponential_data(
        variants=["A", "B"],
        true_conversion_rates=[0.1, 0.1],
        true_mean_purchase=[
            28,
            32,
        ],
        samples_per_variant=100000,
    )

    print(generated_data)

    group_a = ARPUTestGroup(
        generated_data.loc["players", "A"],
        generated_data.loc["payers", "A"],
        generated_data.loc["total_revenue", "A"],
    )
    group_b = ARPUTestGroup(
        generated_data.loc["players", "B"],
        generated_data.loc["payers", "B"],
        generated_data.loc["total_revenue", "B"],
    )

    test = ARPUTestExponential(
        group_a, group_b, BetaPrior(1, 1), GammaPrior(alpha=0.457, beta=2.392)
    )

    idata = test.evaluate()

    print(az.summary(idata))


run_experiment()
