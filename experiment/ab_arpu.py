import logging

import arviz as az
import pandas as pd
from tqdm import tqdm

from abtest.data.generate import generate_exponential_data
from abtest.decision import decision_strategy_work
from abtest.model.arpu_exp import (
    ARPUTestExponential,
    ARPUTestGroup,
    BetaPrior,
    GammaPrior,
)

# shut up
logging.getLogger("pymc").setLevel(logging.ERROR)


def run_experiment():
    variant_labels = ("A", "B")
    arppu = 32
    conversion_rate = 0.1
    seed = 107
    results = []

    # generate synthetic data
    generated_data = generate_exponential_data(
        variants=variant_labels,
        true_conversion_rates=[conversion_rate, conversion_rate],
        true_mean_purchase=[arppu, arppu],
        samples_per_variant=100_000,
    )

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

    for i in tqdm(range(10)):
        # build model and pass data into it
        test = ARPUTestExponential(
            group_a, group_b, BetaPrior(1, 1), GammaPrior(alpha=0.457, beta=2.392)
        )

        # evaluate
        idata = test.evaluate()

        # decide
        # print(az.summary(idata))

        epsilon = 0.1
        # gain_b = idata.posterior["gain_b"].mean().item()
        # loss_b = idata.posterior["loss_b"].mean().item()

        b_arpu = idata.posterior["arpu"].sel(variant="B")
        a_arpu = idata.posterior["arpu"].sel(variant="A")

        print((b_arpu > a_arpu).mean().item())

        # arpu_a = idata.posterior["arpu"].sel(variant="A").mean().item()
        # arpu_b = idata.posterior["arpu"].sel(variant="B").mean().item()

        # decision = decision_strategy_work(gain_b=gain_b, loss_b=loss_b, epsilon=epsilon)

        # res = {
        #     "index": i,
        #     "arpu_a": arpu_a,
        #     "arpu_b": arpu_b,
        #     "gain_b": gain_b,
        #     "loss_b": loss_b,
        #     "epsilon": epsilon,
        #     "decision": decision,
        # }

        # results.append(res)

    print(pd.DataFrame(results))


def run():
    pass


run_experiment()
