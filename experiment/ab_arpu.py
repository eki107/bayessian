import logging

import pandas as pd
from tqdm import tqdm

from abtest import decide, summarize
from abtest.data.generate import generate_exponential_data
from abtest.group import ARPUTestGroup
from abtest.model.arpu_exponential import ARPUTestExponential
from abtest.prior import BetaPrior, GammaPrior

# shut up
logging.getLogger("pymc").setLevel(logging.ERROR)


def run_experiment():
    variant_labels = ("A", "B")
    arppu = 32
    conversion_rate = 0.1
    seed = 107
    results = []
    iterations = 100

    for i in tqdm(range(iterations)):
        # generate synthetic data
        generated_data = generate_exponential_data(
            variants=variant_labels,
            true_conversion_rates=[conversion_rate, conversion_rate],
            true_mean_purchase=[arppu, arppu],
            samples_per_variant=100_000,
        )

        true_arpu_a = (
            generated_data.loc["total_revenue", "A"]
            / generated_data.loc["players", "A"]
        )
        true_arpu_b = (
            generated_data.loc["total_revenue", "B"]
            / generated_data.loc["players", "B"]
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

        # build model and pass data into it
        test = ARPUTestExponential(
            group_a, group_b, BetaPrior(1, 1), GammaPrior(alpha=0.457, beta=2.392)
        )

        # evaluate
        idata = test.evaluate()

        # decide
        # print(az.summary(idata))

        epsilon = 0.1

        arpu_a = idata.posterior["arpu"].sel(variant="B").mean().item()
        arpu_b = idata.posterior["arpu"].sel(variant="A").mean().item()

        gain_b = summarize.gain_b(idata, metric="arpu", variant_labels=["A", "B"])
        loss_b = summarize.loss_b(idata, metric="arpu", variant_labels=["A", "B"])

        decision = decide.gain_loss_b(gain_b=gain_b, loss_b=loss_b, epsilon=epsilon)

        res = {
            "index": i,
            "true_arpu_a": true_arpu_a,
            "true_arpu_b": true_arpu_b,
            "arpu_a": arpu_a,
            "arpu_b": arpu_b,
            "gain_b": gain_b,
            "loss_b": loss_b,
            "epsilon": epsilon,
            "decision": decision,
        }

        results.append(res)

    res_df = pd.DataFrame(results).set_index("index")
    print(res_df)

    res_df.to_csv("res.txt")


run_experiment()
