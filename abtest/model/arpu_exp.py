from dataclasses import dataclass

import pymc as pm
import xarray as xr

DEFAULT_A_LABEL = "A"
DEFAULT_B_LABEL = "B"


@dataclass
class BetaPrior:
    alpha: float = 1
    beta: float = 1


@dataclass
class GammaPrior:
    alpha: float
    beta: float


@dataclass
class ARPUTestGroup:
    players: int
    payers: int
    revenue: float
    name: str | None = None


class ARPUTestExponential:
    group_a: ARPUTestGroup
    group_b: ARPUTestGroup

    def __init__(
        self,
        group_a,
        group_b,
        conversion_rate_prior: BetaPrior,
        revenue_prior: GammaPrior,
    ):
        self.group_a = group_a
        self.group_b = group_b
        self.conversion_prior = conversion_rate_prior
        self.revenue_prior = revenue_prior

    def build_model(
        self,
    ) -> pm.Model:
        coords = {"variant": ["A", "B"]}

        with pm.Model(coords=coords) as model:
            # priors
            theta = pm.Beta(
                "theta",
                alpha=self.conversion_prior.alpha,
                beta=self.conversion_prior.beta,
                dims="variant",
            )

            lambda_ = pm.Gamma(
                "lambda",
                alpha=self.revenue_prior.alpha,
                beta=self.revenue_prior.beta,
                dims="variant",
            )

            # likelyhood
            pm.Binomial(
                "converted",
                n=[self.group_a.players, self.group_b.players],
                p=theta,
                observed=[self.group_a.payers, self.group_b.payers],
                dims="variant",
            )

            pm.Gamma(
                "revenue",
                alpha=[self.group_a.payers, self.group_b.payers],
                beta=lambda_,
                observed=[self.group_a.revenue, self.group_b.revenue],
                dims="variant",
            )

            arpu = pm.Deterministic("arpu", theta * (1 / lambda_), dims="variant")
            pm.Deterministic("uplift_arpu_abs", arpu[1] - arpu[0])
            pm.Deterministic("gain_b", pm.math.maximum(arpu[1] - arpu[0], 0))
            pm.Deterministic("loss_b", pm.math.maximum(arpu[0] - arpu[1], 0))
            pm.Deterministic("p_b_better", pm.math.switch(arpu[1] > arpu[0], 1.0, 0.0))

        return model

    def evaluate(self, draws: int = 2000, prior_draws: int = 500) -> xr.DataTree:
        model = self.build_model()
        with model:
            idata = pm.sample(draws=draws, progressbar=False)
            idata.update(pm.sample_prior_predictive(draws=prior_draws))

        return idata
