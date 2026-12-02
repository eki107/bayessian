import pymc as pm
import xarray as xr

from abtest.group import ARPUTestGroup
from abtest.prior import BetaPrior, GammaPrior

DEFAULT_A_LABEL = "A"
DEFAULT_B_LABEL = "B"
VARIANT_DIM = "variant"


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

        self.seed = 107

    def build_model(self) -> pm.Model:
        coords = {VARIANT_DIM: (DEFAULT_A_LABEL, DEFAULT_B_LABEL)}

        with pm.Model(coords=coords) as model:
            # priors
            theta = pm.Beta(
                "theta",
                alpha=self.conversion_prior.alpha,
                beta=self.conversion_prior.beta,
                dims=VARIANT_DIM,
            )

            lambda_ = pm.Gamma(
                "lambda",
                alpha=self.revenue_prior.alpha,
                beta=self.revenue_prior.beta,
                dims=VARIANT_DIM,
            )

            # likelyhood
            pm.Binomial(
                "converted",
                n=[self.group_a.players, self.group_b.players],
                p=theta,
                observed=[self.group_a.payers, self.group_b.payers],
                dims=VARIANT_DIM,
            )

            pm.Gamma(
                "revenue",
                alpha=[self.group_a.payers, self.group_b.payers],
                beta=lambda_,
                observed=[self.group_a.revenue, self.group_b.revenue],
                dims=VARIANT_DIM,
            )

            pm.Deterministic("arpu", theta * (1 / lambda_), dims="variant")
            # pm.Deterministic("uplift_arpu_abs", arpu[1] - arpu[0])
            # pm.Deterministic("gain_b", pm.math.maximum(arpu[1] - arpu[0], 0))
            # pm.Deterministic("loss_b", pm.math.maximum(arpu[0] - arpu[1], 0))
            # pm.Deterministic("p_b_better", pm.math.switch(arpu[1] > arpu[0], 1.0, 0.0))

        return model

    def evaluate(self, draws: int = 2000, prior_draws: int = 500) -> xr.DataTree:
        model = self.build_model()
        with model:
            idata = pm.sample(draws=draws, progressbar=False)
            idata.update(pm.sample_prior_predictive(draws=prior_draws))

        return idata
