from dataclasses import dataclass

import arviz as az
import pymc as pm
import xarray as xr

DEFAULT_A_LABEL = "A"
DEFAULT_B_LABEL = "B"


@dataclass
class BetaPrior:
    alpha: float = 1
    beta: float = 1


@dataclass
class RetentionTestGroup:
    success: int
    total: int
    name: str | None = None


class RetentionTest:
    group_a: RetentionTestGroup
    group_b: RetentionTestGroup
    prior: BetaPrior

    def __init__(
        self,
        group_a: RetentionTestGroup,
        group_b: RetentionTestGroup,
        prior: BetaPrior | None = None,
    ):
        self.group_a = group_a
        self.group_b = group_b
        if prior is None:
            self.prior = BetaPrior(1, 1)

    def build_model(
        self,
    ) -> pm.Model:
        coords = {"variant": ["A", "B"]}

        with pm.Model(coords=coords) as model:
            # prior
            p = pm.Beta(
                "p", alpha=self.prior.alpha, beta=self.prior.beta, dims="variant"
            )

            # likelyhood
            pm.Binomial(
                "y",
                n=[self.group_a.total, self.group_b.total],
                p=p,
                observed=[self.group_a.success, self.group_b.success],
            )

            pm.Deterministic("uplift_abs", p[1] - p[0])
            pm.Deterministic("uplift_rel", p[1] / p[0] - 1)

            pm.Deterministic("gain_b", pm.math.maximum(p[1] - p[0], 0))
            pm.Deterministic("loss_b", pm.math.maximum(p[0] - p[1], 0))
            pm.Deterministic("p_b_better", pm.math.switch(p[1] > p[0], 1.0, 0.0))

        return model

    def evaluate(self, draws: int = 2000, prior_draws: int = 500) -> xr.DataTree:
        model = self.build_model()
        with model:
            idata = pm.sample(draws=draws, progressbar=False)
            idata.update(
                pm.sample_prior_predictive(draws=prior_draws),
            )
        return idata
