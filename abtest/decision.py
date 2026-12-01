"""Various decision strategies."""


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
def decision_strategy_rope(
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
        return None
