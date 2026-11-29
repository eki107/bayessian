import arviz as az
from model.retention import RetentionTest, RetentionTestGroup

# experiment 1
# inference
group_a = RetentionTestGroup(total=10000, success=2500)
group_b = RetentionTestGroup(total=10000, success=2500)

retention_test = RetentionTest(group_a, group_b)
idata = retention_test.evaluate()

p = idata.posterior["p"]
p_a, p_b = p.sel(variant="A"), p.sel(variant="B")

# print("mean A:", p_a.mean().item(), "expected : ", (2300 + 1) / (10000 + 2))
# print("P(B > A): ", (p_b > p_a).mean().item())
# print("loss: ", (p_a - p_b).clip(min=0).mean().item())
# print(
#     az.summary(
#         idata,
#         var_names=["p", "uplift_abs", "uplift_rel", "gain_b", "loss_b", "p_b_better"],
#         ci_prob=0.95,
#     )
# )

epsilon = 0.01
gain = idata.posterior["gain_b"].mean().item()
loss = idata.posterior["loss_b"].mean().item()
prob = idata.posterior["p_b_better"].mean().item()

print(f"uplift: {gain}, loss: {loss}, proba: {prob}")


# decision strategy 1.
# decide upon uplift > epsilon, loss < epsilon, probability > 80% [95%]
def decision_strategy_1(gain_b, loss_b, epsilon, variants=("A", "B")):
    if loss_b < epsilon:
        return variants[1]
    elif gain_b < epsilon:
        return variants[0]
    else:
        return None


# decision strategy 2
# porbability above 95%. 99%
def decision_strategy_2(proba_b, proba_threshold, variants=("A", "B")):
    if proba_b > proba_threshold:
        return variants[0]
    else:
        return None


# decision strategy 3
# ROPE
def decision_strategy_3(rope, hdis, variants=("A", "B")):
    pass


def decision_strategy_work():
    pass
