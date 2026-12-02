import numpy as np


def b_better_than_a_proba(a_chain, b_chain) -> float:
    return (b_chain > a_chain).mean()
