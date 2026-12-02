from dataclasses import dataclass


@dataclass(frozen=True)
class BetaPrior:
    alpha: float = 1
    beta: float = 1


@dataclass(frozen=True)
class GammaPrior:
    alpha: float
    beta: float
