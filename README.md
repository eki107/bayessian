# README.md

An ab test suite for game analytics.
This is a rework of my earlier bayessian AB testing suite. I decided to rewrote entire thing in pymc so I can better understand its pitfalls and get better models.

## Project structure

> Under construction: the layout and conventions are settled, most modules are still empty.

```
.
├── abtest/                 # the library
│   ├── prior.py            # prior records (Beta, Gamma, …) shared by all models
│   ├── group.py            # test-group records: the aggregated input every model consumes
│   ├── data/
│   │   └── generate.py     # synthetic per-user data with known true effects
│   ├── model/
│   │   ├── retention.py    # retention: Beta prior, Binomial likelihood
│   │   └── arpu_exp.py     # ARPU: conversion × purchase value (Exponential per payer)
│   ├── summary.py          # posterior → numbers: extract a metric's draws per variant
│   ├── stats.py            # pure maths on arrays (NumPy/SciPy only)
│   └── decide.py           # decision rules → Decision (outcome, rule, numbers used)
├── experiment/             # one script (later: one folder) per question
├── notes.md                # journal: what I tried and learned
└── pyproject.toml          # editable install: pip install -e .
```

Pipeline: data → DataFrame → groups → model → posterior → summary → stats → decide → results table.

Naming: singular = blueprints (records, models), verbs = one pipeline step, plurals = reusable toolkits.

## Setup
 - `python -m venv --promote . .venv`
 - `pip install -e .`

## Running an experiment
 - `python experiments/<experiment>.py`
 
## References
 - [Chris Stucchio. VWO whitepaper, 2015](https://vwo.com/downloads/VWO_SmartStats_technical_whitepaper.pdf)
 - [pymc AB Testing tutorial, 2021](https://www.pymc.io/projects/examples/en/latest/causal_inference/bayesian_ab_testing_introduction.html)
 - [John Kurschke. Doing Bayesian data analysis, 2014](https://nyu-cdsc.github.io/learningr/assets/kruschke_bayesian_in_R.pdf) 

