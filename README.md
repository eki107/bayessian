# README.md

An ab test suite for game analytics.
This is a rework of my earlier bayessian AB testing suite. I decided to rewrote entire thing in pymc so I can better understand its pitfalls and get better models.

## Project structure

```
├── abtest
│   ├── data            # observed data operations
│   ├── decision.py     # decision strategies
│   └── model           # model classes 
└── experiment          # experiments

```
## Setup
 - `python -m venv --promot . venv`
 - `pip install -e`

## Running an experiment
 - `python experiments/<experiment>.py`
 
## References
 - [Chris Stucchio. VWO whitepaper, 2015](https://vwo.com/downloads/VWO_SmartStats_technical_whitepaper.pdf)
 - [pymc AB Testing tutorial, 2021](https://www.pymc.io/projects/examples/en/latest/causal_inference/bayesian_ab_testing_introduction.html)
 - [John Kurschke. Doing Bayesian data analysis, 2014](https://nyu-cdsc.github.io/learningr/assets/kruschke_bayesian_in_R.pdf) 

