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
 - python experiments/<experiment>.py
 
## References
 - (WWO whitepaper)[]
 - pymc AB Testing tutorial
 - Kurschke

