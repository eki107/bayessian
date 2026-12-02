"""A submodule to process pymc (or other) posteriors into evaluation metrics."""

from collections.abc import Sequence

import xarray as xr

import abtest.stats as st


def posterior_to_chains(metric):
    raise NotImplementedError


def proba_b_better_than_a(
    idata: xr.DataTree, metric: str, variant_labels: Sequence[str]
) -> float:
    """TODO: implement a function that goes into posterior and checks whats inthere"""
    a_chain = idata.posterior[metric].sel(variant=variant_labels[0])
    b_chain = idata.posterior[metric].sel(variant=variant_labels[1])

    proba = st.b_better_than_a_proba(a_chain, b_chain)

    return proba


def gain_b(idata: xr.DataTree, metric: str, variant_labels: Sequence[str]):
    a_chain = idata.posterior[metric].sel(variant=variant_labels[0])
    b_chain = idata.posterior[metric].sel(variant=variant_labels[1])

    gain_b = (b_chain - a_chain).clip(min=0).mean().item()

    return gain_b


def loss_b(idata: xr.DataTree, metric: str, variant_labels: Sequence[str]):
    a_chain = idata.posterior[metric].sel(variant=variant_labels[0])
    b_chain = idata.posterior[metric].sel(variant=variant_labels[1])

    loss_b = (a_chain - b_chain).clip(min=0).mean().item()

    return loss_b
