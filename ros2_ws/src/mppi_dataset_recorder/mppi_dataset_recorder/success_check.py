"""Whole-episode success classifier (phase-based; no cube physics).

Implements spec §5.4 "Option X" decision: A→B-only kept, must reach DONE
without timeout, must clear `min_ticks` (~2 s @ 50 Hz) sanity threshold.
"""
from __future__ import annotations
from typing import Protocol


class _EpisodeView(Protocol):
    direction: str
    aborted: bool
    reached_done: bool
    n_ticks: int


def classify_episode(ep: _EpisodeView, *, min_ticks: int) -> str:
    """Returns 'keep' or one of 'drop_<reason>'.

    Order of checks matters for diagnostics: direction is checked first because
    half the cycles are B→A by construction and we want to count them
    separately from genuine planner failures.
    """
    if ep.direction != "A2B":
        return "drop_wrong_direction"
    if ep.aborted:
        return "drop_aborted"
    if not ep.reached_done:
        return "drop_not_done"
    if ep.n_ticks < min_ticks:
        return "drop_too_short"
    return "keep"
