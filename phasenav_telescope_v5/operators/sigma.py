"""Closed-loop Sigma invariant implementation used by the telescope modulator."""
from phasenav_telescope.invariants import soul_invariant_phase
sigma_invariant = soul_invariant_phase
__all__=["sigma_invariant","soul_invariant_phase"]
