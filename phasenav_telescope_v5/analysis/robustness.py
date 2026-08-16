"""V8-A preregistered robustness gate for half-duality pair geometry."""
from phasenav_telescope.robustness_v8a import (
    SCHEMA, WIN_FRACTION_THRESHOLD, RATIO_THRESHOLD, FROZEN_SEEDS,
    pair_ratio, summarize, frame_count_axis, operator_perturbation_axis,
    deterministic_instrument_axis, stochastic_instrument_axis,
    stochastic_ablation_axis, robustness_packet,
)
__all__=["SCHEMA","WIN_FRACTION_THRESHOLD","RATIO_THRESHOLD","FROZEN_SEEDS","pair_ratio","summarize","frame_count_axis","operator_perturbation_axis","deterministic_instrument_axis","stochastic_instrument_axis","stochastic_ablation_axis","robustness_packet"]
