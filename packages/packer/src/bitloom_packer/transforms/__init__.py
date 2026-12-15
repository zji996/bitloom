"""Weight-domain transforms."""

from bitloom_packer.transforms.sinq import (
    HOMOGENEOUS_ACTIVATIONS,
    SharedSinqResult,
    SinqResult,
    absorb_sinq_into_prev_linear,
    absorb_sinq_into_rmsnorm,
    compute_shared_col_scales,
    sinq_normalize,
)

__all__ = [
    "HOMOGENEOUS_ACTIVATIONS",
    "SharedSinqResult",
    "SinqResult",
    "absorb_sinq_into_prev_linear",
    "absorb_sinq_into_rmsnorm",
    "compute_shared_col_scales",
    "sinq_normalize",
]
