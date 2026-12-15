"""Modular MimIR operator library assembled from domain-specific mixins."""

from .base import OperatorBase, ProvenanceState
from .creation import CreationOpsMixin
from .linalg import LinalgOpsMixin
from .nn_conv_pool import ConvPoolOpsMixin
from .nn_norm_loss import NormLossRecurrentOpsMixin
from .pointwise import PointwiseOpsMixin
from .reduction import ReductionOpsMixin
from .view_index import ViewIndexOpsMixin


class OperatorLibrary(
    PointwiseOpsMixin,
    ReductionOpsMixin,
    LinalgOpsMixin,
    ConvPoolOpsMixin,
    NormLossRecurrentOpsMixin,
    CreationOpsMixin,
    ViewIndexOpsMixin,
    OperatorBase,
):
    """Unified builder mapping normalized PyTorch operations to MimIR terms."""


__all__ = ["OperatorLibrary", "ProvenanceState"]
