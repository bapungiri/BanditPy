from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import DecisionModel
    from .regression_models import Logistic2Arm
    from .rnn.hybrid_fit import HybridFit2Arm, HybridModel
    from .rnn.memory_ann import MemoryANNFit2Arm, MemoryANNModel
    from .rnn.pooled_fit import PooledRNNFit2Arm
    from .rnn.rnn_fit import VanillaRNNFit2Arm, VanillaRNNModel
    from .rnn.rnn_models import BanditTrainer2Arm
    from .rnn.shared_fit import SharedGRUFit2Arm

__all__ = [
    "BanditTrainer2Arm",
    "DecisionModel",
    "HybridFit2Arm",
    "HybridModel",
    "Logistic2Arm",
    "MemoryANNFit2Arm",
    "MemoryANNModel",
    "PooledRNNFit2Arm",
    "SharedGRUFit2Arm",
    "VanillaRNNFit2Arm",
    "VanillaRNNModel",
]


def __getattr__(name):
    if name == "Logistic2Arm":
        from .regression_models import Logistic2Arm

        return Logistic2Arm
    if name == "BanditTrainer2Arm":
        from .rnn.rnn_models import BanditTrainer2Arm

        return BanditTrainer2Arm
    if name == "DecisionModel":
        from .model import DecisionModel

        return DecisionModel
    if name == "VanillaRNNModel":
        from .rnn.rnn_fit import VanillaRNNModel

        return VanillaRNNModel
    if name == "VanillaRNNFit2Arm":
        from .rnn.rnn_fit import VanillaRNNFit2Arm

        return VanillaRNNFit2Arm
    if name == "MemoryANNModel":
        from .rnn.memory_ann import MemoryANNModel

        return MemoryANNModel
    if name == "MemoryANNFit2Arm":
        from .rnn.memory_ann import MemoryANNFit2Arm

        return MemoryANNFit2Arm
    if name == "PooledRNNFit2Arm":
        from .rnn.pooled_fit import PooledRNNFit2Arm

        return PooledRNNFit2Arm
    if name in ("HybridFit2Arm", "HybridModel"):
        from .rnn import hybrid_fit

        return getattr(hybrid_fit, name)
    if name == "SharedGRUFit2Arm":
        from .rnn.shared_fit import SharedGRUFit2Arm

        return SharedGRUFit2Arm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
