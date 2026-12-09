try:  # Triton (CUDA-only)
    from .fused import FusedOptimizer
except ImportError:
    FusedOptimizer = None
from .network import LearnedOptimizer, MeshGraph

__all__ = ["FusedOptimizer", "LearnedOptimizer", "MeshGraph"]
