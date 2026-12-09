import os as _os

import torch as _torch

if _os.environ.get("NEDO_DEVICE") == "cpu" or not _torch.cuda.is_available():
    # Must run before any Warp module is compiled: adds threaded CPU launches.
    from . import cpu_parallel as _cpu_parallel

    _cpu_parallel.enable()

from .model import Material, Model, ModelBuilder, PhysicsConfig, TetMaterial, TetModelBuilder
from .state import BodyContact, ContactPairs, ContactPlanes, Control, History, State
from .nn.network import LearnedOptimizer
from .solver.solver import Solver

__all__ = ["ModelBuilder", "TetModelBuilder", "Material", "TetMaterial", "Model", "PhysicsConfig",
           "History", "State", "Control", "BodyContact", "ContactPlanes", "ContactPairs",
           "LearnedOptimizer", "Solver"]
