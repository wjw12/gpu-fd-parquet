"""Finite-difference parquet on NumPy and PyTorch."""

from .backend import Backend, get_backend
from .compact import CompactTU
from .coupled import CoupledTU
from .ed_lehmann import Impurity
from .fd_parquet import (
    FDParquet0D,
    FDParquet2DTU,
    FreqBox,
    build_square_form_factors,
    compute_lattice_bubbles_tu,
    extract_local_vertices_from_g2,
)
from .impurity import complete_reference, solve_ed_dmft

__all__ = [
    "Backend",
    "CompactTU",
    "CoupledTU",
    "FDParquet0D",
    "FDParquet2DTU",
    "FreqBox",
    "Impurity",
    "build_square_form_factors",
    "complete_reference",
    "compute_lattice_bubbles_tu",
    "extract_local_vertices_from_g2",
    "get_backend",
    "solve_ed_dmft",
]
