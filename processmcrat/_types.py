"""
File to allow for typing aliases across processmcrat
"""
from __future__ import annotations

from typing import Sequence, Tuple, TypeAlias, Union

import numpy as np
import numpy.typing as npt
from astropy.units import Quantity

# ---- NumPy array aliases ----------------------------------------------------

FloatArray: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.int64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]

# ---- General "array-like" aliases ------------------------------------------

# Anything that can stand in for a 1D float array in your code
ArrayLikeF: TypeAlias = Union[FloatArray, Sequence[float]]

# ---- Astropy/NumPy combined aliases ----------------------------------------

QuantityLike: TypeAlias = Union[Quantity, ArrayLikeF]

# Domain-specific quantity types
EnergyRange: TypeAlias = Quantity        # length-2 quantity [E_min, E_max]
TimeRange: TypeAlias = Tuple[float, float]

# Coordinate convenience aliases (optional)
Coords2D: TypeAlias = tuple[QuantityLike, QuantityLike]
Coords3D: TypeAlias = tuple[QuantityLike, QuantityLike, QuantityLike]

# Common literal-ish types used across modules
FrameType: TypeAlias = str   # 'source' or 'observer'
OutputType: TypeAlias = str  # 'iso' or 'flux'
