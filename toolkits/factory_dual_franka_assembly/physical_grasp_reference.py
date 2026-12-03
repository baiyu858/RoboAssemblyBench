"""Compatibility imports for shared physical control."""
from roboassemblybench.core.physical.grasp_reference import (
    capture_grasp_reference as capture_grasp_reference,
)
from roboassemblybench.core.physical.grasp_reference import (
    measure_grasp_point_slip as measure_grasp_point_slip,
)

__all__ = ['capture_grasp_reference', 'measure_grasp_point_slip']
