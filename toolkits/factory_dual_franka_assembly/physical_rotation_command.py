"""Compatibility imports for shared physical control."""
from roboassemblybench.core.physical.rotation_command import _advance as _advance
from roboassemblybench.core.physical.rotation_command import (
    bounded_rotation_command as bounded_rotation_command,
)
from roboassemblybench.core.physical.rotation_command import (
    rotation_vector as rotation_vector,
)

__all__ = ['_advance', 'bounded_rotation_command', 'rotation_vector']
