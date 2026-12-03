"""Compatibility imports for shared physical control."""
from roboassemblybench.core.physical.hold_force import DEFAULTS as DEFAULTS
from roboassemblybench.core.physical.hold_force import (
    hold_force_command as hold_force_command,
)
from roboassemblybench.core.physical.hold_force import (
    hold_force_settings as hold_force_settings,
)

__all__ = ['DEFAULTS', 'hold_force_command', 'hold_force_settings']
