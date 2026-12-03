"""Compatibility imports; task choreography lives in tasks.fabrica."""
from roboassemblybench.tasks.fabrica.plumbers_release import (
    apply_pin_release_sequence as apply_pin_release_sequence,
)

__all__ = ['apply_pin_release_sequence']
