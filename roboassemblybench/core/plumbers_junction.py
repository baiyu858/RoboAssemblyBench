"""Compatibility imports; task choreography lives in tasks.fabrica."""
from roboassemblybench.tasks.fabrica.plumbers_junction import (
    _temporary_left_support as _temporary_left_support,
)
from roboassemblybench.tasks.fabrica.plumbers_junction import (
    apply_junction_support as apply_junction_support,
)
from roboassemblybench.tasks.fabrica.plumbers_junction import (
    junction_support_settings as junction_support_settings,
)

__all__ = ['_temporary_left_support', 'apply_junction_support', 'junction_support_settings']
