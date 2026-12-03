"""Compatibility imports; task choreography lives in tasks.fabrica."""
from roboassemblybench.core.physical.terminal import add_terminal_joint_home
from roboassemblybench.tasks.fabrica.plumbers_support import (
    add_support_binding as add_support_binding,
)
from roboassemblybench.tasks.fabrica.plumbers_support import (
    support_grasp_settings as support_grasp_settings,
)

add_plumbers_base_support = add_support_binding

__all__ = ['add_support_binding', 'add_terminal_joint_home', 'support_grasp_settings']
