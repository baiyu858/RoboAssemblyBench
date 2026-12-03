"""Plumbers-only support handover and collision-safe pin withdrawal."""
from .plumbers_junction import apply_junction_support
from .plumbers_release import apply_pin_release_sequence
from .plumbers_support import add_support_binding, support_grasp_settings


def apply_support_plan(phases, *, spec):
    if spec.get('physical_support'):
        raise ValueError('Plumbers support choreography cannot be combined with physical_support')
    add_support_binding(phases, spec=spec, settings=support_grasp_settings(spec))
    apply_junction_support(phases, spec=spec)
    apply_pin_release_sequence(phases, spec=spec)
