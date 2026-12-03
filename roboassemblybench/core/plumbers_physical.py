"""Compatibility entry points for the physical plumbers recipe."""
from roboassemblybench.core.physical.compiler import (
    _apply_pickup_close_recenter_settings as _apply_pickup_close_recenter,
)
from roboassemblybench.core.physical.compiler import (
    apply_wait_step_limit as apply_plumbers_wait_step_limit,
)
from roboassemblybench.core.physical.compiler import (
    compile_physical_phases,
    finalize_physical_phases,
)
from roboassemblybench.core.physical.grasp_geometry import (
    align_base_grasps_to_pads as align_plumbers_base_grasps_to_pads,
)
from roboassemblybench.core.physical.grasp_geometry import (
    align_move_grasps_to_pads as align_plumbers_move_grasps_to_pads,
)
from roboassemblybench.core.physical.grasp_geometry import (
    extend_insertion_entries as raise_plumbers_insertion_entries,
)


def _apply_pickup_close_recenter_settings(phases, spec):
    objects = {str(part): f'fabrica_plumbers_block_{part}' for part in range(5)}
    _apply_pickup_close_recenter(phases, spec, objects)


def apply_plumbers_physics(phases, *, success, spec):
    from roboassemblybench.tasks.fabrica.plumbers import apply_support_plan

    objects = {entry['object'].rsplit('_', 1)[-1]: entry['object'] for entry in success}
    compile_physical_phases(
        phases, success=success, spec=spec, object_names=objects, fixture_settle_name='plumbers_fixture_settle'
    )
    apply_support_plan(phases, spec=spec)
    finalize_physical_phases(phases, spec=spec, object_names=objects)


__all__ = [
    'apply_plumbers_physics',
    'apply_plumbers_wait_step_limit',
    'compile_physical_phases',
    'finalize_physical_phases',
    'align_plumbers_base_grasps_to_pads',
    'align_plumbers_move_grasps_to_pads',
    'raise_plumbers_insertion_entries',
]
