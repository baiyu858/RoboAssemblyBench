"""Side-pinch the exposed base flange while the partner assembles plumbers.

This pass consumes already-physical phases. It does not pin the base, change
assembly targets, or borrow Beam's grasps/choreography. Every insertion gets a
fresh support grasp by default. Continuous support can span all insertions,
with free-part stability checks between them and an unloaded final check.
"""
from __future__ import annotations

import math

from toolkits.factory_dual_franka_assembly.planner_primitives import (
    quat_conjugate,
    quat_rotate,
)


def support_grasp_settings(spec: dict) -> dict:
    raw = spec.get('physical_base_support', {'enabled': False})
    if not isinstance(raw, dict) or type(raw.get('enabled')) is not bool:
        raise ValueError('physical_base_support requires an explicit enabled boolean.')
    if not raw['enabled']:
        return {'enabled': False}
    continuous = raw.get('hold_between_insertions', False)
    if type(continuous) is not bool:
        raise ValueError('physical_base_support.hold_between_insertions must be a boolean.')
    try:
        center = [float(v) for v in raw.get('grasp_center_m', [0.074, 0.0012658, 0.022])]
        tilt = float(raw.get('approach_tilt_degrees', 30.0))
        pad = float(raw.get('pad_center_m', 0.143))
        approach = float(raw.get('approach_distance_m', 0.08))
        clearance = float(raw.get('coarse_tcp_height_above_base_origin_m', 0.30))
        coarse_speed = float(raw.get('coarse_transfer_speed_m_s', 0.06))
    except (ValueError, TypeError) as exc:
        raise ValueError('physical_base_support geometry must contain finite numeric vectors/scalars.') from exc
    if (
        len(center) != 3
        or not all(math.isfinite(v) for v in center)
        or not 0.060 <= center[0] <= 0.078
        or abs(center[1] - 0.0012658) > 0.002
        or not 0.020 <= center[2] <= 0.028
    ):
        raise ValueError('physical_base_support.grasp_center_m must target the exposed positive-X low flange.')
    if not math.isfinite(tilt) or not 20.0 <= tilt <= 40.0:
        raise ValueError('physical_base_support.approach_tilt_degrees must be in [20, 40].')
    if not math.isfinite(pad) or not 0.13 <= pad <= 0.15:
        raise ValueError('physical_base_support.pad_center_m must be in [0.13, 0.15] m.')
    if not math.isfinite(approach) or not 0.04 <= approach <= 0.12:
        raise ValueError('physical_base_support.approach_distance_m must be in [0.04, 0.12] m.')
    if not math.isfinite(clearance) or not 0.25 <= clearance <= 0.35:
        raise ValueError('physical_base_support.coarse_tcp_height_above_base_origin_m must be in [0.25, 0.35] m.')
    if not math.isfinite(coarse_speed) or not 0.02 <= coarse_speed <= 0.12:
        raise ValueError('physical_base_support.coarse_transfer_speed_m_s must be in [0.02, 0.12] m/s.')
    # Native tool +Z aims inward/down; native Y is the closing axis. The pad
    # centre sits slightly above the 20 mm flange so the tilted distal pad
    # overlaps its side without putting the fingertip below the board plane.
    half = 0.5 * math.radians(90.0 - tilt)
    orientation = [0.0, math.cos(half), 0.0, -math.sin(half)]
    inward = quat_rotate(orientation, [0.0, 0.0, 1.0])
    tcp = [c - pad * a for c, a in zip(center, inward)]
    inverse = quat_conjugate(orientation)
    return {
        'enabled': True,
        'hold_between_insertions': continuous,
        'grasp_center_m': center,
        'approach_tilt_degrees': tilt,
        'pad_center_m': pad,
        'approach_distance_m': approach,
        'coarse_tcp_height_above_base_origin_m': clearance,
        'coarse_transfer_speed_m_s': coarse_speed,
        'tcp_in_object_position': tcp,
        'tcp_in_object_orientation': orientation,
        'object_in_tcp_position': [-float(x) for x in quat_rotate(inverse, tcp)],
        'object_in_tcp_orientation': list(inverse),
        'contact_box_offset': [0.065, 0.0012658, 0.010],
        'contact_box_scale': [0.030, 0.040, 0.020],
        'jaw_width_thickness_m': 0.040,
        'geometry_status': 'native_pad_geometric_candidate_requires_physics_validation',
    }


def add_support_binding(phases: list[dict], *, spec: dict, settings: dict) -> None:
    """Bind the plumbers low-flange grasp to the shared support compiler."""
    if not settings['enabled']:
        return
    from roboassemblybench.core.physical.support_compiler import compile_support_cycles

    binding = dict(
        robot=spec.get('base_robot', 'franka_right'),
        inserting_robot=spec.get('assembly_robot', 'franka_left'),
        object='fabrica_plumbers_block_2',
        template_prefix='base_2',
        grasp=settings,
    )
    stages = {
        p['name'].removesuffix('_move_above'): binding
        for p in phases
        if p['name'].startswith('assemble_') and p['name'].endswith('_move_above')
    }
    compile_support_cycles(phases, stages=stages, hold_between_insertions=settings['hold_between_insertions'])
