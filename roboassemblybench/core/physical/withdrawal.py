"""Lift an empty inserting arm clear of the supported assembly before parking."""
from __future__ import annotations

import copy
import math


def add_release_clearance(phases: list[dict], spec: dict, object_names: dict) -> None:
    heights = spec.get('physical_release_clearance_heights_m', {})
    if not isinstance(heights, dict) or set(heights) - set(object_names):
        raise ValueError('physical_release_clearance_heights_m must map existing part ids to heights')
    if any(
        isinstance(h, bool) or not isinstance(h, (int, float)) or not math.isfinite(h) or not 0.15 <= h <= 0.8
        for h in heights.values()
    ):
        raise ValueError('Release clearance height must be finite and in [0.15, 0.8] m')
    skip_parks = spec.get('physical_skip_intermediate_parks', ())
    if not isinstance(skip_parks, (list, tuple)) or any(
        not isinstance(part, str) or part not in heights for part in skip_parks
    ):
        raise ValueError('Skipping an intermediate park requires an authored release clearance')
    skip_parks = set(skip_parks)
    last_park = next(
        (p['name'] for p in reversed(phases) if p['name'].startswith('assemble_') and p['name'].endswith('_park')),
        None,
    )
    parts = {name: part for part, name in object_names.items()}
    released = {}
    result = []
    for phase in phases:
        for entry in phase.get('detach', []):
            if entry['object'] in parts:
                released[phase['name'].removesuffix('_release')] = entry['object']
        prefix = phase['name'].removesuffix('_park')
        obj = released.get(prefix)
        part = parts.get(obj)
        if not phase['name'].startswith('assemble_') or not phase['name'].endswith('_park') or part not in heights:
            result.append(phase)
            continue
        skill = phase['local_skill']
        if skill.get('requires_held_object') or phase.get('attach') or phase.get('detach'):
            raise ValueError('Release clearance requires a released, empty inserting arm')
        skill.update(
            object=obj,
            requires_held_object=False,
            requires_empty_arm=True,
            free_space_trajectory=True,
            free_space_stage='approach',
            free_space_linear_speed=0.06,
            free_space_angular_speed=0.25,
            free_space_joint_speed=0.60,
            free_space_joint_acceleration=1.2,
            free_space_position_lookahead=0.005,
            free_space_orientation_lookahead=0.03,
            free_space_joint_lookahead=0.10,
            position_tolerance=0.003,
            require_success=True,
            fallback='fail',
        )
        phase['timeout_steps'] = max(4800, phase.get('timeout_steps', 0))
        lift = copy.deepcopy(phase)
        lift['name'] = prefix + '_release_clearance'
        lift['local_skill'].update(
            free_space_stage='lift',
            coarse_tcp_height_above_base_origin_m=float(heights[part]),
            lock_target_position=True,
            lock_target_orientation=True,
        )
        result.append(lift)
        if part in skip_parks:
            if phase['name'] == last_park:
                raise ValueError('The last inserting-arm park is required for terminal home')
            skip_parks.remove(part)
        else:
            result.append(phase)
    if skip_parks:
        raise ValueError(f'No intermediate inserting-arm park for parts {sorted(skip_parks)}')
    phases[:] = result
