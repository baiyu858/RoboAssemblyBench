"""Stage an empty pickup above the workcell before moving toward a part."""
from __future__ import annotations

import copy
import math

_COARSE_RATES = dict(linear_speed=0.06, angular_speed=0.35, joint_speed=0.60, joint_acceleration=1.2)


def add_pickup_clearance(phases: list[dict], spec: dict, object_names: dict) -> None:
    heights = spec.get('physical_pickup_clearance_heights_m', {})
    if not isinstance(heights, dict) or set(heights) - set(object_names):
        raise ValueError('physical_pickup_clearance_heights_m must map existing part ids to heights')
    for height in heights.values():
        if (
            isinstance(height, bool)
            or not isinstance(height, (int, float))
            or not math.isfinite(height)
            or not 0.15 <= height <= 0.8
        ):
            raise ValueError('Pickup clearance height must be finite and in [0.15, 0.8] m')
    by_object = {object_names[part]: float(height) for part, height in heights.items()}
    coarse = spec.get('physical_pickup_coarse_motion', {})
    if not isinstance(coarse, dict) or set(coarse) - set(heights):
        raise ValueError('Coarse pickup motion requires a pickup clearance height for each part')
    motion_by_object = {}
    for part, motion in coarse.items():
        if not isinstance(motion, dict) or set(motion) - (_COARSE_RATES.keys() | {'orient_during_transfer'}):
            raise ValueError(f'{part}: invalid coarse pickup motion settings')
        rates = {**_COARSE_RATES, **{k: motion[k] for k in _COARSE_RATES if k in motion}}
        combined = motion.get('orient_during_transfer', False)
        if type(combined) is not bool or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
            for v in rates.values()
        ):
            raise ValueError(f'{part}: coarse pickup motion requires positive rates and a boolean orientation option')
        motion_by_object[object_names[part]] = rates, combined
    result = []
    for phase in phases:
        skill = phase.get('local_skill') or {}
        height = by_object.get(skill.get('object'))
        if (
            height is None
            or not phase['name'].startswith(('base_', 'assemble_'))
            or not phase['name'].endswith('_move_above')
        ):
            result.append(phase)
            continue
        if skill.get('requires_held_object') or phase.get('attach') or phase.get('detach'):
            raise ValueError('Pickup clearance requires an empty-arm approach phase')
        for key in list(skill):
            if key.startswith('prealign_'):
                skill.pop(key)
        skill.update(
            free_space_trajectory=True,
            free_space_stage='lower',
            coarse_tcp_height_above_base_origin_m=height,
            gripper_command='open',
            position_tolerance=0.002,
            orientation_tolerance=0.025,
            max_command_joint_step=0.006,
            max_command_wrist_joint_step=0.006,
            require_success=True,
            fallback='fail',
            free_space_linear_speed=0.025,
            free_space_angular_speed=0.15,
            free_space_joint_speed=0.35,
            free_space_joint_acceleration=0.8,
            free_space_position_lookahead=0.005,
            free_space_orientation_lookahead=0.03,
            free_space_joint_lookahead=0.10,
        )
        phase['timeout_steps'] = max(4000, phase.get('timeout_steps', 0))
        rates, combined = motion_by_object.get(skill.get('object'), (_COARSE_RATES, False))
        for stage in ('lift', 'transfer') if combined else ('lift', 'orient', 'transfer'):
            coarse = copy.deepcopy(phase)
            coarse['name'] = phase['name'].removesuffix('_move_above') + '_empty_' + stage
            coarse['local_skill'].update(
                free_space_stage=stage,
                position_tolerance=0.003,
                free_space_position_lookahead=0.015,
                free_space_orientation_lookahead=0.06,
                free_space_joint_lookahead=0.12,
                **{'free_space_' + key: value for key, value in rates.items()},
            )
            result.append(coarse)
        result.append(phase)
    phases[:] = result
