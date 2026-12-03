"""Resolve authored support roles and object-local grasps before phase compilation."""
from __future__ import annotations

import copy
import math

from toolkits.factory_dual_franka_assembly.planner_primitives import (
    quat_conjugate,
    quat_rotate,
)

from .support import SupportBinding
from .support_compiler import compile_support_cycles


def _grasp(value):
    required = {
        'tcp_in_object_position',
        'tcp_in_object_orientation',
        'contact_box_offset',
        'contact_box_scale',
        'jaw_width_thickness_m',
    }
    optional = {
        'approach_distance_m',
        'coarse_tcp_height_above_base_origin_m',
        'coarse_transfer_speed_m_s',
        'coarse_height_mode',
        'coarse_orientation_during_transfer',
        'physical_contact_axes',
    }
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError(f'Support grasp requires {sorted(required)}; optional: {sorted(optional)}')
    data = copy.deepcopy(value)
    if data.get('coarse_height_mode', 'raise_only') not in ('raise_only', 'exact'):
        raise ValueError('Support coarse_height_mode must be raise_only or exact')
    if type(data.get('coarse_orientation_during_transfer', False)) is not bool:
        raise ValueError('Support coarse_orientation_during_transfer must be boolean')
    for key in required - {'jaw_width_thickness_m'}:
        values = data[key]
        size = 4 if key.endswith('orientation') else 3
        if (
            not isinstance(values, (list, tuple))
            or len(values) != size
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values)
        ):
            raise ValueError(f'Support grasp {key} requires a finite {size}-vector')
    q = data['tcp_in_object_orientation']
    norm = math.sqrt(sum(x * x for x in q))
    if abs(norm - 1) > 1e-5:
        raise ValueError('Support grasp quaternion must be normalized (w,x,y,z)')
    if any(x <= 0 for x in data['contact_box_scale']):
        raise ValueError('Support contact_box_scale must be positive')
    limits = {
        'jaw_width_thickness_m': (0, 0.085, None),
        'approach_distance_m': (0, 0.20, 0.08),
        'coarse_tcp_height_above_base_origin_m': (0, 1.0, 0.30),
        'coarse_transfer_speed_m_s': (0, 0.25, 0.06),
    }
    for key, (low, high, default) in limits.items():
        v = data.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not low < v <= high:
            raise ValueError(f'Support grasp {key} must be in ({low}, {high}]')
        data[key] = float(v)
    if data.get('physical_contact_axes', 'y') not in ('x', 'y', 'z', 'x,y,z'):
        raise ValueError('Invalid support physical_contact_axes')
    inverse = quat_conjugate(q)
    data['object_in_tcp_orientation'] = list(inverse)
    data['object_in_tcp_position'] = [-float(x) for x in quat_rotate(inverse, data['tcp_in_object_position'])]
    return data


def _canonical_grasp(value, grasp, part):
    """Resolve a build-time Fabrica grasp without importing its planner at runtime."""
    allowed = {'source', 'pad_center_m', 'contact_margin_m'}
    if set(value) - allowed or value['source'] not in ('canonical_hold', 'canonical_pickup'):
        raise ValueError('Canonical support grasp accepts source, pad_center_m and contact_margin_m')
    if not isinstance(grasp, dict) or grasp.get('target_gripper') != 'robotiq-85' or 'grasp_center_m' not in grasp:
        raise ValueError('Canonical support grasp requires Robotiq geometry and an exported grasp_center_m')
    pad, margin = value.get('pad_center_m'), value.get('contact_margin_m', 0.01)
    if isinstance(pad, bool) or not isinstance(pad, (int, float)) or not math.isfinite(pad) or not 0.10 <= pad <= 0.17:
        raise ValueError('Canonical support pad_center_m must be in [0.10, 0.17] m')
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or not 0 < margin <= 0.03
    ):
        raise ValueError('Canonical support contact_margin_m must be in (0, 0.03] m')
    center, q, p = grasp['grasp_center_m'], grasp['tcp_in_assembly_orientation'], grasp['tcp_in_assembly_position']
    pinch = quat_rotate(quat_conjugate(q), [c - x for c, x in zip(center, p)])
    shift = pinch[2] - pad
    if abs(shift) > 0.08:
        raise ValueError('Canonical support pad calibration would exceed 80 mm')
    offset = quat_rotate(q, [0.0, 0.0, shift])
    width = float(grasp['grasp_width_m'])
    half_jaw = quat_rotate(q, [0.0, width / 2, 0.0])
    lower = [max(lo, c - abs(h) - margin) for lo, c, h in zip(part['bbox_min'], center, half_jaw)]
    upper = [min(hi, c + abs(h) + margin) for hi, c, h in zip(part['bbox_max'], center, half_jaw)]
    return _grasp(
        dict(
            tcp_in_object_position=[x + d for x, d in zip(p, offset)],
            tcp_in_object_orientation=q,
            contact_box_offset=[(lo + hi) / 2 for lo, hi in zip(lower, upper)],
            contact_box_scale=[hi - lo for lo, hi in zip(lower, upper)],
            jaw_width_thickness_m=width,
            physical_contact_axes='x,y,z',
        )
    )


def canonical_support_bindings(spec, task, robots):
    """Socket ownership and support ownership may refer to different parts."""
    raw = spec.get('physical_support', {})
    allowed = {'stages', 'hold_between_insertions', 'smooth_release_retreat', 'park_joint_home'}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError(f'physical_support accepts {sorted(allowed)}')
    for key in ('smooth_release_retreat', 'park_joint_home'):
        if type(raw.get(key, False)) is not bool:
            raise ValueError(f'physical_support.{key} must be boolean')
    hold = raw.get('hold_between_insertions', False)
    stages = raw.get('stages', {})
    if type(hold) is not bool or not isinstance(stages, dict):
        raise ValueError('physical_support requires a stages mapping and boolean hold_between_insertions')
    order = task['assembly_steps']
    if set(stages) - {str(s['move_part']) for s in order}:
        raise ValueError('physical_support stages must name existing moving part ids as strings')
    assembly = spec['assembly']
    names = {r['name'] for r in robots}
    templates = {str(task['base_part']): f'base_{task["base_part"]}'}
    parts = {str(part['part_id']): part for part in task['parts']}
    result = {}
    for index, step in enumerate(order):
        part = str(step['move_part'])
        prefix = f'assemble_{index:02d}_part_{part}'
        entry = stages.get(part)
        if entry is not None:
            allowed = {
                'support_part',
                'robot',
                'inserting_robot',
                'grasp',
                'max_position_drift',
                'max_orientation_drift',
                'start_before',
                'skip_joint_home',
            }
            if (
                not isinstance(entry, dict)
                or set(entry) - allowed
                or 'support_part' not in entry
                or 'grasp' not in entry
            ):
                raise ValueError(f'physical_support[{part}] requires support_part and grasp')
            supported = str(entry['support_part'])
            if supported not in templates:
                raise ValueError(f'{part}: support part {supported} must already be assembled')
            robot = entry.get('robot', spec.get('base_robot', 'franka_right'))
            inserting = entry.get('inserting_robot', spec.get('assembly_robot', 'franka_left'))
            if not {robot, inserting} <= names or robot == inserting:
                raise ValueError(f'{part}: invalid support robot or insertion robot')
            authored = entry['grasp']
            if isinstance(authored, dict) and 'source' in authored:
                if authored['source'] == 'canonical_hold':
                    if supported != str(step['optimizer_hold_part']):
                        raise ValueError(
                            f'{part}: canonical_hold belongs to optimizer_hold_part, not support_part {supported}'
                        )
                    candidate = step['hold_grasp']
                elif authored['source'] == 'canonical_pickup':
                    candidate = (
                        task.get('base_grasp')
                        if supported == str(task['base_part'])
                        else next(s['move_grasp'] for s in order if str(s['move_part']) == supported)
                    )
                else:
                    raise ValueError('Canonical grasp source must be canonical_hold or canonical_pickup')
                grasp = _canonical_grasp(authored, candidate, parts[supported])
            else:
                grasp = _grasp(authored)
            binding = SupportBinding(
                robot=robot,
                inserting_robot=inserting,
                object=f'fabrica_{assembly}_{supported}',
                cycle=prefix,
                contact_box_offset=grasp['contact_box_offset'],
                contact_box_scale=grasp['contact_box_scale'],
                **{k: entry[k] for k in ('max_position_drift', 'max_orientation_drift') if k in entry},
            )
            result[prefix] = {**binding.to_dict(), 'template_prefix': templates[supported], 'grasp': grasp}
            skip = entry.get('skip_joint_home', False)
            if type(skip) is not bool:
                raise ValueError(f'{part}: skip_joint_home must be boolean')
            if skip:
                if not raw.get('park_joint_home'):
                    raise ValueError(f'{part}: skip_joint_home requires park_joint_home')
                result[prefix]['skip_joint_home'] = True
            if 'start_before' in entry:
                if entry['start_before'] not in ('move_above', 'transport_hover'):
                    raise ValueError('Support start_before must be move_above or transport_hover')
                result[prefix]['start_before'] = entry['start_before']
            # Cycle identity is generated by the compiler from the real grasp.
            result[prefix].pop('cycle')
        templates[part] = prefix
    return result, hold


def apply_task_support(phases, *, spec, robots, bindings, hold):
    smooth = spec.get('physical_support', {}).get('smooth_release_retreat', False)
    home = None
    if spec.get('physical_support', {}).get('park_joint_home', False):
        from roboassemblybench.core.fabrica_canonical import (
            _initial_arm_joint_positions,
        )

        home = {robot['name']: _initial_arm_joint_positions(robot) for robot in robots}
    compile_support_cycles(
        phases, stages=bindings, hold_between_insertions=hold, smooth_release_retreat=smooth, park_joint_positions=home
    )
    return dict(
        stages=copy.deepcopy(bindings),
        hold_between_insertions=hold,
        smooth_release_retreat=smooth,
        park_joint_home=home is not None,
    )
