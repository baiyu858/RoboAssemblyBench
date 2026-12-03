"""Calibrate object-local grasp geometry before IK and clearance checks."""
from __future__ import annotations

import math

from toolkits.factory_dual_franka_assembly.planner_primitives import (
    quat_conjugate,
    quat_rotate,
)


def align_base_grasps_to_pads(task: dict, spec: dict) -> None:
    """Align the nominal pinch with the native Robotiq pads before IK/clearance checks.

    Fabrica's converted base frame puts the pinch about 168 mm ahead of the
    gripper. The authored Isaac pads are closer to that frame. Correct both
    directions of the rigid transform, not just the close-phase command; all
    pickup, attachment and transport geometry must describe the same grasp.
    Only explicitly configured base candidates are affected.
    """
    value = spec.get('physical_base_pad_center_m')
    if value is None:
        return
    pad_center = float(value)
    if not math.isfinite(pad_center) or not 0.10 <= pad_center <= 0.17:
        raise ValueError('physical_base_pad_center_m must be finite and in [0.10, 0.17] m.')
    center_offset = [float(x) for x in spec.get('physical_base_grasp_center_offset_m', [0.0, 0.0, 0.0])]
    if (
        len(center_offset) != 3
        or not all(math.isfinite(x) for x in center_offset)
        or sum(x * x for x in center_offset) > 0.02**2
    ):
        raise ValueError('physical_base_grasp_center_offset_m must be a finite 3-vector of at most 20 mm.')
    configured_id = spec.get('base_grasp_id')
    for grasp in task['base_grasp_candidates']:
        if configured_id is not None and int(grasp['grasp_id']) != int(configured_id):
            continue
        if grasp.get('target_gripper') != 'robotiq-85':
            raise ValueError('physical_base_pad_center_m requires the native Robotiq 2F-85 profile.')
        orientation = grasp['tcp_in_assembly_orientation']
        inverse = quat_conjugate(orientation)
        position = grasp['tcp_in_assembly_position']
        pinch = quat_rotate(inverse, [c - p for c, p in zip(grasp['grasp_center_m'], position)])
        shift = float(pinch[2]) - pad_center
        if abs(shift) > 0.08:
            raise ValueError('physical_base_pad_center_m would shift the base grasp by more than 80 mm.')
        delta = quat_rotate(orientation, [0.0, 0.0, shift])
        corrected = [float(p + d + offset) for p, d, offset in zip(position, delta, center_offset)]
        grasp['grasp_center_m'] = [float(c + offset) for c, offset in zip(grasp['grasp_center_m'], center_offset)]
        part = next(p for p in task['parts'] if str(p['part_id']) == str(task['base_part']))
        grasp['interior_clearance_score'] = min(
            min(c - lo, hi - c) / max((hi - lo) * 0.5, 1e-9)
            for c, lo, hi in zip(grasp['grasp_center_m'], part['bbox_min'], part['bbox_max'])
        )
        grasp['tcp_in_assembly_position'] = corrected
        grasp['object_in_tcp_position'] = [float(-x) for x in quat_rotate(inverse, corrected)]
        grasp['physical_pad_alignment'] = {
            'source_tcp_in_assembly_position': list(position),
            'source_pinch_distance_m': float(pinch[2]),
            'pad_center_m': pad_center,
            'tcp_shift_along_approach_m': shift,
            'tcp_shift_in_object_m': [float(x) for x in delta],
            'grasp_center_offset_in_object_m': center_offset,
        }


def align_move_grasps_to_pads(task: dict, spec: dict) -> None:
    """Calibrate selected moving-part tools before grasp ranking and path IK."""
    centers = spec.get('physical_move_pad_centers_m', {})
    offsets = spec.get('physical_move_grasp_center_offsets_m', {})
    if not isinstance(centers, dict):
        raise ValueError('physical_move_pad_centers_m must map part ids to pad-center distances.')
    if not isinstance(offsets, dict):
        raise ValueError('physical_move_grasp_center_offsets_m must map part ids to object-frame offsets.')
    steps = {str(step['move_part']): step for step in task['assembly_steps']}
    if set(offsets) - set(centers):
        raise ValueError('physical_move_grasp_center_offsets_m requires an explicit native pad center for each part.')
    parts = {str(part['part_id']): part for part in task['parts']}
    for part_id, value in centers.items():
        pad = float(value)
        if str(part_id) not in steps or not math.isfinite(pad) or not 0.10 <= pad <= 0.17:
            raise ValueError('physical_move_pad_centers_m requires an existing part and distance in [0.10, 0.17] m.')
        step = steps[str(part_id)]
        offset = [float(x) for x in offsets.get(str(part_id), [0.0, 0.0, 0.0])]
        if len(offset) != 3 or not all(math.isfinite(x) for x in offset) or sum(x * x for x in offset) > 0.03**2:
            raise ValueError('physical_move_grasp_center_offsets_m requires finite offsets of at most 30 mm.')
        seen = set()
        for grasp in [step['move_grasp'], *step['move_grasp_candidates']]:
            if id(grasp) in seen:
                continue
            seen.add(id(grasp))
            if grasp.get('target_gripper') != 'robotiq-85':
                raise ValueError('physical_move_pad_centers_m requires the native Robotiq gripper.')
            p, q = grasp['tcp_in_assembly_position'], grasp['tcp_in_assembly_orientation']
            inverse = quat_conjugate(q)
            pinch = quat_rotate(inverse, [c - x for c, x in zip(grasp['grasp_center_m'], p)])
            shift = float(pinch[2]) - pad
            if abs(shift) > 0.08:
                raise ValueError('physical_move_pad_centers_m would shift a tool by more than 80 mm.')
            corrected = [float(x + d + delta) for x, d, delta in zip(p, quat_rotate(q, [0.0, 0.0, shift]), offset)]
            grasp['grasp_center_m'] = [float(x + delta) for x, delta in zip(grasp['grasp_center_m'], offset)]
            part = parts[str(part_id)]
            grasp['interior_clearance_score'] = min(
                min(c - lo, hi - c) / max((hi - lo) * 0.5, 1e-9)
                for c, lo, hi in zip(grasp['grasp_center_m'], part['bbox_min'], part['bbox_max'])
            )
            grasp['tcp_in_assembly_position'] = corrected
            grasp['object_in_tcp_position'] = [-float(x) for x in quat_rotate(inverse, corrected)]
            grasp['physical_pad_alignment'] = dict(
                source_pinch_distance_m=float(pinch[2]),
                pad_center_m=pad,
                tcp_shift_along_approach_m=shift,
                source_tcp_in_assembly_position=list(p),
                grasp_center_offset_in_object_m=offset,
            )


def extend_insertion_entries(task, spec):
    """Place the planned entry above first contact; RL owns the contact stroke."""
    settings = spec.get('physical_insertion_entry_offsets_m', {})
    if not isinstance(settings, dict):
        raise ValueError('physical_insertion_entry_offsets_m must map part ids to axial entry distances')
    steps = {str(step['move_part']): step for step in task['assembly_steps']}
    for part_id, distance in settings.items():
        if str(part_id) not in steps or isinstance(distance, bool) or not math.isfinite(float(distance)):
            raise ValueError('Invalid physical insertion entry part or distance')
        path = steps[str(part_id)]['disassembly_path']
        start = path[0]['position']
        delta = [b - a for a, b in zip(start, path[-1]['position'])]
        length = math.sqrt(sum(v * v for v in delta))
        if not 0 < length <= float(distance) <= 0.10:
            raise ValueError('Physical insertion entry may only extend an existing path up to 100 mm')
        path[-1]['position'] = [a + float(distance) * d / length for a, d in zip(start, delta)]
