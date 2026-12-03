"""Validate loaded, opposing contacts on curved or obliquely grasped parts."""
from __future__ import annotations

import numpy as np

from toolkits.factory_dual_franka_assembly.planner_primitives import (
    quat_conjugate,
    quat_rotate,
)


def bound_pad_friction(robot):
    """A conservative cone inside the verified max-combined pad material.

    Max combination makes the pad coefficient a lower bound for the pair.
    Using its dynamic coefficient further narrows the static holding cone.
    """
    pad = getattr(robot, 'gripper_contact_material_diagnostics', {})
    if (
        pad.get('binding_errors')
        or len(set(pad.get('bound_finger_paths', []))) < 2
        or pad.get('combine_mode_readback') != 'max'
    ):
        return None
    static, dynamic = pad.get('static_friction_readback'), pad.get('dynamic_friction_readback')
    if (
        static is None
        or dynamic is None
        or not np.isfinite(static)
        or not np.isfinite(dynamic)
        or not 0 <= dynamic <= static
    ):
        return None
    return float(dynamic)


def opposing_force_patch(metrics: dict, *, margin: float, friction_coefficient: float | None = None) -> dict | None:
    """Use native target-pair points/normals, rather than box-face proximity.

    Both contacts must lie in the authored part-local patch. With a verified
    friction coefficient, the line joining them must lie inside both opposing
    static friction cones (capped at 45 degrees). Otherwise retain the stricter
    legacy normal-angle rule. Incomplete reports fail closed.
    """

    def vector(value, size=3):
        try:
            result = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return None
        return result if result.shape == (size,) and np.all(np.isfinite(result)) else None

    center = vector(metrics.get('contact_box_center'))
    orientation = vector(metrics.get('contact_box_orientation'), 4)
    scale = vector(metrics.get('contact_box_scale'))
    if (
        center is None
        or orientation is None
        or scale is None
        or np.linalg.norm(orientation) < 1e-12
        or np.any(scale <= 0)
    ):
        return None
    inverse = quat_conjugate(orientation / np.linalg.norm(orientation))
    cone_cosine = None
    if friction_coefficient is not None:
        if not np.isfinite(friction_coefficient) or friction_coefficient < 0:
            return None
        cone_cosine = 1.0 / np.sqrt(1.0 + min(float(friction_coefficient), 1.0) ** 2)
    threshold = float(metrics.get('contact_force_threshold', 0.1))
    candidates, origins, targets = [], [], []
    for side in ('left_finger', 'right_finger'):
        finger = metrics.get(side) or {}
        report = finger.get('force_observation') or {}
        origin = vector(finger.get('finger_position_world'))
        if not (
            finger.get('force_probe_valid')
            and finger.get('force_contact')
            and report.get('valid')
            and report.get('details_valid')
            and not report.get('details_at_capacity')
            and report.get('source') == 'filtered_contact_probe'
            and report.get('other_body')
            and origin is not None
        ):
            return None
        origins.append(origin)
        targets.append(report['other_body'])
        loaded = []
        for contact in report.get('contacts') or []:
            point, normal = vector(contact.get('point_world')), vector(contact.get('normal_world'))
            force, separation = contact.get('normal_force'), contact.get('separation')
            if (
                point is None
                or normal is None
                or not isinstance(force, (int, float))
                or not np.isfinite(force)
                or force < threshold
                or not isinstance(separation, (int, float))
                or not np.isfinite(separation)
                or abs(separation) > margin
                or np.linalg.norm(normal) < 1e-12
            ):
                continue
            if np.all(np.abs(quat_rotate(inverse, point - center)) <= scale * 0.5 + margin):
                loaded.append((point, normal / np.linalg.norm(normal), float(force)))
        candidates.append(loaded)
    axis = origins[1] - origins[0]
    if targets[0] != targets[1] or np.linalg.norm(axis) < 1e-6:
        return None
    axis /= np.linalg.norm(axis)
    for left in candidates[0]:
        for right in candidates[1]:
            span = right[0] - left[0]
            distance = np.linalg.norm(span)
            if distance < 1e-4:
                continue
            direction = span / distance
            left_cosine, right_cosine = float(left[1] @ direction), float(right[1] @ direction)
            opposing = (
                left_cosine <= -cone_cosine and right_cosine >= cone_cosine
                if cone_cosine is not None
                else np.dot(left[1], right[1]) <= -0.8
                and abs(left_cosine) >= 2**-0.5
                and abs(right_cosine) >= 2**-0.5
            )
            if opposing and abs(np.dot(axis, direction)) >= 2**-0.5:
                return dict(
                    source='native_target_pair_force_patch',
                    left_point_world=left[0].tolist(),
                    right_point_world=right[0].tolist(),
                    normal_dot=float(np.dot(left[1], right[1])),
                    normal_forces=[left[2], right[2]],
                    friction_coefficient=friction_coefficient,
                )
    return None
