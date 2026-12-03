"""Select the existing coupled, rate-limited carry controller per object."""
from __future__ import annotations

import math

_DEFAULTS = dict(
    linear_speed=0.04,
    angular_speed=0.10,
    joint_speed=0.35,
    joint_acceleration=0.8,
    position_lookahead=0.002,
    orientation_lookahead=0.010,
    joint_lookahead=0.04,
)


def configure_transport_motion(phases: list[dict], spec: dict, object_names: dict) -> None:
    raw = spec.get('physical_transport_motion', {})
    if not isinstance(raw, dict) or set(raw) - set(object_names):
        raise ValueError('physical_transport_motion must map existing part ids to motion settings')
    settings = {}
    for part, values in raw.items():
        if not isinstance(values, dict) or set(values) - set(_DEFAULTS):
            raise ValueError(f'Physical transport accepts {sorted(_DEFAULTS)}')
        values = {**_DEFAULTS, **values}
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
            for v in values.values()
        ):
            raise ValueError('Physical transport rates must be positive finite numbers')
        if any(
            values[key] > limit
            for key, limit in (
                ('position_lookahead', 0.005),
                ('orientation_lookahead', 0.05),
                ('joint_lookahead', 0.12),
            )
        ):
            raise ValueError('Physical transport lookahead exceeds the bounded tracking envelope')
        settings[object_names[part]] = values
    for phase in phases:
        name, skill = phase['name'], phase.get('local_skill') or {}
        values = settings.get(skill.get('object'))
        carry = (
            name.endswith(('_pickup_clearance', '_assembly_clearance', '_transport_hover'))
            or name.rpartition('_transport_')[2].isdigit()
        )
        if values is None or not carry or not name.startswith(('base_', 'assemble_')):
            continue
        if not skill.get('requires_held_object') or not skill.get('regulate_physical_carry'):
            raise ValueError('Smooth transport requires a force-regulated physical grasp')
        skill.update(
            inherit_grasp_drive_target=True,
            grasp_drive_smooth_transport=True,
            ik_position_tolerance=1e-6,
            ik_orientation_tolerance=1e-6,
            # The coupled controller owns the reference and joint acceleration.
            physical_rotation_governor=False,
            grasp_drive_slowdown_start=0.45,
            grasp_drive_slowdown_stop=0.85,
            **{'grasp_drive_' + key: float(value) for key, value in values.items()},
        )
