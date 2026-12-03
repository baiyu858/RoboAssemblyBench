"""Configure physical jaw release and measure allowed bearing motion."""
import math

import numpy as np

from toolkits.factory_dual_franka_assembly.planner_primitives import quat_rotate


def set_limited_release(phase, *, robot, object_name, openness, minimum_openness, clear_force_steps):
    phase['local_skill']['release_openness'] = openness
    phase['physical_gripper_release'] = dict(
        robot=robot,
        object=object_name,
        minimum_openness=minimum_openness,
        clear_force_steps=clear_force_steps,
    )

    def update_open_gate(condition):
        if condition.get('type') == 'gripper_open' and condition.get('robot') == robot:
            condition['minimum_openness'] = minimum_openness
        for child in condition.get('conditions', []):
            update_open_gate(child)

    update_open_gate(phase['advance'])


def configure_release_control(phases, spec, object_names):
    controls = spec.get('physical_release_control', {})
    if not isinstance(controls, dict) or set(controls) - set(object_names):
        raise ValueError('physical_release_control must map existing part ids to release settings')
    by_object = {}
    for part, control in controls.items():
        required = {'joint_rate', 'timeout_steps'}
        limited = {'openness', 'minimum_openness', 'clear_force_steps'}
        if not isinstance(control, dict) or set(control) not in (required, required | limited):
            raise ValueError('Physical release requires joint_rate and timeout_steps')
        rate, timeout = control['joint_rate'], control['timeout_steps']
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('Release joint_rate must be finite and positive')
        if type(timeout) is not int or timeout < 1:
            raise ValueError('Release timeout_steps must be a positive integer')
        if 'openness' in control:
            apertures = control['minimum_openness'], control['openness']
            steps = control['clear_force_steps']
            if (
                any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in apertures)
                or not 0 < apertures[0] <= apertures[1] < 1
                or type(steps) is not int
                or steps < 2
            ):
                raise ValueError('Invalid limited release openness or contact stability window')
        by_object[object_names[part]] = control
    seen = set()
    for phase in phases:
        for entry in phase.get('detach', []):
            name = entry['object']
            if name not in by_object:
                continue
            skill = phase.get('local_skill', {})
            if skill.get('name') != 'ur5e_release_supported_part' or skill.get('object') != name:
                raise ValueError(f'{phase["name"]}: controlled release requires the physical release skill')
            control = by_object[name]
            skill['release_joint_rate'] = float(control['joint_rate'])
            phase['timeout_steps'] = control['timeout_steps']
            if 'openness' in control:
                robot = skill['robot']
                set_limited_release(
                    phase,
                    robot=robot,
                    object_name=name,
                    openness=control['openness'],
                    minimum_openness=control['minimum_openness'],
                    clear_force_steps=control['clear_force_steps'],
                )
                retreat_name = phase['name'].removesuffix('_release') + '_retreat'
                retreat = next((p for p in phases if p['name'] == retreat_name), None)
                if retreat is None or retreat.get('local_skill', {}).get('robot') != robot:
                    raise ValueError(f'{phase["name"]}: limited release requires the inserting arm retreat')
                retreat['local_skill']['gripper_command'] = control['openness']
                retreat.setdefault('gripper_commands', {})[robot] = control['openness']
            seen.add(name)
    if set(by_object) - seen:
        raise ValueError('Physical release settings did not match a real detach phase')


def annotate_release_stabilization(phases, threshold):
    """Restore native low-energy contact stabilization only for released parts."""
    if threshold is None:
        return
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError('Released stabilization threshold must be finite and nonnegative')
    for phase in phases:
        released = {entry['object'] for entry in phase.get('detach', [])}
        advance = phase.get('advance', {})
        if advance.get('type') in ('physical_settle', 'supported_settle'):
            released.update(
                entry['object']
                for entry in advance.get('objects', [])
                if isinstance(entry, dict) and entry.get('require_released', True)
            )
        # A detached part must not keep manipulation settings throughout both
        # arms' withdrawal and homing. It remains dynamic and collidable.
        for name in released:
            phase.setdefault('object_stabilization_thresholds', {})[name] = float(threshold)


def free_spin_metrics(metrics, orientation, entry):
    """Retain translation and transverse angular motion; preserve raw readings."""
    if not isinstance(entry, dict) or not entry.get('free_axial_spin', False):
        return metrics
    if not metrics.get('valid'):
        return dict(metrics, is_static=False)
    if entry.get('twist_tolerance') != math.pi:
        raise ValueError('Free axial spin requires an explicit unrestricted twist tolerance')
    axis = np.asarray(entry.get('orientation_axis'), dtype=float)
    angular = np.asarray(metrics.get('angular_velocity'), dtype=float)
    if (
        axis.shape != (3,)
        or angular.shape != (3,)
        or not np.all(np.isfinite(axis))
        or not np.all(np.isfinite(angular))
        or np.linalg.norm(axis) < 1e-9
    ):
        raise ValueError('Free axial spin requires a valid axis and native angular velocity')
    world_axis = quat_rotate(orientation, axis / np.linalg.norm(axis))
    speed = float(np.linalg.norm(angular - np.dot(angular, world_axis) * world_axis))
    return dict(
        metrics,
        raw_angular_speed=metrics['angular_speed'],
        angular_speed=speed,
        free_axial_spin=True,
        is_static=bool(
            metrics.get('valid')
            and metrics['linear_speed'] <= metrics.get('linear_threshold', 0.01)
            and speed <= metrics.get('angular_threshold', 0.1)
        ),
    )
