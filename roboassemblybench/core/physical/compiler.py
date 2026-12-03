"""Shared physical execution policy for canonical UR5e assembly graphs."""
from __future__ import annotations

import copy
import math

from roboassemblybench.core.physical.close_stability import (
    close_force_stability_settings,
)
from roboassemblybench.core.physical.hold_force import hold_force_settings


def apply_wait_step_limit(payload: dict, spec: dict) -> dict:
    """Cap confirmation windows after physical and RL phase compilation.

    Movement budgets, actuator ramps, safety history and learned controller
    protocols are not dwell times. Keep those intact, including checkpoint
    configuration; RL receives a separate execution-only completion window.
    """
    limit = spec.get('physical_wait_step_limit')
    if limit is None:
        return payload
    if type(limit) is not int or limit < 2:
        raise ValueError('physical_wait_step_limit must be an integer of at least 2')
    keys = {
        'stable_steps',
        'min_steps',
        'hold_steps',
        'wait_steps',
        'target_object_stable_steps',
        'target_object_settle_hold_steps',
        'close_ready_stable_steps',
        'close_force_validation_steps',
        'close_contact_stable_steps',
        'close_until_contact_min_steps',
        'close_gate_recenter_stable_steps',
        'close_force_recenter_settle_steps',
        'compliant_servo_resume_stable_steps',
        'compliant_servo_settle_stable_steps',
        'joint_target_stable_steps',
        'min_attach_steps',
        'release_min_steps',
        'resume_steps',
    }
    changes = []

    def visit(value, path):
        if isinstance(value, list):
            for i, item in enumerate(value):
                visit(item, f'{path}[{i}]')
        elif isinstance(value, dict):
            if value.get('name') == 'contact_insert_rl':
                required = value['controller_config']['seated_stable_steps']
                current = value.get('completion_stable_steps', required)
                if current > limit:
                    value['completion_stable_steps'] = limit
                    changes.append(dict(path=path + '.completion_stable_steps', before=current, after=limit))
            for key, item in list(value.items()):
                if key == 'controller_config':
                    continue  # Checked against the original trained policy.
                if (
                    (key in keys or (key == 'steps' and value.get('type') == 'timer'))
                    and type(item) is int
                    and item > limit
                ):
                    value[key] = limit
                    changes.append(dict(path=path + '.' + key, before=item, after=limit))
                elif isinstance(item, (dict, list)):
                    visit(item, path + '.' + key)

    for phase in payload['phases']:
        visit(phase, phase['name'])
    audit = dict(steps=limit, changes=changes)
    payload.setdefault('fabrica_canonical_resolved', {})['physical_wait_step_limit'] = audit
    return payload


def _apply_pickup_close_recenter_settings(phases: list, spec: dict, object_names: dict) -> None:
    """Apply after support phases copy pickup templates, keeping regrasp unchanged."""
    part_ids = {name: part for part, name in object_names.items()}
    recenter = spec.get('physical_pickup_close_recenter_enabled', {})
    if not isinstance(recenter, dict) or set(recenter) - set(object_names):
        raise ValueError('physical_pickup_close_recenter_enabled must map existing part ids to booleans.')
    if any(type(enabled) is not bool for enabled in recenter.values()):
        raise ValueError('physical_pickup_close_recenter_enabled values must be explicit booleans.')
    for phase in phases:
        skill = phase.get('local_skill') or {}
        if not phase['name'].startswith(('base_', 'assemble_')) or skill.get('name') != 'ur5e_close_gripper':
            continue
        part_id = part_ids.get(skill.get('object'))
        if part_id in recenter:
            skill['close_gate_recenter_single_finger_contact'] = recenter[part_id]


def _pickup_close_settings(spec: dict, part_id: str) -> dict:
    settings = {}
    clearance = spec.get('physical_pickup_fixture_clearance', {}).get(part_id)
    if clearance is not None:
        if (
            not isinstance(clearance, dict)
            or not clearance.get('fixture')
            or not 0 < float(clearance.get('margin_m', 0.0015)) <= 0.01
            or not 0 < float(clearance.get('joint_step', 0.005)) <= 0.01
            or not 0 <= float(clearance.get('preload_joint_travel', 0.01)) <= 0.03
        ):
            raise ValueError('Invalid physical_pickup_fixture_clearance settings')
        settings['fixture_closure_clearance'] = copy.deepcopy(clearance)
    force_min = spec.get('physical_move_close_force_min_n', {}).get(part_id)
    if force_min is not None:
        force_min = float(force_min)
        if not 4.0 <= force_min < 12.0:
            raise ValueError('physical_move_close_force_min_n must be in [4, 12) N.')
        balance_target = float(spec.get('physical_move_close_balance_target_n', {}).get(part_id, force_min))
        if not force_min <= balance_target < 12.0:
            raise ValueError('physical_move_close_balance_target_n must be between the minimum and 12 N.')
        # Qualify in the carrying controller's band and balance before capture.
        settings.update(
            close_force_low=force_min,
            close_force_min_stable=force_min,
            close_force_balance_min=balance_target,
            close_force_balance_step=0.000025,
            close_force_weak_side_preload=True,
        )
    return settings


def _move_hold_force_controls(spec: dict, phases: list, object_names: dict) -> dict:
    """Resolve opt-in force bands for moving parts without altering support."""
    part_ids = {name: part for part, name in object_names.items()}
    overrides = spec.get('physical_move_hold_force_control', {})
    if not isinstance(overrides, dict):
        raise ValueError('physical_move_hold_force_control must map moving part ids to force settings')
    moving = {
        part_ids.get(p.get('local_skill', {}).get('object'))
        for p in phases
        if p['name'].startswith('assemble_') and p.get('local_skill', {}).get('name') == 'ur5e_close_gripper'
    }
    base = spec.get('hold_force_control') or {}
    result = {}
    for part_id, settings in overrides.items():
        if not isinstance(part_id, str) or part_id not in moving or not isinstance(settings, dict):
            raise ValueError('physical_move_hold_force_control requires an existing moving part and settings mapping')
        if base.get('enabled') is not True or settings.get('enabled', True) is not True:
            raise ValueError('physical_move_hold_force_control requires enabled force maintenance')
        result[part_id] = hold_force_settings({**base, **settings})
    return result


def _insertion_release_settings(spec, success, object_names):
    release_settings = spec.get('physical_insertion_release_tolerances', {})
    if not isinstance(release_settings, dict):
        raise ValueError('physical_insertion_release_tolerances must map part ids to tolerances')
    release_settings = {str(k): v for k, v in release_settings.items()}
    for part_id, settings in release_settings.items():
        allowed = {'position_m', 'axial_m', 'lateral_m', 'orientation_rad', 'stable_steps'}
        optional = {'held_orientation_rad', 'orientation_axis', 'twist_tolerance', 'free_axial_spin'}
        if not isinstance(settings, dict) or not allowed <= set(settings) or set(settings) - allowed - optional:
            raise ValueError(f'physical_insertion_release_tolerances[{part_id}] requires {sorted(allowed)}')
        for key in allowed - {'stable_steps'}:
            value = settings[key]
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f'physical_insertion_release_tolerances[{part_id}].{key} must be positive')
        if type(settings['stable_steps']) is not int or settings['stable_steps'] < 2:
            raise ValueError('Physical insertion release needs at least two stable steps')
        entries = [e for e in success if e.get('object') == object_names.get(part_id)]
        if len(entries) != 1:
            raise ValueError(f'Physical insertion release references unknown part {part_id}')
        entry = entries[0]
        entry['position_tolerance'] = min(float(entry['position_tolerance']), float(settings['position_m']))
        entry['orientation_tolerance'] = min(float(entry['orientation_tolerance']), float(settings['orientation_rad']))
        held = settings.get('held_orientation_rad')
        if held is not None and (
            isinstance(held, bool)
            or not isinstance(held, (int, float))
            or not math.isfinite(held)
            or not 0 < held <= math.pi
        ):
            raise ValueError('Invalid held_orientation_rad')
        if 'orientation_axis' in settings or 'twist_tolerance' in settings:
            from toolkits.factory_dual_franka_assembly.planner_primitives import (
                axis_rotation_error,
            )

            axis_rotation_error([1, 0, 0, 0], [1, 0, 0, 0], settings.get('orientation_axis'))
            twist = settings.get('twist_tolerance', 0)
            if isinstance(twist, bool) or not isinstance(twist, (int, float)) or not 0 < twist <= math.pi:
                raise ValueError('Invalid released twist_tolerance')
            entry.update(
                orientation_axis=copy.deepcopy(settings['orientation_axis']),
                twist_tolerance=float(settings['twist_tolerance']),
            )
        free = settings.get('free_axial_spin', False)
        if type(free) is not bool or (free and entry.get('twist_tolerance') != math.pi):
            raise ValueError('free_axial_spin requires a boolean and unrestricted released axial rotation')
        if free:
            entry['free_axial_spin'] = True
    return release_settings


def _apply_seated_release_gate(skill, release_settings, part_ids):
    precision = release_settings.get(part_ids.get(skill.get('object')))
    if (
        precision is None
        or not skill.get('target_object_final_target')
        or skill.get('target_object_target') != skill['target_object_final_target']
    ):
        return
    # Complete the seated endpoint while still grasped. Legacy relaxed gates
    # can otherwise release several millimetres high.
    for key in list(skill):
        if key.startswith('relaxed_'):
            skill.pop(key)
    skill.update(
        position_tolerance=float(precision['position_m']),
        target_object_position_tolerance=float(precision['position_m']),
        target_object_axial_position_tolerance=float(precision['axial_m']),
        target_object_lateral_position_tolerance=float(precision['lateral_m']),
        target_object_orientation_tolerance=float(precision.get('held_orientation_rad', precision['orientation_rad'])),
        target_object_stable_steps=precision['stable_steps'],
        cartesian_position_step=0.00008,
        target_object_servo_position_command_lookahead=0.0005,
        target_object_servo_position_command_accumulation_step=0.00008,
        target_object_servo_position_command_gate_overdrive=False,
        compliant_servo_max_position_step=0.00008,
        compliant_servo_position_command_lookahead=0.0005,
        compliant_servo_position_command_accumulation_step=0.00008,
        compliant_servo_position_command_gate_overdrive=False,
    )


def compile_physical_phases(  # noqa: C901
    phases: list[dict], *, success: list[dict], spec: dict, object_names: dict, fixture_settle_name: str
) -> None:
    """Convert canonical pick/carry/release phases without task-specific choreography."""
    part_ids = {name: part for part, name in object_names.items()}
    contact_geometry = spec.get('physical_contact_geometry_overrides', {})
    if (
        not isinstance(contact_geometry, dict)
        or set(contact_geometry) - set(object_names)
        or any(value not in ('box_faces', 'force_patch') for value in contact_geometry.values())
    ):
        raise ValueError('physical_contact_geometry_overrides must map existing parts to box_faces or force_patch')
    close_stability = close_force_stability_settings(spec.get('close_force_stability', {'enabled': False}))
    if close_stability.get('hysteresis_margin', 0.0) >= 4.0 - 0.1:
        raise ValueError('close_force_stability release threshold must exceed the 0.1 N contact threshold.')
    idle_hold = spec.get('physical_idle_hold_anchor', False)
    if not isinstance(idle_hold, bool):
        raise ValueError('physical_idle_hold_anchor must be an explicit boolean.')
    if not isinstance(spec.get('physical_idle_hold_both_arms', False), bool):
        raise ValueError('physical_idle_hold_both_arms must be an explicit boolean.')
    release_settings = _insertion_release_settings(spec, success, object_names)
    points = spec.get('physical_success_reference_points_m', {})
    if not isinstance(points, dict):
        raise ValueError('physical_success_reference_points_m must map part ids to CAD-local points')
    known = {entry['object'] for entry in success}
    hold_angle_overrides = spec.get('physical_hold_orientation_slip_tolerances_rad', {})
    if not isinstance(hold_angle_overrides, dict):
        raise ValueError('physical_hold_orientation_slip_tolerances_rad must map part ids to radians')
    hold_angle_overrides = {str(key): value for key, value in hold_angle_overrides.items()}
    for part_id, value in hold_angle_overrides.items():
        if (
            object_names.get(str(part_id)) not in known
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 < value <= math.pi
        ):
            raise ValueError(
                'physical_hold_orientation_slip_tolerances_rad requires existing parts and (0, pi] radians'
            )
    for part_id, point in points.items():
        if (
            object_names.get(str(part_id)) not in known
            or not isinstance(point, (list, tuple))
            or len(point) != 3
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in point)
        ):
            raise ValueError('Invalid physical success reference point')
    for entry in success:
        key = part_ids.get(entry['object'])
        if key in points:
            entry['position_reference_point'] = copy.deepcopy(points[key])
    goals = {entry['object']: copy.deepcopy(entry) for entry in success}
    stable_steps = int(spec.get('physical_settle_steps', 120))
    if stable_steps < 2:
        raise ValueError('physical_settle_steps must be at least 2.')
    motion_timeout = spec.get('physical_motion_min_timeout_steps', 0)
    if type(motion_timeout) is not int or motion_timeout < 0:
        raise ValueError('physical_motion_min_timeout_steps must be a nonnegative integer.')
    rotation_limits = {
        key: float(spec.get(key, default))
        for key, default in (
            ('physical_rotation_speed', 0.10),
            ('physical_rotation_acceleration', 0.30),
            ('physical_rotation_lookahead', 0.010),
        )
    }
    if not all(math.isfinite(value) and value > 0 for value in rotation_limits.values()):
        raise ValueError('physical_rotation limits must be finite and positive.')
    if rotation_limits['physical_rotation_lookahead'] >= math.pi:
        raise ValueError('physical_rotation_lookahead must be less than pi.')
    transport_rotation_limits = dict(rotation_limits)
    for kind in ('speed', 'acceleration'):
        key = f'physical_transport_rotation_{kind}'
        value = spec.get(key, rotation_limits[f'physical_rotation_{kind}'])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive.')
        transport_rotation_limits[f'physical_rotation_{kind}'] = float(value)
    contact_policy = {
        'continuous_physics': True,
        'hold_force_regulation': True,
        'require_force_contact': True,
        'require_dual_force_contact': True,
        'require_pair_force_contact': True,
        'require_opposing_force_contact': True,
        'measure_force_contact': True,
        'require_strict_physical_contact': True,
        'require_dual_finger_contact': True,
        'allow_cross_axis_dual_finger_contact': False,
        # Each grasp retains its own part-local contact box. Unlike Beam, these
        # parts do not all pinch along the same assembly-coordinate axis.
        'physical_contact_axes': 'x,y,z',
        'contact_box_min_half_extent': 1e-6,
        'physical_contact_interior_scale': 1.0,
        'physical_contact_interior_margin': 0.0,
        'finger_contact_distance': 0.0035,
        'physical_attach_surface_gap': 0.0035,
        'contact_force_threshold': 0.10,
        'allow_jaw_width_completion': False,
        'allow_jaw_width_contact_for_physical_grasp': False,
        'allow_closed_gripper_completion': False,
        'use_joint_stall_for_close_until_contact': False,
        'allow_initial_strict_contact_for_short_close': False,
        'allow_initial_strict_contact_without_closure': False,
        'allow_caging_contact_for_physical_grasp': False,
        'allow_caging_hold_for_physical_grasp': False,
        'hold_grace_allow_missing_contact': False,
        'hold_grace_steps': 0,
        # Freeze a material point at confirmed bilateral contact, not the raw
        # OBJ origin (which moves when a part rotates about its grasp).
        'hold_position_slip_reference': 'grasp_point',
        'hold_position_slip_tolerance': 0.003,
        'hold_orientation_slip_tolerance': 0.0872664626,
        'close_force_low': 4.0,
        'close_force_high': 12.0,
        'close_force_limit': 40.0,
        # Capture requires both fingers in band. Initial base and cloned support
        # closes must preload the weak side, just like the moving-part closes.
        'close_force_weak_side_preload': True,
        'close_force_joint_rate': 0.025,
        'close_force_unload_rate': 0.06,
        'close_force_max_command_lead': 0.001,
        'close_force_max_seek': 0.03,
        # The nominal close preset is not a physical jaw-travel limit. Thin
        # tabs may need the remaining travel, bounded by closed joint position.
        'physical_gripper_min_openness': 0.0,
    }
    hold_config = spec.get('hold_force_control')
    if hold_config is not None:
        if not isinstance(hold_config, dict) or not isinstance(hold_config.get('enabled'), bool):
            raise ValueError('hold_force_control requires an explicit enabled boolean.')
        if hold_config['enabled']:
            contact_policy['hold_force_control'] = hold_force_settings(hold_config)
    move_hold_controls = _move_hold_force_controls(spec, phases, object_names)

    def settle_phase(name: str, objects: list, robot: str | None = None) -> dict:
        return {
            'name': name,
            'timeout_steps': max(1200, stable_steps * 4),
            'robot_targets': {},
            'gripper_commands': {} if robot is None else {robot: 'open'},
            'advance': {
                'type': 'physical_settle',
                'objects': copy.deepcopy(objects),
                'stable_steps': stable_steps,
                'linear_velocity_threshold': 0.01,
                'angular_velocity_threshold': 0.1,
                'position_drift_tolerance': 0.002,
                'orientation_drift_tolerance': 0.03,
            },
        }

    result = [settle_phase(fixture_settle_name, list(goals))]
    releases = {}
    for phase in phases:
        old_name = phase['name']
        # Free parts stay dynamic from reset through release. Removing the
        # initial pin alone is insufficient: close stages can re-pin the base.
        locks = phase.pop('lock', [])
        for key in ('fixture_lock', 'unlock_after_steps', 'kinematic_carry', 'gripper_sibling_filters'):
            phase.pop(key, None)
        if any(not entry.get('enabled', True) for entry in phase.get('object_collisions', [])):
            raise ValueError(f'{old_name}: continuous physics cannot disable object collision.')
        if any(not entry.get('enabled', True) for entry in phase.get('object_gravity', [])):
            raise ValueError(f'{old_name}: continuous physics cannot disable gravity.')
        if any(entry.get('enabled', True) for entry in phase.get('collision_filters', [])):
            raise ValueError(f'{old_name}: continuous physics cannot filter contact pairs.')

        skill = phase.get('local_skill', {})
        for attach in phase.get('attach', []):
            attach.update(contact_policy)
            part_id = part_ids.get(attach.get('object'))
            if part_id in contact_geometry:
                attach['physical_contact_geometry'] = contact_geometry[part_id]
            if part_id in hold_angle_overrides:
                attach['hold_orientation_slip_tolerance'] = float(hold_angle_overrides[part_id])
                attach['hold_orientation_slip_limit_override'] = True
            if part_id in move_hold_controls:
                attach['hold_force_control'] = copy.deepcopy(move_hold_controls[part_id])
            recovery = spec.get('physical_contact_recovery', {}).get(part_ids.get(attach.get('object')))
            if recovery:
                steps, gap = recovery['steps'], float(recovery['maximum_surface_gap_m'])
                if type(steps) is not int or not 0 < steps <= 48 or not 0 < gap <= 0.001:
                    raise ValueError('Invalid bounded physical_contact_recovery settings')
                attach.update(contact_recovery_steps=steps, contact_recovery_max_surface_gap=gap)
            attach.update(
                attachment_mode='pure_physical_grasp',
                attachment_relative_pose_source='current',
                disable_collision_on_attach=False,
                filter_gripper_collisions_on_attach=False,
                release_lock_on_attach=True,
                release_open_openness=0.95,
            )
            # Attach/close use the same part-specific geometry and force gate.
            for key in ('contact_box_offset', 'contact_box_scale'):
                skill[key] = copy.deepcopy(attach[key])

        if skill.get('name') == 'ur5e_close_gripper':
            part_id = part_ids.get(skill.get('object'))
            skill.update(contact_policy)
            if part_id in contact_geometry:
                skill['physical_contact_geometry'] = contact_geometry[part_id]
            if part_id in hold_angle_overrides:
                skill['hold_orientation_slip_tolerance'] = float(hold_angle_overrides[part_id])
            if part_id in move_hold_controls:
                skill['hold_force_control'] = copy.deepcopy(move_hold_controls[part_id])
            if close_stability['enabled']:
                skill['close_force_stability'] = copy.deepcopy(close_stability)
            else:
                skill.pop('close_force_stability', None)
            skill.update(
                close_force_regulation=True,
                close_force_seek_until_contact=True,
                close_force_require_clamp_band=True,
                close_gate_freeze_at_start=True,
                close_gate_local_ik=True,
                close_gate_local_ik_radius=0.04,
                close_gate_track_object_during_close=False,
                close_ready_stable_steps=24,
                close_position_tolerance=0.001,
                close_orientation_tolerance=0.02,
                close_gate_stationary_position_tolerance=0.0001,
                close_gate_stationary_orientation_tolerance=0.002,
                close_pose_gate_timeout_steps=720,
                ik_position_tolerance=0.000005,
                ik_orientation_tolerance=0.001,
                close_force_min_stable=4.0,
                close_force_validation_steps=96,
                close_contact_stable_steps=96,
                close_contact_hold_squeeze_margin=0.0,
                close_until_contact_timeout_steps=1200,
                close_approach_joint_rate=0.10,
                close_approach_joint_margin=0.06,
                close_gate_recenter_stable_steps=4,
                close_gate_recenter_step=0.0002,
                close_gate_recenter_max_offset=0.002,
                close_force_recenter_measure_progress=True,
                close_force_recenter_stop_on_bilateral=True,
                close_force_recenter_adaptive_step=True,
                close_force_recenter_settle_steps=8,
                close_force_recenter_timeout_steps=240,
            )
            skill.update(_pickup_close_settings(spec, part_id))
            phase['timeout_steps'] = max(int(phase['timeout_steps']), 2000)
        elif skill.get('requires_held_object'):
            # Speed up only high-clearance transport. Pickup departure, lift,
            # final hover, placement and insertion retain their original rates.
            high_transport = old_name.endswith('_assembly_clearance') or old_name.rpartition('_transport_')[2].isdigit()
            phase_rotation_limits = transport_rotation_limits if high_transport else rotation_limits
            skill.update(
                continuous_physics=True,
                regulate_physical_carry=True,
                gripper_command='contact_hold',
                track_published_grasp_command=True,
                use_arm_ik_controller=False,
                allow_initial_ik_branch_jump=False,
                ik_reference_mode='command',
                max_command_joint_step=0.008,
                max_command_wrist_joint_step=0.008,
                physical_rotation_governor=True,
                cartesian_orientation_command_warm_start=False,
                cartesian_orientation_command_lookahead=rotation_limits['physical_rotation_lookahead'],
                orientation_first_before_translation=False,
                lock_transport_ik_target=False,
                ik_retry_with_measured_state=False,
                **phase_rotation_limits,
            )
            # The governor brakes toward its measured-pose lookahead boundary.
            # Its speed cap is not the achieved speed: reserve half the usable
            # lookahead for tracking lag and budget with the same discrete
            # braking law. This is a finite scheduling allowance, not a promise
            # of convergence under contact/IK obstruction.
            acceleration = phase_rotation_limits['physical_rotation_acceleration']
            interval_dv = acceleration / 240
            usable_lookahead = 0.9 * rotation_limits['physical_rotation_lookahead']
            budget_speed = min(
                phase_rotation_limits['physical_rotation_speed'],
                math.sqrt(interval_dv**2 + acceleration * usable_lookahead) - interval_dv,
            )
            rotation_steps = math.ceil(240 * (math.pi / budget_speed + 2 * budget_speed / acceleration + 5.0))
            phase['timeout_steps'] = max(int(phase['timeout_steps']), rotation_steps, motion_timeout)
            # Fixed-joint relaxation/capture can skip insertion waypoints and
            # jump to release. A friction grasp must satisfy the ordinary goal.
            for key in list(skill):
                if key.startswith('relax_fixed_attachment_') or key in {
                    'keep_fixed_attachment_until_release_lock',
                    'insertion_capture_transition_phase',
                    'insertion_capture_transition_position_tolerance',
                }:
                    skill.pop(key)
            if skill.get('relative_to_current_tcp'):
                skill.update(
                    inherit_grasp_drive_target=True,
                    grasp_drive_position_lookahead=0.002,
                    cartesian_position_step=0.00025,
                    ik_position_tolerance=0.000005,
                    ik_orientation_tolerance=0.001,
                )
                phase['timeout_steps'] = max(int(phase['timeout_steps']), 4000)

            _apply_seated_release_gate(skill, release_settings, part_ids)
            part_id = part_ids.get(skill.get('object'))
            if (
                part_id in spec.get('physical_insertion_entry_offsets_m', {})
                and skill.get('target_object_target') == f'part_{part_id}_insert_00'
            ):
                for key in list(skill):
                    if key.startswith('relaxed_'):
                        skill.pop(key)
                skill.update(
                    position_tolerance=0.001,
                    target_object_position_tolerance=0.001,
                    target_object_axial_position_tolerance=0.001,
                    target_object_lateral_position_tolerance=0.001,
                    target_object_orientation_tolerance=0.03,
                    target_object_stable_steps=24,
                    target_object_capture_requires_tcp=False,
                    target_object_servo_position_command_lookahead=0.0005,
                    compliant_servo_position_command_lookahead=0.0005,
                )

        if old_name.endswith('_release_and_lock'):
            prefix = old_name.removesuffix('_release_and_lock')
            lock = locks[0]
            robot = next(iter(phase['gripper_commands']))
            assembled = phase['advance']['objects']
            releases[prefix] = (lock, robot, assembled)
            phase['name'] = f'{prefix}_release'
            phase['advance'] = {
                'type': 'all_of',
                'min_steps': 24,
                'conditions': [
                    {'type': 'objects_released', 'objects': assembled},
                    {'type': 'gripper_open', 'robot': robot, 'minimum_openness': 0.95},
                ],
            }
        result.append(phase)
        if old_name.endswith('_park') and old_name.removesuffix('_park') in releases:
            prefix = old_name.removesuffix('_park')
            lock, robot, assembled = releases[prefix]
            result.append(settle_phase(f'{prefix}_unloaded_settle', [goals[name] for name in assembled], robot))
            if lock.get('rebase_targets'):
                result.append(
                    {
                        'name': f'{prefix}_rebase_targets',
                        'timeout_steps': 120,
                        'robot_targets': {},
                        'gripper_commands': {robot: 'open'},
                        'rebase_from_object': {
                            'object': lock['object'],
                            'anchor_target': lock['target'],
                            'targets': copy.deepcopy(lock['rebase_targets']),
                            'position_tolerance': lock['position_tolerance'],
                            'orientation_tolerance': lock['orientation_tolerance'],
                            'require_released': True,
                        },
                        'advance': {'type': 'targets_rebased', 'object': lock['object']},
                    }
                )
    if not result[-1]['name'].endswith('_unloaded_settle'):
        raise ValueError('Physical execution must retain its final retreat, park and unloaded settling window.')
    phases[:] = result


def finalize_physical_phases(phases: list[dict], *, spec: dict, object_names: dict) -> None:
    """Apply execution guards after task support/withdrawal phases have been added."""
    from .pickup import add_pickup_clearance
    from .release_motion import (
        annotate_release_stabilization,
        configure_release_control,
    )
    from .transport import configure_transport_motion
    from .withdrawal import add_release_clearance

    add_pickup_clearance(phases, spec, object_names)
    configure_transport_motion(phases, spec, object_names)
    add_release_clearance(phases, spec, object_names)
    configure_release_control(phases, spec, object_names)
    empty_motion_scale = spec.get('physical_empty_motion_speed_scale', 1.0)
    if (
        isinstance(empty_motion_scale, bool)
        or not isinstance(empty_motion_scale, (int, float))
        or not math.isfinite(empty_motion_scale)
        or empty_motion_scale <= 0
    ):
        raise ValueError('physical_empty_motion_speed_scale must be positive and finite.')
    idle_hold = spec.get('physical_idle_hold_anchor', False)
    for phase in phases:
        if any(phase.get(key) for key in ('lock', 'fixture_lock', 'kinematic_carry')):
            raise ValueError(f'{phase["name"]}: task choreography reintroduced a nonphysical constraint')
        for attach in phase.get('attach', []):
            if (
                attach.get('attachment_mode') != 'pure_physical_grasp'
                or attach.get('disable_collision_on_attach')
                or attach.get('filter_gripper_collisions_on_attach')
            ):
                raise ValueError(f'{phase["name"]}: task choreography requires a collidable physical grasp')
    _apply_pickup_close_recenter_settings(phases, spec, object_names)
    annotate_release_stabilization(phases, spec.get('physical_released_stabilization_threshold'))
    phases[-1]['physical_unloaded_verification'] = True
    idle_scope = [str(spec.get('assembly_robot', 'franka_left'))]
    both_arms = spec.get('physical_idle_hold_both_arms', False)
    if both_arms:
        idle_scope.append(str(spec.get('base_robot', 'franka_right')))
    for index, phase in enumerate(phases):
        skill = phase.get('local_skill') or {}
        if empty_motion_scale != 1.0 and skill.get('free_space_trajectory') and not skill.get('requires_held_object'):
            for rate in ('linear_speed', 'angular_speed', 'joint_speed', 'joint_acceleration'):
                key = 'free_space_' + rate
                if key in skill:
                    skill[key] *= empty_motion_scale
        active = {
            skill.get('robot'),
            *(phase.get('local_skills') or {}),
            *(robot for robot, target in (phase.get('robot_targets') or {}).items() if target is not None),
        }
        waiting = [robot for robot in idle_scope if robot not in active] if idle_hold and index > 0 else []
        phase['physical_idle_hold_anchor'] = bool(waiting)
        phase['physical_idle_hold_robot'] = waiting[0] if len(waiting) == 1 else None
        if both_arms:
            phase['physical_idle_hold_robots'] = waiting
    from toolkits.factory_dual_franka_assembly.manipulation_stabilization import (
        annotate_active_parts,
    )

    annotate_active_parts(phases)
