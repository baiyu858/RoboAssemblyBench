"""Compile explicit, unloaded joint-home completion for both assembly arms."""
import math


def add_terminal_joint_home(phases, *, spec, robots):
    """Finish unloaded parking at measured joint-home positions."""
    raw = spec.get('physical_terminal_home', {'enabled': False})
    if not isinstance(raw, dict) or type(raw.get('enabled')) is not bool:
        raise ValueError('physical_terminal_home requires an enabled boolean')
    if not raw['enabled']:
        return
    absolute = raw.get('absolute_joint_targets', False)
    if type(absolute) is not bool:
        raise ValueError('physical_terminal_home.absolute_joint_targets must be boolean')
    from roboassemblybench.core.fabrica_canonical import (
        _initial_arm_joint_positions,
        _skill_phase,
    )

    tolerance, step = float(raw.get('joint_tolerance', 0.025)), float(raw.get('max_joint_step', 0.001))
    if not (math.isfinite(tolerance) and 0 < tolerance <= 0.05 and math.isfinite(step) and 0 < step <= 0.004):
        raise ValueError('Invalid terminal home joint tolerance or step')
    left, right = spec.get('assembly_robot', 'franka_left'), spec.get('base_robot', 'franka_right')
    authored = {r['name']: r for r in robots}
    home = {r: _initial_arm_joint_positions(authored[r]) for r in (left, right)}
    final = phases[-1]
    if not final.get('physical_unloaded_verification'):
        raise ValueError('Terminal home must precede the final unloaded verification')
    park_indices = {}
    for i, phase in enumerate(phases[:-1]):
        skill = phase.get('local_skill') or {}
        if phase['name'].endswith('_park') and skill.get('robot') in home:
            park_indices[skill['robot']] = i
    if set(park_indices) != set(home):
        raise ValueError('Terminal home requires both final parking phases')

    def home_skill(robot):
        return _skill_phase(
            skill='move_arm_to_joint_positions',
            robot=robot,
            phase_name='home',
            timeout_steps=4800,
            parameters=dict(
                joint_positions=home[robot],
                joint_position_tolerance=tolerance,
                joint_target_stable_steps=24,
                max_joint_step=step,
                max_command_joint_step=step,
                max_command_wrist_joint_step=step,
                use_command_warm_start=True,
                ik_reference_mode='command',
                limit_command_to_measured_state=True,
                max_command_tracking_error=0.06,
                max_wrist_command_tracking_error=0.06,
                gripper_command='open',
                requires_empty_arm=True,
                requires_held_object=False,
                require_success=True,
                fallback='fail',
                **(dict(unwrap_revolute_joints=False, enforce_continuous_joint_commands=False) if absolute else {}),
            ),
        )['local_skill']

    # Absolute rewinds can sweep a full turn: retain Cartesian clearance first.
    # The legacy nearest-equivalent mode keeps its existing final park behavior.
    if not absolute:
        for robot, index in park_indices.items():
            phase = phases[index]
            phase['local_skill'] = home_skill(robot)
            phase['advance'] = dict(
                type='local_skill_complete', robot=robot, skill='move_arm_to_joint_positions', min_steps=24
            )
            phase.update(
                timeout_steps=4800,
                terminal_joint_home=True,
                physical_idle_hold_anchor=False,
                physical_idle_hold_robot=None,
            )
        # Only the final support withdrawal changes; intermediate assembly paths
        # keep their existing contact choreography and pose targets.
        right_park = park_indices[right]
        retreat = phases[right_park - 1]
        if not retreat['name'].endswith('_retreat'):
            raise ValueError('Terminal right home requires a preceding clearance retreat')
        retreat['local_skill'].update(
            object=retreat['local_skill']['offset_reference_object'],
            requires_held_object=False,
            free_space_trajectory=True,
            free_space_stage='approach',
            free_space_linear_speed=0.01,
            free_space_angular_speed=0.08,
            free_space_joint_speed=0.25,
            free_space_joint_acceleration=0.6,
            free_space_position_lookahead=0.003,
            free_space_orientation_lookahead=0.02,
            free_space_joint_lookahead=0.06,
        )
        # Keep the already homed left arm there while the right opens, withdraws
        # and goes home. Never replace the right hand's earlier support command.
        for phase in phases[park_indices[left] + 1 :]:
            phase.setdefault('local_skills', {})[left] = home_skill(left)
            phase['physical_idle_hold_anchor'] = False
            phase['physical_idle_hold_robot'] = None
    verify = dict(
        name='terminal_both_arms_home',
        timeout_steps=4800,
        robot_targets={},
        local_skills={r: home_skill(r) for r in home},
        gripper_commands={r: 'open' for r in home},
        physical_idle_hold_anchor=False,
        physical_idle_hold_robot=None,
        advance=dict(
            type='all_of',
            min_steps=24,
            conditions=[
                *[dict(type='local_skill_complete', robot=r, skill='move_arm_to_joint_positions') for r in home],
                *[dict(type='gripper_open', robot=r, minimum_openness=0.95) for r in home],
            ],
        ),
    )
    phases.insert(len(phases) - 1, verify)
    final.setdefault('local_skills', {}).update({r: home_skill(r) for r in home})
    final.setdefault('gripper_commands', {}).update({r: 'open' for r in home})
