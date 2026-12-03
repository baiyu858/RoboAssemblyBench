"""Compile explicit physical support cycles for canonical assembly stages."""
from __future__ import annotations

import copy
import math

from roboassemblybench.core.physical.support import SupportBinding
from toolkits.factory_dual_franka_assembly.planner_primitives import quat_rotate
from toolkits.factory_dual_franka_assembly.ur5e_skill_api import UR5E_ASSEMBLY_ADAPTER


def _for_robot(template, robot):
    phase = copy.deepcopy(template)
    original = phase['local_skill']['robot']

    def remap(value):
        if isinstance(value, dict):
            for key in list(value):
                item = value.pop(key)
                value[robot if key == original else key] = remap(item)
        elif isinstance(value, list):
            value[:] = [remap(item) for item in value]
        elif isinstance(value, str) and value == original:
            return robot
        return value

    return remap(phase)


def _support_starts(stages, by_name, hold_between_insertions):
    starts = {
        prefix + '_' + binding.get('start_before', 'move_above'): (prefix, binding)
        for prefix, binding in stages.items()
    }
    if set(starts) - set(by_name):
        raise ValueError('Support start_before must select an existing assembly phase')
    if hold_between_insertions and any(
        binding.get('start_before', 'move_above') != 'move_above' for binding in stages.values()
    ):
        raise ValueError('Deferred support requires separate insertion support cycles')
    return starts


def _hold_during_regrasp(phases, robot, skill):
    for phase in phases:
        phase.setdefault('local_skills', {})[robot] = copy.deepcopy(skill)
        phase.setdefault('gripper_commands', {})[robot] = 'contact_hold'


def _park_for_robot(phases, robot):
    matches = [p for p in phases if p['name'].endswith('_park') and p.get('local_skill', {}).get('robot') == robot]
    if not matches:
        raise ValueError(f'Missing parking geometry for support robot {robot}')
    return copy.deepcopy(matches[-1])


def _coarse_support_phase(template, prefix, stage, settings):
    motion = 'height' if stage == 'lift' and settings.get('coarse_height_mode') == 'exact' else stage
    phase = copy.deepcopy(template)
    phase.update(name=prefix + '_coarse_' + motion, timeout_steps=4000)
    phase['local_skill'].update(
        free_space_trajectory=True,
        free_space_stage=motion,
        coarse_tcp_height_above_base_origin_m=settings['coarse_tcp_height_above_base_origin_m'],
        position_tolerance=0.003,
        orientation_tolerance=0.025,
        free_space_linear_speed=settings['coarse_transfer_speed_m_s'] if stage == 'transfer' else 0.06,
        free_space_angular_speed=0.35,
        free_space_joint_speed=0.60,
        free_space_joint_acceleration=1.2,
        free_space_position_lookahead=0.015,
        free_space_orientation_lookahead=0.06,
        free_space_joint_lookahead=0.12,
        trace_pregrasp=True,
    )
    if motion == 'height':
        phase['local_skill'].update(lock_target_position=True, lock_target_orientation=True)
    return phase


def _coarse_support_phases(template, prefix, settings):
    stages = (
        ('lift', 'transfer') if settings.get('coarse_orientation_during_transfer') else ('lift', 'orient', 'transfer')
    )
    return [_coarse_support_phase(template, prefix, stage, settings) for stage in stages]


def compile_support_cycles(
    phases: list[dict],
    *,
    stages: dict,
    hold_between_insertions: bool = False,
    smooth_release_retreat: bool = False,
    park_joint_positions: dict | None = None,
) -> None:
    """Insert real regrasp/hold/release cycles from explicit stage bindings.

    Geometry and object ownership are supplied by the task adapter. Copying a
    pickup template preserves the shared force/pose gates, never its object pose.
    """
    if not stages:
        return
    from roboassemblybench.core.fabrica_canonical import _skill_phase

    # Earlier cycles add live support skills to the output phases. Later
    # regrasp templates must not inherit those already-released grasps.
    by_name = {p['name']: copy.deepcopy(p) for p in phases}
    starts = _support_starts(stages, by_name, hold_between_insertions)
    suffixes = ('move_above', 'preshape', 'descend', 'close_and_attach')
    if hold_between_insertions:
        expected = {
            p['name'].removesuffix('_move_above')
            for p in phases
            if p['name'].startswith('assemble_') and p['name'].endswith('_move_above')
        }
        if set(stages) != expected or any(value != next(iter(stages.values())) for value in stages.values()):
            raise ValueError('Continuous support requires the same object, robots and grasp for every insertion')

    def configure(binding):
        settings = binding['grasp']
        template_prefix = binding['template_prefix']
        if any(template_prefix + '_' + suffix not in by_name for suffix in (*suffixes, 'park')):
            raise ValueError(f'Missing support pickup template: {template_prefix}')
        templates = {s: _for_robot(by_name[template_prefix + '_' + s], binding['robot']) for s in suffixes}
        outward = [-float(x) for x in quat_rotate(settings['tcp_in_object_orientation'], [0.0, 0.0, 1.0])]
        offset = [settings['approach_distance_m'] * x for x in outward]
        grasp = {
            key: copy.deepcopy(settings[source])
            for key, source in (
                ('grasp_relative_position', 'object_in_tcp_position'),
                ('grasp_relative_orientation', 'object_in_tcp_orientation'),
            )
        }
        contact = {
            key: copy.deepcopy(settings[key])
            for key in ('contact_box_offset', 'contact_box_scale', 'jaw_width_thickness_m')
        }
        contact['physical_contact_axes'] = settings.get('physical_contact_axes', 'y')
        return settings, templates, offset, grasp, contact

    result = []
    active = None

    def hold_skill(robot=None, object_name=None):
        return {
            'name': 'ur5e_hold_part_end',
            'adapter': UR5E_ASSEMBLY_ADAPTER,
            'robot': robot or support_robot,
            'object': object_name or support_object,
            'requires_held_object': True,
            'hold_previous_grasp_command': True,
            'regulate_physical_carry': True,
            'continuous_physics': True,
            'track_published_grasp_command': True,
            'use_arm_ik_controller': False,
            'gripper_command': 'contact_hold',
            'require_success': True,
            'fallback': 'fail',
            'max_command_tracking_error': 0.18,
            'max_wrist_command_tracking_error': 0.12,
        }

    def support_pick(prefix):
        output = []
        for suffix in suffixes:
            p = copy.deepcopy(templates[suffix])
            p.update(name=prefix + '_' + suffix, support_cycle=prefix)
            skill = p['local_skill']
            skill.update(
                robot=support_robot,
                object=support_object,
                require_success=True,
                fallback='fail',
                align_grasp_axis_to_world_down=False,
                use_arm_ik_controller=False,
            )
            if suffix != 'preshape':
                skill.update(copy.deepcopy(grasp))
            if suffix == 'move_above':
                for key in list(skill):
                    if key.startswith('prealign_'):
                        skill.pop(key)
                skill.update(
                    offset=offset,
                    offset_frame='object',
                    orientation_first_before_translation=False,
                    cartesian_position_step=0.001,
                    cartesian_orientation_step=0.004,
                    max_command_joint_step=0.006,
                    max_command_wrist_joint_step=0.006,
                    position_tolerance=0.002,
                    orientation_tolerance=0.025,
                )
                # Last-published FK drives each reference, rather than a tiny
                # step continually restarted from the measured position.
                output.extend(_coarse_support_phases(p, prefix, settings))
                skill.update(
                    free_space_trajectory=True,
                    free_space_stage='lower',
                    coarse_tcp_height_above_base_origin_m=settings['coarse_tcp_height_above_base_origin_m'],
                    free_space_linear_speed=0.025,
                    free_space_angular_speed=0.15,
                    free_space_joint_speed=0.35,
                    free_space_joint_acceleration=0.8,
                    free_space_position_lookahead=0.005,
                    free_space_orientation_lookahead=0.03,
                    free_space_joint_lookahead=0.10,
                    trace_pregrasp=True,
                )
                p['timeout_steps'] = max(p['timeout_steps'], 4000)
            elif suffix == 'preshape':
                skill.update(gripper_openness=0.75, minimum_gripper_openness=0.60)
            elif suffix == 'descend':
                skill.update(
                    gripper_command=0.75,
                    cartesian_position_step=0.00025,
                    cartesian_orientation_step=0.002,
                    max_command_joint_step=0.004,
                    max_command_wrist_joint_step=0.004,
                    position_tolerance=0.001,
                    relaxed_position_tolerance=0.001,
                    orientation_tolerance=0.02,
                )
                skill.update(
                    free_space_trajectory=True,
                    free_space_stage='approach',
                    free_space_linear_speed=0.01,
                    free_space_angular_speed=0.08,
                    free_space_joint_speed=0.25,
                    free_space_joint_acceleration=0.6,
                    free_space_position_lookahead=0.003,
                    free_space_orientation_lookahead=0.02,
                    free_space_joint_lookahead=0.06,
                    trace_pregrasp=True,
                )
                p['timeout_steps'] = max(p['timeout_steps'], 4000)
            else:
                skill.update(copy.deepcopy(contact), preclose_openness=0.75)
                attach = p['attach'][0]
                attach.update(copy.deepcopy(contact), object=support_object, robot=support_robot)
                attach['target'].update(
                    offset=copy.deepcopy(settings['tcp_in_object_position']),
                    orientation=copy.deepcopy(settings['tcp_in_object_orientation']),
                )
            output.append(p)
        support = SupportBinding(
            robot=support_robot,
            inserting_robot=inserting_robot,
            object=support_object,
            cycle=prefix,
            max_position_drift=binding.get('max_position_drift', 0.003),
            max_orientation_drift=binding.get('max_orientation_drift', 0.0872664626),
            contact_box_offset=tuple(settings['contact_box_offset']),
            contact_box_scale=tuple(settings['contact_box_scale']),
        ).to_dict()
        output.append(
            {
                'name': prefix + '_ready',
                'timeout_steps': 1200,
                'robot_targets': {},
                'local_skill': hold_skill(),
                'gripper_commands': {support_robot: 'contact_hold'},
                'support_binding': support,
                'support_cycle': prefix,
                'advance': {'type': 'support_ready'},
            }
        )
        return output, support

    def support_release(prefix, *, skip_joint_home):
        # The inserting arm has already opened, retreated and parked.
        # Release support by opening the loaded jaw.
        release = {
            'name': prefix + '_release',
            'timeout_steps': 1200,
            'robot_targets': {},
            'gripper_commands': {support_robot: 'open', inserting_robot: 'open'},
            'detach': [{'object': support_object, 'robot': support_robot, 'release_min_steps': 0}],
            'support_cycle': prefix,
            'advance': {
                'type': 'all_of',
                'min_steps': 24,
                'conditions': [
                    {'type': 'objects_released', 'objects': [support_object]},
                    {'type': 'gripper_open', 'robot': support_robot, 'minimum_openness': 0.95},
                ],
            },
        }
        retreat = _skill_phase(
            skill='retreat_vertical',
            robot=support_robot,
            phase_name=prefix + '_retreat',
            timeout_steps=4000,
            parameters={
                'relative_to_current_tcp': True,
                'offset': offset,
                'offset_frame': 'object',
                'offset_reference_object': support_object,
                'gripper_command': 'open',
                'lock_target_position': True,
                'lock_target_orientation': True,
                'cartesian_position_step': 0.0005,
                'max_command_joint_step': 0.004,
                'max_command_wrist_joint_step': 0.004,
                'use_arm_ik_controller': False,
                'position_tolerance': 0.002,
                'orientation_tolerance': 0.025,
                'use_command_warm_start': True,
                'require_warm_start_ik': True,
                'require_success': True,
                'fallback': 'fail',
            },
        )
        if smooth_release_retreat:
            # Integrate published joint/FK references, retaining the holding
            # bias instead of restarting a tiny step from sagging measured FK.
            retreat['local_skill'].update(
                object=support_object,
                requires_held_object=False,
                free_space_trajectory=True,
                free_space_stage='approach',
                free_space_linear_speed=0.025,
                free_space_angular_speed=0.15,
                free_space_joint_speed=0.35,
                free_space_joint_acceleration=0.8,
                free_space_position_lookahead=0.005,
                free_space_orientation_lookahead=0.03,
                free_space_joint_lookahead=0.10,
            )
        # Parking offsets and workspace centres belong to the recipient arm.
        # A support object may originally have been inserted by the other arm.
        park = _park_for_robot(by_name.values(), support_robot)
        park.update(name=prefix + '_park', support_cycle=prefix)
        output = [release, retreat, park]
        if park_joint_positions is not None and not skip_joint_home:
            home = _skill_phase(
                skill='move_arm_to_joint_positions',
                robot=support_robot,
                phase_name=prefix + '_joint_home',
                timeout_steps=4000,
                parameters=dict(
                    joint_positions=copy.deepcopy(park_joint_positions[support_robot]),
                    joint_position_tolerance=0.025,
                    joint_target_stable_steps=8,
                    max_joint_step=0.002,
                    max_command_joint_step=0.002,
                    max_command_wrist_joint_step=0.002,
                    use_command_warm_start=True,
                    ik_reference_mode='command',
                    unwrap_revolute_joints=False,
                    enforce_continuous_joint_commands=False,
                    limit_command_to_measured_state=True,
                    max_command_tracking_error=0.06,
                    max_wrist_command_tracking_error=0.06,
                    gripper_command='open',
                    requires_empty_arm=True,
                    requires_held_object=False,
                    require_success=True,
                    fallback='fail',
                ),
            )
            home['support_cycle'] = prefix
            output.append(home)
        return output

    for phase in phases:
        name = phase['name']
        if name in starts:
            if active is not None:
                raise ValueError('Previous support cycle did not release after the insertion arm parked.')
            assembly_prefix, binding = starts[name]
            support_robot, inserting_robot, support_object = (
                binding['robot'],
                binding['inserting_robot'],
                binding['object'],
            )
            settings, templates, offset, grasp, contact = configure(binding)
            support_prefix = 'support_' + assembly_prefix.removeprefix('assemble_') + '_' + binding['template_prefix']
            additions, support = support_pick(support_prefix)
            if binding.get('start_before') == 'transport_hover':
                moving = by_name[assembly_prefix + '_close_and_attach']['attach'][0]['object']
                _hold_during_regrasp(additions, inserting_robot, hold_skill(inserting_robot, moving))
            result.extend(additions)
            active = assembly_prefix, support_prefix, support
        if active is not None:
            assembly_prefix, support_prefix, support = active
            if not name.startswith(assembly_prefix + '_') or name.endswith('_unloaded_settle'):
                raise ValueError(f'Unexpected stage inside support cycle: {name}')
            phase['support_binding'] = copy.deepcopy(support)
            phase.setdefault('local_skills', {})[support_robot] = hold_skill()
            phase.setdefault('gripper_commands', {})[support_robot] = 'contact_hold'
            phase['advance'] = {'type': 'all_of', 'conditions': [phase['advance'], {'type': 'support_ready'}]}
            if name.endswith('_release'):
                # Only the just-inserted part must be released here.
                # Requiring the supported base to be released would deadlock.
                release_gate = phase['advance']['conditions'][0]['conditions'][0]
                release_gate['objects'] = [o for o in release_gate['objects'] if o != support_object]
                released = phase['detach'][0]['object']
                phase['local_skill'] = {
                    'name': 'ur5e_release_supported_part',
                    'adapter': UR5E_ASSEMBLY_ADAPTER,
                    'robot': inserting_robot,
                    'object': released,
                    'requires_held_object': False,
                    'require_success': True,
                    'fallback': 'fail',
                }
            result.append(phase)
            if name == assembly_prefix + '_park':
                result.extend(
                    support_release(
                        support_prefix, skip_joint_home=stages[assembly_prefix].get('skip_joint_home', False)
                    )
                )
                active = None
        else:
            result.append(phase)
    if active is not None:
        raise ValueError('Unfinished support cycle at end of phase graph.')
    if not any(p.get('support_binding') for p in result):
        raise ValueError('Support bindings must select at least one assembly cycle.')
    if hold_between_insertions:
        _retain_support_across_insertions(result, base=support_object, robot=support_robot, hold_skill=hold_skill)
    phases[:] = result


def _retain_support_across_insertions(phases, *, base, robot, hold_skill):
    """Keep the first real flange grasp and its fixed anchor until the end."""
    cycles = [
        (p['name'].removesuffix('_move_above'), copy.deepcopy(p['support_binding']))
        for p in phases
        if p.get('support_binding') and p['name'].endswith('_move_above')
    ]
    if not cycles:
        raise ValueError('Continuous support requires at least one insertion cycle.')
    first = cycles[0][1]['cycle']
    remove = set()
    intermediate = {}
    release_suffixes = ('_release', '_retreat', '_park', '_joint_home')
    for index, (prefix, support) in enumerate(cycles):
        cycle = support['cycle']
        if index:
            remove.update(
                p['name']
                for p in phases
                if p.get('support_cycle') == cycle and p['name'] not in {cycle + suffix for suffix in release_suffixes}
            )
        if index < len(cycles) - 1:
            remove.update(cycle + suffix for suffix in release_suffixes)
            intermediate[prefix + '_unloaded_settle'] = support
    retained = []
    for phase in phases:
        if phase['name'] in remove:
            continue
        support = intermediate.get(phase['name'])
        if support is not None:
            phase['name'] = phase['name'].removesuffix('_unloaded_settle') + '_supported_settle'
            phase['physical_supported_verification'] = True
            phase['advance']['type'] = 'supported_settle'
            phase['advance']['objects'] = [o for o in phase['advance']['objects'] if o['object'] != base]
            # Active support is not unloaded rest: verify the released parts
            # stay seated relative to the held base. The final unloaded gate
            # still checks measured world velocities on every physics step.
            phase['advance']['position_drift_tolerance'] = 0.0005
            phase['advance']['orientation_drift_tolerance'] = math.radians(0.5)
            phase['support_binding'] = copy.deepcopy(support)
            phase['local_skills'] = {robot: hold_skill()}
            phase.setdefault('gripper_commands', {})[robot] = 'contact_hold'
        if phase.get('support_binding'):
            # This identity belongs to the real grasp, not to an assembly step.
            phase['support_binding']['cycle'] = first
        retained.append(phase)
    phases[:] = retained
