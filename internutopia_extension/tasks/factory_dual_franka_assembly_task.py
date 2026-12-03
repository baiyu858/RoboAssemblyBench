from __future__ import annotations

import copy
import json
import os
from collections import OrderedDict, deque

import numpy as np

from internutopia.core.scene.scene import IScene
from internutopia.core.task import BaseTask
from internutopia.core.util.joint import create_joint
from internutopia.core.util.physics import activate_collider, deactivate_collider
from internutopia_extension.configs.tasks.factory_dual_franka_assembly_task import (
    FactoryDualFrankaAssemblyTaskCfg,
)
from roboassemblybench.core.physical.grasp_reference import (
    capture_grasp_reference,
    measure_grasp_point_slip,
)
from roboassemblybench.core.physical.release_motion import free_spin_metrics
from toolkits.factory_dual_franka_assembly.beam_support_state import BeamSupportState
from toolkits.factory_dual_franka_assembly.contact_reports import (
    create_prepared_contact_view,
    prepare_contact_reports,
)
from toolkits.factory_dual_franka_assembly.manipulation_stabilization import (
    apply_phase_thresholds,
)
from toolkits.factory_dual_franka_assembly.object_friction import apply_phase_friction
from toolkits.factory_dual_franka_assembly.planner_primitives import (
    axis_rotation_error,
    compose_pose,
    euler_xyz_to_quat,
    normalize_quat,
    pose_error,
    pose_within_tolerance,
    quat_conjugate,
    quat_multiply,
    quat_rotate,
    relative_pose,
)


@BaseTask.register('FactoryDualFrankaAssemblyTask')
class FactoryDualFrankaAssemblyTask(BeamSupportState, BaseTask):
    _ARM_IK_CONTROLLER_NAME = 'arm_ik_controller'
    _GRIPPER_CONTROLLER_NAME = 'gripper_controller'
    _HAND_LINK_NAME = 'panda_hand'
    _LEFT_FINGER_LINK_NAME = 'panda_leftfinger'
    _RIGHT_FINGER_LINK_NAME = 'panda_rightfinger'
    _FINGERTIP_LOCAL_POSITION = (0.0, 0.0, 0.045)
    _FINGER_CONTACT_SAMPLE_POINTS = (
        (0.0, 0.0, 0.045),
        (0.0, 0.0, 0.032),
        (0.0, 0.0, 0.020),
        (0.0, 0.0075, 0.040),
        (0.0, -0.0075, 0.040),
        (0.0, 0.0075, 0.028),
        (0.0, -0.0075, 0.028),
        (0.006, 0.0, 0.040),
        (-0.006, 0.0, 0.040),
    )
    _ROBOTIQ_INNER_FINGER_FACE_Y = {
        'left': -0.04355,
        'right': 0.04355,
    }
    _ROBOTIQ_INNER_FINGER_FACE_Z = (0.095, 0.108, 0.120, 0.132, 0.145)
    _ROBOT_TARGET_TOLERANCE_FLOOR = 0.03
    _ATTACH_POSITION_TOLERANCE = 0.035
    _LOCK_POSITION_TOLERANCE = 0.025
    _DETACH_POSITION_TOLERANCE = 0.05
    _ATTACH_DISTANCE_MARGIN = 0.025
    _ATTACH_LATERAL_MARGIN = 0.02
    _ATTACH_VERTICAL_MARGIN = 0.025
    _ATTACH_TOP_CLEARANCE = 0.006
    _ATTACH_SUPPORT_HEIGHT_MARGIN = 0.012
    _GRIPPER_CLOSED_THRESHOLD = 0.03
    _FINGER_CONTACT_FORCE_THRESHOLD = 0.5
    _FINGER_CONTACT_DISTANCE = 0.003
    _CONTACT_FORCE_DT = 1.0 / 240.0
    _RELEASE_LOCK_MIN_STEPS = 6
    _PHYSICAL_HOLD_POSITION_SLIP = 0.03
    _PHYSICAL_HOLD_ORIENTATION_SLIP = 0.75
    _LEGACY_RIGHT_GRIPPER_LOCAL_POSITION = np.array([0.0, 0.0, 0.1], dtype=float)
    _LEGACY_RIGHT_GRIPPER_LOCAL_ORIENTATION = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    _JOINT_ATTACHMENT_MODES = frozenset(
        {
            'fixed_joint',
            'joint',
            'constraint',
            'contact_fixed_joint',
            'physical_joint',
            'contact_joint',
            'contact_constraint',
        }
    )
    _PHYSICAL_GRASP_ATTACHMENT_MODES = frozenset(
        {
            'physical_hold',
            'physical',
            'contact_hold',
            'physical_grasp',
            'contact_physical_grasp',
            'pure_physical_grasp',
            'contact_pure_physical_grasp',
        }
    )

    def __init__(self, config: FactoryDualFrankaAssemblyTaskCfg, scene: IScene):
        super().__init__(config, scene)
        self.step_counter = 0
        self.max_steps = config.max_steps
        self.phase_specs = list(config.phase_specs)
        self.target_poses = {
            name: {
                'position': np.asarray(pose['position'], dtype=float),
                'orientation': np.asarray(pose['orientation'], dtype=float),
            }
            for name, pose in config.target_poses.items()
        }
        self.phase_index = 0
        self.phase = self.phase_specs[0]['name'] if self.phase_specs else 'complete'
        self.phase_history = [self.phase]
        self.phase_transition_history = (
            [
                {
                    'event': 'initialize',
                    'phase': self.phase,
                    'phase_index': self.phase_index,
                    'step_counter': 0,
                    'status': 'running' if self.phase_specs else 'complete',
                }
            ]
            if self.phase_specs
            else []
        )
        self.phase_step_counter = 0
        self.phase_entry_step = 0
        self.phase_status = 'running' if self.phase_specs else 'complete'
        self.phase_attempts = {self.phase: 1} if self.phase_specs else {}
        self.phase_timeout_count = 0
        self.phase_recovery_count = 0
        self.success = False
        self.failed = False
        self.terminal_reason = None
        self.last_transition_reason = None
        self._phase_initialized = False
        self._resolved_objects = {}
        self._object_prims = {}
        self._attachments = {}
        self._beam_shared_grasps = {}
        self._beam_table_sample = None
        self._beam_support_stability = None
        self._beam_support_missing_since = None
        self._attachment_joints = {}
        self._configured_joint_paths = {}
        self._configured_joint_specs = {}
        self._configured_joints_created = False
        self._locked_targets = {}
        self._frozen_lock_poses = {}
        self._lock_pin_pose = {}
        self._rebased_anchors = set()
        self._locked_collision_states = {}
        self._object_pose_history = {}
        self._object_collision_enabled = {}
        self._object_stabilization_thresholds = {}
        self._stabilization_policy_history = []
        self._friction_policy_history = []
        self._contact_probes = {}
        self._robot_link_pose_readers = {}
        self._native_closure_geometry = {}
        self._native_closure_clearance_reports = {}
        self._contact_sensors = {}
        self._prepared_contact_report_paths = set()
        self._handoff_history = []
        self._recovery_history = []
        self._local_skill_completions = {}
        self._phase_transition_request = None
        self._object_state_sanity_recovery_attempts = {}
        self._object_metadata_map = {
            metadata['name']: copy.deepcopy(metadata)
            for metadata in config.object_metadata
            if isinstance(metadata, dict) and metadata.get('name') is not None
        }
        self.policy_evaluation_mode = bool(getattr(config, 'policy_evaluation_mode', False))
        self._policy_success_stable_steps = max(int(getattr(config, 'policy_success_stable_steps', 24)), 1)
        self._policy_success_stable_count = 0
        self._policy_auto_grasp = bool(getattr(config, 'policy_auto_grasp', True))
        self._policy_grasp_closed_threshold = float(getattr(config, 'policy_auto_grasp_closed_joint_threshold', 0.35))
        self._policy_release_open_threshold = float(getattr(config, 'policy_auto_release_open_joint_threshold', 0.12))
        self._policy_release_cooldown_until = {name: 0 for name in config.robot_names}
        self._policy_interaction_history = []
        self._policy_attach_specs = self._collect_policy_attach_specs(config.phase_specs)
        self._preserve_beam_v169_task_pose = getattr(config, 'recipe', '') == 'fabrica_beam_ur5e_staged' and any(
            bool(spec.get('continuous_physics')) for spec in self._policy_attach_specs
        )
        self._preconfigured_attachment_collision_filters = {}

    @property
    def cfg(self) -> FactoryDualFrankaAssemblyTaskCfg:
        return self.config

    def get_current_phase_spec(self) -> dict:
        if 0 <= self.phase_index < len(self.phase_specs):
            return self.phase_specs[self.phase_index]
        return {}

    @staticmethod
    def _collect_policy_attach_specs(phase_specs) -> list[dict]:
        specs = []
        seen = set()
        for phase_spec in phase_specs:
            entries = phase_spec.get('attach', []) if isinstance(phase_spec, dict) else []
            if isinstance(entries, dict):
                entries = [entries]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                object_name = entry.get('object') or entry.get('name')
                robot_name = entry.get('robot') or entry.get('robot_name')
                key = (object_name, robot_name)
                if object_name is None or robot_name is None or key in seen:
                    continue
                seen.add(key)
                specs.append(copy.deepcopy(entry))
        return specs

    def set_up_scene(self, scene: IScene) -> None:
        super().set_up_scene(scene)
        self._preconfigure_attachment_gripper_collision_filters()
        self._preconfigure_contact_reports()

    def _preconfigure_contact_reports(self) -> None:
        """Author reports after loading assets, before the runner builds PhysX views."""
        try:
            from isaacsim.core.utils.prims import get_prim_at_path
        except ImportError:
            from omni.isaac.core.utils.prims import get_prim_at_path

        # Include the entire gripper (not only its two fingers), target parts
        # and static supports. Extra diagnostic probes can then be enabled
        # without adding schemas to an instanced body during the rollout.
        roots = [get_prim_at_path(item.config.prim_path) for item in [*self.robots.values(), *self.objects.values()]]
        self._prepared_contact_report_paths = prepare_contact_reports(roots)

    def _preconfigure_attachment_gripper_collision_filters(self) -> None:
        """Author fixed-transport collision pairs before PhysX builds its view."""

        for attach_spec in self._policy_attach_specs:
            if not bool(attach_spec.get('filter_gripper_collisions_on_attach', False)):
                continue
            object_name = attach_spec.get('object') or attach_spec.get('name')
            robot_name = attach_spec.get('robot') or attach_spec.get('robot_name')
            if object_name is None or robot_name is None:
                continue
            key = (str(object_name), str(robot_name))
            paths = self._set_attachment_gripper_collision_filter(
                key[0],
                key[1],
                enabled=True,
            )
            if paths:
                self._preconfigured_attachment_collision_filters[key] = list(paths)

    def _policy_evaluation_interactions(self) -> None:
        if not self._policy_auto_grasp:
            return

        attached_by_robot = {
            state.get('robot_name'): object_name
            for object_name, state in self._attachments.items()
            if state.get('robot_name') is not None
        }
        for robot_name, object_name in list(attached_by_robot.items()):
            gripper_joint = self._get_robot_gripper_opening(robot_name)
            if gripper_joint is None or gripper_joint > self._policy_release_open_threshold:
                continue
            self._detach_object(object_name)
            self._policy_release_cooldown_until[robot_name] = int(self.step_counter) + 24
            self._policy_interaction_history.append(
                {
                    'event': 'release',
                    'step': int(self.step_counter),
                    'robot': robot_name,
                    'object': object_name,
                    'gripper_joint': float(gripper_joint),
                }
            )

        attached_by_robot = {
            state.get('robot_name'): object_name
            for object_name, state in self._attachments.items()
            if state.get('robot_name') is not None
        }
        for attach_spec in self._policy_attach_specs:
            robot_name = str(attach_spec.get('robot') or attach_spec.get('robot_name'))
            object_name = str(attach_spec.get('object') or attach_spec.get('name'))
            if robot_name in attached_by_robot or object_name in self._attachments:
                continue
            if int(self.step_counter) < int(self._policy_release_cooldown_until.get(robot_name, 0)):
                continue
            gripper_joint = self._get_robot_gripper_opening(robot_name)
            if gripper_joint is None or gripper_joint < self._policy_grasp_closed_threshold:
                continue
            contact_metrics = self._gripper_contact_metrics(object_name, robot_name, attach_spec=attach_spec)
            if not bool(contact_metrics.get('contact_ready')):
                continue
            runtime_attach_spec = copy.deepcopy(attach_spec)
            runtime_attach_spec['require_contact'] = True
            runtime_attach_spec['allow_noncontact_joint_attachment'] = False
            self._attach_object(
                object_name,
                robot_name,
                phase_spec={'name': 'policy_evaluation_auto_grasp'},
                attach_spec=runtime_attach_spec,
            )
            if object_name not in self._attachments:
                continue
            self._policy_interaction_history.append(
                {
                    'event': 'grasp',
                    'step': int(self.step_counter),
                    'robot': robot_name,
                    'object': object_name,
                    'gripper_joint': float(gripper_joint),
                    'contact_metrics': copy.deepcopy(contact_metrics),
                }
            )
            attached_by_robot[robot_name] = object_name

    def mark_local_skill_complete(self, robot_name: str, skill_name: str, detail: dict | None = None):
        completion_key = (
            self.phase_index,
            self.phase_entry_step,
            str(robot_name),
            str(skill_name),
        )
        first_completion = completion_key not in self._local_skill_completions
        completion_detail = copy.deepcopy(detail or {})
        self._local_skill_completions[completion_key] = completion_detail
        if first_completion and os.environ.get('ROBOASSEMBLYBENCH_DEBUG_SKILL_COMPLETION') == '1':
            print(
                '[assembly-skill-complete-debug] '
                + json.dumps(
                    {
                        'phase': self.phase,
                        'phase_index': int(self.phase_index),
                        'phase_step': int(self.phase_step_counter),
                        'robot': str(robot_name),
                        'skill': str(skill_name),
                        'detail': completion_detail,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    def is_local_skill_complete(self, robot_name: str, skill_name: str) -> bool:
        return (
            self.phase_index,
            self.phase_entry_step,
            str(robot_name),
            str(skill_name),
        ) in self._local_skill_completions

    def request_phase_transition(
        self,
        *,
        target_phase: str,
        expected_phase_index: int,
        expected_phase_entry_step: int,
        robot_name: str,
        skill_name: str,
        reason: str = 'local-skill-request',
        detail: dict | None = None,
    ) -> bool:
        """Request a forward transition bound to the current skill invocation."""

        if int(expected_phase_index) != int(self.phase_index) or int(expected_phase_entry_step) != int(
            self.phase_entry_step
        ):
            return False
        target_index = self._phase_index_for_name(str(target_phase))
        if target_index is None or target_index <= int(self.phase_index):
            return False
        self._phase_transition_request = {
            'from_phase_index': int(self.phase_index),
            'from_phase_entry_step': int(self.phase_entry_step),
            'target_phase': str(target_phase),
            'target_phase_index': int(target_index),
            'robot_name': str(robot_name),
            'skill_name': str(skill_name),
            'reason': str(reason),
            'detail': copy.deepcopy(detail or {}),
        }
        return True

    def _consume_phase_transition_request(self) -> bool:
        request = getattr(self, '_phase_transition_request', None)
        if not isinstance(request, dict):
            return False
        if int(request.get('from_phase_index', -1)) != int(self.phase_index) or int(
            request.get('from_phase_entry_step', -1)
        ) != int(self.phase_entry_step):
            self._phase_transition_request = None
            return False
        robot_name = str(request.get('robot_name', ''))
        skill_name = str(request.get('skill_name', ''))
        if not robot_name or not skill_name or not self.is_local_skill_complete(robot_name, skill_name):
            return False
        target_index = self._phase_index_for_name(request.get('target_phase'))
        if target_index is None or target_index <= int(self.phase_index):
            self._phase_transition_request = None
            return False

        transition_detail = copy.deepcopy(request.get('detail') or {})
        transition_detail.update(
            {
                'requested_by_robot': robot_name,
                'requested_by_skill': skill_name,
                'skipped_phase_count': int(target_index - self.phase_index - 1),
            }
        )
        reason = str(request.get('reason') or 'local-skill-request')
        self._phase_transition_request = None
        self._set_phase(
            target_index,
            reason=reason,
            transition_type='skill-request',
            status='running',
            detail=transition_detail,
        )
        return True

    def get_target_pose(self, target_name: str) -> dict:
        pose = self.target_poses[target_name]
        return {
            'position': pose['position'].tolist(),
            'orientation': pose['orientation'].tolist(),
        }

    @staticmethod
    def _as_list(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    def _phase_index_for_name(self, phase_name: str | None):
        if phase_name is None:
            return None
        for index, phase_spec in enumerate(self.phase_specs):
            if phase_spec.get('name') == phase_name:
                return index
        return None

    def _resolve_target_pose_spec(self, target_like):
        if target_like is None:
            return None, None, None, {}
        if isinstance(target_like, str):
            pose = self.target_poses[target_like]
            return target_like, pose['position'], pose['orientation'], {}
        if not isinstance(target_like, dict):
            raise TypeError(f'Unsupported target specification: {type(target_like)!r}')

        target_spec = dict(target_like)
        target_name = target_spec.get('target') or target_spec.get('target_name') or target_spec.get('name')
        pose_spec = target_spec.get('pose')
        if pose_spec is None:
            pose_spec = target_spec
        if not isinstance(pose_spec, dict):
            raise TypeError(f'Unsupported pose specification: {type(pose_spec)!r}')

        runtime_pose = self._resolve_runtime_target_pose(target_name, pose_spec)
        if runtime_pose is not None:
            position, orientation_array = runtime_pose
            return target_name, position, orientation_array, target_spec

        position = pose_spec.get('position')
        orientation = self._target_orientation_from_spec(pose_spec)
        if position is None and target_name is not None and target_name in self.target_poses:
            position = self.target_poses[target_name]['position']
        if orientation is None and target_name is not None and target_name in self.target_poses:
            orientation = self.target_poses[target_name]['orientation']
        if position is None:
            raise ValueError('A target specification must define position or reference a named target.')

        position = np.asarray(position, dtype=float)
        orientation_array = None if orientation is None else np.asarray(orientation, dtype=float)
        return target_name, position, orientation_array, target_spec

    @staticmethod
    def _target_orientation_from_spec(target_spec: dict):
        orientation = target_spec.get('orientation')
        if orientation is not None:
            return np.asarray(orientation, dtype=float)
        orientation_euler = target_spec.get('orientation_euler')
        if orientation_euler is not None:
            return euler_xyz_to_quat(orientation_euler)
        return None

    def _resolve_reference_pose(self, reference_name: str):
        try:
            reference_prim = self._resolve_object(reference_name)
        except Exception:
            reference_prim = None
        if reference_prim is not None:
            reference_position, reference_orientation = reference_prim.get_pose()
            return np.asarray(reference_position, dtype=float), np.asarray(reference_orientation, dtype=float)
        if reference_name in self.target_poses:
            reference_pose = self.target_poses[reference_name]
            return (
                np.asarray(reference_pose['position'], dtype=float),
                np.asarray(reference_pose['orientation'], dtype=float),
            )
        raise KeyError(f'Unknown runtime target reference: {reference_name}')

    def _resolve_runtime_target_pose(self, target_name, pose_spec: dict):
        if not isinstance(pose_spec, dict):
            return None

        reference_name = pose_spec.get('reference')
        local_position = pose_spec.get('offset')
        if reference_name is None and local_position is None:
            return None

        if reference_name in {None, 'world'}:
            base_position = np.asarray(pose_spec.get('position', [0.0, 0.0, 0.0]), dtype=float)
            base_orientation = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            if target_name is not None and target_name in self.target_poses and 'position' not in pose_spec:
                base_position = np.asarray(self.target_poses[target_name]['position'], dtype=float)
                base_orientation = np.asarray(self.target_poses[target_name]['orientation'], dtype=float)
        else:
            base_position, base_orientation = self._resolve_reference_pose(str(reference_name))

        local_position = np.asarray(local_position or [0.0, 0.0, 0.0], dtype=float)
        local_orientation = self._target_orientation_from_spec(pose_spec)
        if local_orientation is None:
            local_orientation = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        target_position, target_orientation = compose_pose(
            base_position=base_position,
            base_orientation=base_orientation,
            local_position=local_position,
            local_orientation=local_orientation,
        )
        return np.asarray(target_position, dtype=float), np.asarray(target_orientation, dtype=float)

    def _robot_end_effector_prim_name(self, robot_name: str) -> str | None:
        robot = self.robots.get(robot_name)
        if robot is None:
            return None
        config = getattr(robot, 'config', None)
        prim_name = getattr(config, 'end_effector_prim_name', None)
        if prim_name:
            return str(prim_name)
        articulation = getattr(robot, 'articulation', None)
        return getattr(articulation, '_end_effector_prim_name', None)

    def _compensate_robot_target_pose(
        self,
        robot_name: str,
        target_position,
        target_orientation,
        *,
        target_spec: dict | None = None,
    ):
        if target_position is None:
            return target_position, target_orientation
        if self._robot_end_effector_prim_name(robot_name) != self._HAND_LINK_NAME:
            return target_position, target_orientation

        target_spec = target_spec or {}
        compensation_mode = target_spec.get('ik_frame_compensation')
        if compensation_mode is None:
            if target_spec.get('payload_object') is not None and target_spec.get('payload_target') is not None:
                # Payload targets are solved in the live task end-effector frame from the
                # current object-to-gripper relative pose; applying the legacy target
                # compensation afterwards would offset the payload itself.
                compensation_mode = 'none'
            else:
                compensation_mode = 'full'
        if compensation_mode in {'none', 'disabled', False}:
            return target_position, target_orientation

        position = np.asarray(target_position, dtype=float)
        orientation = (
            np.asarray(target_orientation, dtype=float)
            if target_orientation is not None
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        )
        compensated_position = position - quat_rotate(orientation, self._LEGACY_RIGHT_GRIPPER_LOCAL_POSITION)

        if compensation_mode in {'full', 'legacy_right_gripper_full'}:
            compensated_orientation = quat_multiply(
                orientation,
                quat_conjugate(self._LEGACY_RIGHT_GRIPPER_LOCAL_ORIENTATION),
            )
        else:
            compensated_orientation = target_orientation

        return compensated_position, compensated_orientation

    def resolve_robot_target_pose(self, robot_name: str, target_like):
        target_name, target_position, target_orientation, target_spec = self._resolve_target_pose_spec(target_like)
        target_name, target_position, target_orientation = self._resolve_payload_robot_target_pose(
            robot_name,
            target_name,
            target_position,
            target_orientation,
            target_spec=target_spec,
        )
        target_position, target_orientation = self._compensate_robot_target_pose(
            robot_name,
            target_position,
            target_orientation,
            target_spec=target_spec,
        )
        return target_name, target_position, target_orientation, target_spec

    def _resolve_payload_robot_target_pose(
        self,
        robot_name: str,
        target_name,
        target_position,
        target_orientation,
        *,
        target_spec: dict | None = None,
    ):
        if not isinstance(target_spec, dict):
            return target_name, target_position, target_orientation
        payload_object = target_spec.get('payload_object')
        payload_target_like = target_spec.get('payload_target')
        if payload_object is None or payload_target_like is None:
            return target_name, target_position, target_orientation

        attachment_state = self._attachment_for(str(payload_object), robot_name)
        if attachment_state is None or attachment_state.get('robot_name') != robot_name:
            return target_name, target_position, target_orientation

        attachment_mode = str(attachment_state.get('mode', '')).lower()
        use_current_relative_pose = attachment_mode in {
            'pure_physical_grasp',
            'contact_pure_physical_grasp',
        }
        if target_spec.get('payload_relative_pose_source') is not None:
            use_current_relative_pose = str(target_spec.get('payload_relative_pose_source')).lower() == 'current'

        if use_current_relative_pose:
            local_position, local_orientation = self._current_relative_pose(str(payload_object), robot_name)
        else:
            local_position = attachment_state.get('position')
            local_orientation = attachment_state.get('orientation')
        if local_position is None or local_orientation is None:
            return target_name, target_position, target_orientation

        payload_target_name, payload_target_position, payload_target_orientation, _ = self._resolve_target_pose_spec(
            payload_target_like
        )
        if payload_target_position is None:
            return target_name, target_position, target_orientation
        if payload_target_orientation is None:
            payload_target_orientation = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

        local_position = np.asarray(local_position, dtype=float)
        local_orientation = np.asarray(local_orientation, dtype=float)
        local_position, local_orientation = self._physical_relative_pose_to_control_frame(
            robot_name,
            local_position,
            local_orientation,
        )
        payload_target_position = np.asarray(payload_target_position, dtype=float)
        payload_target_orientation = np.asarray(payload_target_orientation, dtype=float)

        if bool(target_spec.get('position_only') or target_spec.get('ignore_orientation')):
            _, current_robot_orientation = self._get_robot_control_pose(robot_name)
            robot_target_orientation = np.asarray(current_robot_orientation, dtype=float)
        else:
            robot_target_orientation = quat_multiply(payload_target_orientation, quat_conjugate(local_orientation))
        robot_target_position = payload_target_position - quat_rotate(robot_target_orientation, local_position)

        resolved_target_name = target_name
        if resolved_target_name is None:
            if isinstance(payload_target_name, str):
                resolved_target_name = f'{payload_target_name}__payload'
            else:
                resolved_target_name = f'{payload_object}__payload'
        return resolved_target_name, robot_target_position, robot_target_orientation

    @staticmethod
    def _target_tolerances(target_spec: dict | None, default_position_tolerance: float, default_orientation_tolerance):
        if target_spec is None:
            return float(default_position_tolerance), default_orientation_tolerance

        position_tolerance = target_spec.get(
            'position_tolerance', target_spec.get('tolerance', default_position_tolerance)
        )
        orientation_tolerance = target_spec.get('orientation_tolerance', default_orientation_tolerance)
        if target_spec.get('position_only') or target_spec.get('ignore_orientation'):
            orientation_tolerance = None
        return float(position_tolerance), None if orientation_tolerance is None else float(orientation_tolerance)

    @classmethod
    def _effective_robot_target_tolerance(cls, tolerance: float) -> float:
        return max(float(tolerance), cls._ROBOT_TARGET_TOLERANCE_FLOOR)

    def _transition_details(
        self,
        *,
        reason: str,
        transition_type: str,
        from_phase: str,
        to_phase: str,
        from_phase_index: int,
        to_phase_index: int,
        status: str,
        detail: dict | None = None,
    ):
        payload = {
            'from_phase': from_phase,
            'from_phase_index': from_phase_index,
            'to_phase': to_phase,
            'to_phase_index': to_phase_index,
            'transition_type': transition_type,
            'reason': reason,
            'status': status,
            'step_counter': int(self.step_counter),
            'phase_step_counter': int(self.phase_step_counter),
        }
        if detail:
            payload.update(copy.deepcopy(detail))
        return payload

    def _set_phase(
        self,
        new_phase_index: int,
        *,
        reason: str = 'advance',
        transition_type: str = 'advance',
        status: str = 'running',
        detail: dict | None = None,
    ):
        previous_phase = self.phase
        previous_index = self.phase_index
        self.phase_index = new_phase_index
        self.phase = self.phase_specs[new_phase_index]['name']
        self.phase_history.append(self.phase)
        self.phase_step_counter = 0
        self.phase_entry_step = self.step_counter
        self.phase_status = status
        self.phase_attempts[self.phase] = self.phase_attempts.get(self.phase, 0) + 1
        self.last_transition_reason = reason
        self.phase_transition_history.append(
            self._transition_details(
                reason=reason,
                transition_type=transition_type,
                from_phase=previous_phase,
                to_phase=self.phase,
                from_phase_index=previous_index,
                to_phase_index=new_phase_index,
                status=status,
                detail=detail,
            )
        )
        self._phase_transition_request = None
        self._phase_initialized = False

    def _extract_object_name(self, entry):
        if isinstance(entry, dict):
            return entry.get('object') or entry.get('name')
        return entry

    def _apply_phase_actions(self, phase_spec: dict | None):  # noqa: C901
        self._ensure_static_environment_locked()
        if not phase_spec:
            return

        apply_phase_thresholds(self, phase_spec)
        apply_phase_friction(self, phase_spec)

        for object_entry in self._as_list(phase_spec.get('unlock')):
            object_name = self._extract_object_name(object_entry)
            if object_name is not None:
                self._unlock_object(object_name)

        for sibling_filter in self._as_list(phase_spec.get('gripper_sibling_filters')):
            if not isinstance(sibling_filter, dict):
                continue
            robot_name = sibling_filter.get('robot') or sibling_filter.get('robot_name')
            if not robot_name:
                continue
            self._filter_robot_gripper_from_other_parts(
                str(robot_name),
                exclude_object=self._extract_object_name(sibling_filter) or sibling_filter.get('exclude_object'),
                enabled=bool(sibling_filter.get('enabled', True)),
            )

        for object_entry in self._as_list(phase_spec.get('clear_gripper_collision_filters')):
            object_name = self._extract_object_name(object_entry)
            if object_name is None:
                continue
            pending = getattr(self, '_pending_gripper_collision_filters', {}).pop(object_name, None)
            if not pending:
                continue
            self._set_attachment_gripper_collision_filter(
                object_name,
                str(pending.get('robot_name', '')),
                enabled=False,
                filtered_paths=list(pending.get('filtered_paths') or []),
            )

        for collision_entry in self._as_list(phase_spec.get('object_collisions')):
            if not isinstance(collision_entry, dict):
                continue
            object_name = self._extract_object_name(collision_entry)
            if object_name is None:
                continue
            enabled = bool(
                collision_entry.get(
                    'enabled',
                    collision_entry.get('collision', collision_entry.get('collision_enabled', True)),
                )
            )
            self._set_object_collision(object_name, enabled)

        for filter_entry in self._as_list(phase_spec.get('collision_filters')):
            if not isinstance(filter_entry, dict):
                continue
            object_name = self._extract_object_name(filter_entry)
            if object_name is None:
                continue
            filter_objects = [
                str(name)
                for name in self._as_list(
                    filter_entry.get('filter_objects') or filter_entry.get('objects') or filter_entry.get('against')
                )
                if name
            ]
            if not filter_objects:
                continue
            enabled = bool(filter_entry.get('enabled', True))
            self._set_object_pair_collision_filter(
                object_name,
                filter_objects,
                enabled=enabled,
            )

        for gravity_entry in self._as_list(phase_spec.get('object_gravity')):
            if not isinstance(gravity_entry, dict):
                continue
            object_name = self._extract_object_name(gravity_entry)
            if object_name is None:
                continue
            enabled = bool(gravity_entry.get('enabled', gravity_entry.get('gravity', True)))
            self._set_object_gravity_enabled(object_name, enabled)

        for carry_entry in self._as_list(phase_spec.get('kinematic_carry')):
            if not isinstance(carry_entry, dict):
                continue
            object_name = self._extract_object_name(carry_entry)
            if object_name is None:
                continue
            attachment_state = self._attachments.get(object_name)
            if not isinstance(attachment_state, dict):
                continue
            carry_enabled = bool(carry_entry.get('enabled', True))
            if (attachment_state.get('attach_spec') or {}).get('continuous_physics'):
                if carry_enabled:
                    raise ValueError('continuous_physics cannot enable kinematic carry')
                # Already dynamic: preserve velocity, grasp anchor and hold policy.
                continue
            attachment_state['kinematic_peel_carry'] = carry_enabled
            # Do not toggle RigidBodyEnabled — Isaac tensor views treat that as
            # deleting the prim (v54 crash). Mute colliders and teleport pose.
            self._set_object_collision(object_name, not carry_enabled)
            self._set_object_kinematic_enabled(object_name, carry_enabled)
            robot_name = attachment_state.get('robot_name')
            if robot_name:
                self._filter_robot_gripper_from_other_parts(
                    str(robot_name),
                    exclude_object=object_name,
                    enabled=carry_enabled,
                )
            if carry_enabled:
                self._set_object_gravity_enabled(object_name, False)
            else:
                self._remove_attachment_joint(object_name)
                attachment_state.pop('carry_joint_path', None)
            # Refresh relative pose so the carry tracks the current pinch.
            try:
                robot_name = attachment_state.get('robot_name')
                if robot_name:
                    rel_p, rel_o = self._current_relative_pose(object_name, str(robot_name))
                    attachment_state['position'] = np.asarray(rel_p, dtype=float).tolist()
                    attachment_state['orientation'] = np.asarray(rel_o, dtype=float).tolist()
                    # Keep the original grasp-time world pose. Refreshing it on
                    # every kinematic_carry phase (especially handoff disable)
                    # made object_lifted compare against the placed z and stall
                    # (v57 grip_handoff_dynamic timeout).
                    if carry_enabled:
                        robot_pose = self._get_robot_task_pose(str(robot_name))
                        position, orientation = compose_pose(
                            base_position=robot_pose[0],
                            base_orientation=robot_pose[1],
                            local_position=attachment_state['position'],
                            local_orientation=attachment_state['orientation'],
                        )
                        self._set_object_pose(object_name, position, orientation)
                    else:
                        # v45→v46: dropping kinematic+gravity at once ejects the
                        # part (no real finger force while kinematic). Re-arm hold
                        # grace so friction contact can re-establish.
                        attachment_state['kinematic_handoff_step'] = int(self.step_counter)
                        attach_spec = attachment_state.get('attach_spec')
                        if isinstance(attach_spec, dict):
                            attach_spec = dict(attach_spec)
                            attach_spec['hold_grace_allow_missing_contact'] = True
                            attach_spec['hold_grace_steps'] = max(
                                int(attach_spec.get('hold_grace_steps', 180)),
                                240,
                            )
                            attachment_state['attach_spec'] = attach_spec
            except Exception:
                pass

        for fixture_lock in self._as_list(phase_spec.get('fixture_lock')):
            if not isinstance(fixture_lock, dict):
                continue
            object_name = self._extract_object_name(fixture_lock)
            target_name = fixture_lock.get('target') or fixture_lock.get('target_name')
            if object_name is not None and target_name is not None:
                self._lock_object(object_name, target_name, lock_spec=fixture_lock)

        for joint_override in self._as_list(phase_spec.get('joint_overrides')):
            if isinstance(joint_override, dict):
                self._update_configured_joint(joint_override)

    def _joint_local_pose(self, joint_spec: dict, key: str):
        pose_spec = joint_spec.get(key)
        if not isinstance(pose_spec, dict):
            pose_spec = {}
        position = np.asarray(pose_spec.get('position', pose_spec.get('offset', [0.0, 0.0, 0.0])), dtype=float)
        orientation = pose_spec.get('orientation')
        if orientation is None:
            orientation = euler_xyz_to_quat(pose_spec.get('orientation_euler', [0.0, 0.0, 0.0]))
        return position, np.asarray(orientation, dtype=float)

    def _joint_frame_units(self, joint_spec: dict, key: str) -> str:
        pose_spec = joint_spec.get(key)
        if not isinstance(pose_spec, dict):
            return str(joint_spec.get('frame_units', 'meters')).lower()
        return str(pose_spec.get('units', joint_spec.get('frame_units', 'meters'))).lower()

    def _set_joint_attr(self, joint_prim, attr_name: str, value, value_type_name=None):
        try:
            attr = joint_prim.GetAttribute(attr_name)
            if not attr.IsValid() and value_type_name is not None:
                attr = joint_prim.CreateAttribute(attr_name, value_type_name)
            if attr.IsValid():
                attr.Set(value)
        except Exception as exc:
            raise RuntimeError(f'Failed to set configured joint attribute {attr_name!r}: {exc}') from exc

    def _apply_configured_joint_drive(self, joint_prim, drive_spec: dict | None):
        if not isinstance(drive_spec, dict) or not drive_spec:
            return

        from pxr import Sdf, UsdPhysics

        drive_name = str(drive_spec.get('name', 'angular'))
        try:
            drive_api = UsdPhysics.DriveAPI.Apply(joint_prim, drive_name)
            drive_attrs = (
                ('type', 'Type', str, None),
                ('max_force', 'MaxForce', float, None),
                ('target_position', 'TargetPosition', float, None),
                ('target_velocity', 'TargetVelocity', float, None),
                ('damping', 'Damping', float, None),
                ('stiffness', 'Stiffness', float, None),
            )
            for spec_key, attr_suffix, caster, _ in drive_attrs:
                if drive_spec.get(spec_key) is None:
                    continue
                attr = None
                get_attr = getattr(drive_api, f'Get{attr_suffix}Attr', None)
                if callable(get_attr):
                    attr = get_attr()
                if attr is None or not attr.IsValid():
                    create_attr = getattr(drive_api, f'Create{attr_suffix}Attr', None)
                    if callable(create_attr):
                        attr = create_attr()
                if attr is not None and attr.IsValid():
                    attr.Set(caster(drive_spec[spec_key]))
            return
        except Exception:
            pass

        attr_prefix = f'physics:drive:{drive_name}'
        if drive_spec.get('type') is not None:
            self._set_joint_attr(
                joint_prim,
                f'{attr_prefix}:type',
                str(drive_spec.get('type')),
                Sdf.ValueTypeNames.Token,
            )
        if drive_spec.get('max_force') is not None:
            self._set_joint_attr(
                joint_prim,
                f'{attr_prefix}:maxForce',
                float(drive_spec['max_force']),
                Sdf.ValueTypeNames.Float,
            )
        if drive_spec.get('target_position') is not None:
            self._set_joint_attr(
                joint_prim,
                f'{attr_prefix}:targetPosition',
                float(drive_spec['target_position']),
                Sdf.ValueTypeNames.Float,
            )
        if drive_spec.get('target_velocity') is not None:
            self._set_joint_attr(
                joint_prim,
                f'{attr_prefix}:targetVelocity',
                float(drive_spec['target_velocity']),
                Sdf.ValueTypeNames.Float,
            )
        if drive_spec.get('damping') is not None:
            self._set_joint_attr(
                joint_prim,
                f'{attr_prefix}:damping',
                float(drive_spec['damping']),
                Sdf.ValueTypeNames.Float,
            )
        if drive_spec.get('stiffness') is not None:
            self._set_joint_attr(
                joint_prim,
                f'{attr_prefix}:stiffness',
                float(drive_spec['stiffness']),
                Sdf.ValueTypeNames.Float,
            )

    def _create_configured_joint_prim(
        self,
        *,
        joint_path: str,
        joint_type: str,
        body0: str | None,
        body1: str,
        parent_pos: np.ndarray,
        parent_quat: np.ndarray,
        child_pos: np.ndarray,
        child_quat: np.ndarray,
        enabled: bool,
        break_force,
        break_torque,
    ):
        try:
            from isaacsim.core.api import World
            from isaacsim.core.utils.prims import get_prim_at_path, is_prim_path_valid
        except ImportError:
            from omni.isaac.core import World
            from omni.isaac.core.utils.prims import get_prim_at_path, is_prim_path_valid
        from pxr import Gf, PhysxSchema, Sdf, UsdPhysics

        stage = World.instance().stage
        joint = getattr(UsdPhysics, joint_type).Define(stage, joint_path)
        if body0 is not None:
            if not is_prim_path_valid(body0):
                raise ValueError(f'Invalid configured joint body0 path: {body0}')
            joint.GetBody0Rel().SetTargets([Sdf.Path(body0)])
        if not is_prim_path_valid(body1):
            raise ValueError(f'Invalid configured joint body1 path: {body1}')
        joint.GetBody1Rel().SetTargets([Sdf.Path(body1)])

        joint_prim = get_prim_at_path(joint_path)
        PhysxSchema.PhysxJointAPI.Apply(joint_prim)
        self._set_joint_attr(joint_prim, 'physics:localPos0', Gf.Vec3f(*parent_pos), Sdf.ValueTypeNames.Point3f)
        self._set_joint_attr(joint_prim, 'physics:localRot0', Gf.Quatf(*parent_quat), Sdf.ValueTypeNames.Quatf)
        self._set_joint_attr(joint_prim, 'physics:localPos1', Gf.Vec3f(*child_pos), Sdf.ValueTypeNames.Point3f)
        self._set_joint_attr(joint_prim, 'physics:localRot1', Gf.Quatf(*child_quat), Sdf.ValueTypeNames.Quatf)
        if break_force is not None:
            self._set_joint_attr(joint_prim, 'physics:breakForce', float(break_force), Sdf.ValueTypeNames.Float)
        if break_torque is not None:
            self._set_joint_attr(joint_prim, 'physics:breakTorque', float(break_torque), Sdf.ValueTypeNames.Float)
        self._set_joint_attr(joint_prim, 'physics:jointEnabled', bool(enabled), Sdf.ValueTypeNames.Bool)
        return joint_prim

    def _create_configured_joint(self, joint_spec: dict):
        joint_name = str(
            joint_spec.get('name') or f"{joint_spec.get('parent', 'world')}_{joint_spec.get('child')}_joint"
        )
        if joint_name in self._configured_joint_paths:
            return

        child_name = joint_spec.get('child')
        if child_name is None:
            return

        parent_name = joint_spec.get('parent')
        parent_body_path = None
        if parent_name is not None:
            parent_body_path = self._resolve_object(str(parent_name)).unwrap().prim_path
        child_body_path = self._resolve_object(str(child_name)).unwrap().prim_path

        parent_pos, parent_quat = self._joint_local_pose(joint_spec, 'parent_frame')
        child_pos, child_quat = self._joint_local_pose(joint_spec, 'child_frame')
        joint_type = str(joint_spec.get('type', 'RevoluteJoint'))
        joint_path = str(joint_spec.get('prim_path') or f'{child_body_path}/{joint_name}')
        anchor_to_world = bool(joint_spec.get('anchor_to_world', False))
        if anchor_to_world and parent_name is not None:
            parent_body = self._resolve_object(str(parent_name))
            parent_world_pos, parent_world_quat = parent_body.get_pose()
            if self._joint_frame_units(joint_spec, 'parent_frame') in {'normalized', 'scale', 'scaled'}:
                parent_pos = parent_pos * self._get_object_scale(str(parent_name))
            parent_pos, parent_quat = compose_pose(
                base_position=np.asarray(parent_world_pos, dtype=float),
                base_orientation=np.asarray(parent_world_quat, dtype=float),
                local_position=parent_pos,
                local_orientation=parent_quat,
            )
            parent_body_path = None
        try:
            joint_prim = self._create_configured_joint_prim(
                joint_path=joint_path,
                joint_type=joint_type,
                body0=parent_body_path,
                body1=child_body_path,
                parent_pos=parent_pos,
                parent_quat=parent_quat,
                child_pos=child_pos,
                child_quat=child_quat,
                enabled=bool(joint_spec.get('enabled', True)),
                break_force=joint_spec.get('break_force'),
                break_torque=joint_spec.get('break_torque'),
            )
        except Exception as exc:
            raise RuntimeError(f'Failed to create configured joint {joint_name!r}: {exc}') from exc

        self._apply_configured_joint_settings(joint_name=joint_name, joint_prim=joint_prim, joint_spec=joint_spec)

        self._configured_joint_paths[joint_name] = joint_path
        self._configured_joint_specs[joint_name] = copy.deepcopy(joint_spec)

    def _apply_configured_joint_settings(self, *, joint_name: str, joint_prim, joint_spec: dict):
        joint_type = str(joint_spec.get('type', 'RevoluteJoint'))
        if joint_type != 'RevoluteJoint':
            return

        try:
            from pxr import Sdf

            if joint_spec.get('axis') is not None:
                self._set_joint_attr(
                    joint_prim,
                    'physics:axis',
                    str(joint_spec.get('axis', 'X')).upper(),
                    Sdf.ValueTypeNames.Token,
                )
            if joint_spec.get('lower_limit') is not None:
                self._set_joint_attr(
                    joint_prim,
                    'physics:lowerLimit',
                    float(joint_spec['lower_limit']),
                    Sdf.ValueTypeNames.Float,
                )
            if joint_spec.get('upper_limit') is not None:
                self._set_joint_attr(
                    joint_prim,
                    'physics:upperLimit',
                    float(joint_spec['upper_limit']),
                    Sdf.ValueTypeNames.Float,
                )
            if joint_spec.get('joint_friction') is not None:
                self._set_joint_attr(
                    joint_prim,
                    'physxJoint:jointFriction',
                    float(joint_spec['joint_friction']),
                    Sdf.ValueTypeNames.Float,
                )
            self._apply_configured_joint_drive(joint_prim, joint_spec.get('angular_drive'))
        except Exception as exc:
            raise RuntimeError(f'Failed to apply configured joint settings for {joint_name!r}: {exc}') from exc

    def _update_configured_joint(self, override_spec: dict):
        joint_name = override_spec.get('name')
        if not joint_name:
            return

        joint_path = self._configured_joint_paths.get(str(joint_name))
        if joint_path is None:
            return

        try:
            from isaacsim.core.utils.prims import get_prim_at_path
        except ImportError:
            from omni.isaac.core.utils.prims import get_prim_at_path

        joint_prim = get_prim_at_path(joint_path)
        if joint_prim is None or not joint_prim.IsValid():
            return

        base_spec = copy.deepcopy(self._configured_joint_specs.get(str(joint_name), {}))
        merged_spec = copy.deepcopy(base_spec)
        merged_spec.update(copy.deepcopy(override_spec))
        if isinstance(base_spec.get('angular_drive'), dict) and isinstance(override_spec.get('angular_drive'), dict):
            merged_spec['angular_drive'] = copy.deepcopy(base_spec['angular_drive'])
            merged_spec['angular_drive'].update(copy.deepcopy(override_spec['angular_drive']))

        self._apply_configured_joint_settings(
            joint_name=str(joint_name),
            joint_prim=joint_prim,
            joint_spec=merged_spec,
        )
        self._configured_joint_specs[str(joint_name)] = merged_spec

    def _ensure_configured_scene_joints(self):
        if self._configured_joints_created and self._configured_joint_paths:
            return
        joint_specs = self.cfg.task_metadata.get('hinge_joints', [])
        for joint_spec in self._as_list(joint_specs):
            if isinstance(joint_spec, dict):
                self._create_configured_joint(joint_spec)
        self._configured_joints_created = True

    def _resolve_timeout_spec(self, phase_spec: dict) -> dict:
        timeout_spec: dict = {}
        raw_timeout = phase_spec.get('timeout')
        if isinstance(raw_timeout, dict):
            timeout_spec.update(copy.deepcopy(raw_timeout))
        elif raw_timeout is not None:
            timeout_spec['steps'] = raw_timeout

        for key in ('on_timeout', 'recovery', 'failure'):
            if key not in phase_spec or phase_spec[key] is None:
                continue
            value = phase_spec[key]
            if isinstance(value, dict):
                timeout_spec.update(copy.deepcopy(value))
            elif isinstance(value, str):
                timeout_spec['phase'] = value
                if key == 'failure':
                    timeout_spec.setdefault('action', 'fail')
            elif isinstance(value, int):
                timeout_spec['phase_index'] = int(value)

        if 'steps' not in timeout_spec:
            timeout_steps = phase_spec.get('timeout_steps')
            if timeout_steps is None and isinstance(raw_timeout, dict):
                timeout_steps = raw_timeout.get('steps')
            if timeout_steps is None:
                timeout_steps = self.cfg.phase_timeout_steps
            if timeout_steps is not None:
                timeout_spec['steps'] = int(timeout_steps)

        timeout_spec.setdefault('action', phase_spec.get('timeout_action', self.cfg.phase_timeout_action))
        return timeout_spec

    def _resolve_transition_target(self, transition_spec: dict, default_index: int | None = None):
        if transition_spec is None:
            return default_index
        if isinstance(transition_spec, str):
            return self._phase_index_for_name(transition_spec)
        if isinstance(transition_spec, int):
            return int(transition_spec)

        for key in ('phase_index', 'index'):
            if transition_spec.get(key) is not None:
                return int(transition_spec[key])

        for key in ('phase', 'target_phase', 'next_phase', 'recovery_phase', 'retry_phase', 'fallback_phase'):
            value = transition_spec.get(key)
            if value is None:
                continue
            if isinstance(value, int):
                return int(value)
            if isinstance(value, str):
                return self._phase_index_for_name(value)

        return default_index

    def _resolve_handoff_spec(self, handoff_spec):
        if handoff_spec is None:
            return None
        if isinstance(handoff_spec, str):
            return {'object': handoff_spec}
        if not isinstance(handoff_spec, dict):
            return None
        return dict(handoff_spec)

    def _handoff_object(self, handoff_spec):
        handoff_spec = self._resolve_handoff_spec(handoff_spec)
        if not handoff_spec:
            return

        object_name = handoff_spec.get('object')
        target_robot = (
            handoff_spec.get('to_robot')
            or handoff_spec.get('target_robot')
            or handoff_spec.get('destination_robot')
            or handoff_spec.get('to')
        )
        source_robot = handoff_spec.get('from_robot') or handoff_spec.get('source_robot') or handoff_spec.get('from')
        if object_name is None or target_robot is None:
            return

        align_target = (
            handoff_spec.get('target')
            or handoff_spec.get('handoff_target')
            or handoff_spec.get('align_to')
            or handoff_spec.get('pose_target')
        )
        if align_target is not None:
            _, target_position, target_orientation, _ = self._resolve_target_pose_spec(align_target)
            if target_position is not None:
                _, current_orientation = self._resolve_object(object_name).get_pose()
                if target_orientation is None:
                    target_orientation = current_orientation
                self._set_object_pose(object_name, target_position, target_orientation)

        current_attachment = self._clear_attachment_state(object_name, enable_collision=False)
        if (
            current_attachment is not None
            and source_robot is not None
            and current_attachment.get('robot_name') != source_robot
        ):
            source_robot = current_attachment.get('robot_name')

        attach_phase_spec = None
        attach_spec = None
        if align_target is not None:
            attach_phase_spec = {
                'robot_targets': {
                    target_robot: align_target,
                }
            }
            attach_spec = {
                'object': object_name,
                'robot': target_robot,
                'target': align_target,
            }
        self._attach_object(
            object_name,
            target_robot,
            phase_spec=attach_phase_spec,
            attach_spec=attach_spec,
        )
        handoff_record = {
            'object': object_name,
            'from_robot': source_robot,
            'to_robot': target_robot,
            'align_target': align_target,
            'step_counter': int(self.step_counter),
            'phase': self.phase,
        }
        self._handoff_history.append(handoff_record)
        self.phase_transition_history.append(
            self._transition_details(
                reason='handoff',
                transition_type='handoff',
                from_phase=self.phase,
                to_phase=self.phase,
                from_phase_index=self.phase_index,
                to_phase_index=self.phase_index,
                status=self.phase_status,
                detail=handoff_record,
            )
        )

    def _phase_timeout_steps(self, phase_spec: dict) -> int | None:
        timeout_spec = self._resolve_timeout_spec(phase_spec)
        timeout_steps = timeout_spec.get('steps')
        if timeout_steps is None:
            return None
        return int(timeout_steps)

    def _handle_phase_timeout(self, phase_spec: dict) -> bool:
        timeout_spec = self._resolve_timeout_spec(phase_spec)
        timeout_steps = timeout_spec.get('steps')
        if timeout_steps is None:
            return False
        if self.phase_step_counter < int(timeout_steps):
            return False

        self.phase_timeout_count += 1
        timeout_record = {
            'phase': self.phase,
            'phase_index': self.phase_index,
            'step_counter': int(self.step_counter),
            'phase_step_counter': int(self.phase_step_counter),
            'timeout_steps': int(timeout_steps),
            'action': timeout_spec.get('action'),
        }
        self._recovery_history.append(timeout_record)
        self.phase_transition_history.append(
            self._transition_details(
                reason='timeout',
                transition_type='timeout',
                from_phase=self.phase,
                to_phase=self.phase,
                from_phase_index=self.phase_index,
                to_phase_index=self.phase_index,
                status='timeout',
                detail=timeout_record,
            )
        )

        reset_spec = timeout_spec.get('reset')
        if isinstance(reset_spec, dict):
            self._apply_phase_actions(reset_spec)

        action = str(timeout_spec.get('action', self.cfg.phase_timeout_action)).lower()
        target_index = self._resolve_transition_target(timeout_spec)
        if action in {'retry', 'reset'}:
            self.phase_recovery_count += 1
            self._set_phase(
                self.phase_index,
                reason='timeout-retry',
                transition_type='retry',
                status='running',
                detail=timeout_record,
            )
            return True

        if action in {'recover', 'recovery'}:
            if target_index is None and self.cfg.phase_timeout_recovery_phase:
                target_index = self._phase_index_for_name(self.cfg.phase_timeout_recovery_phase)
            if target_index is not None:
                self.phase_recovery_count += 1
                self._set_phase(
                    target_index,
                    reason='timeout-recovery',
                    transition_type='recovery',
                    status='running',
                    detail=timeout_record,
                )
                return True

        if action in {'advance', 'next'}:
            next_index = self.phase_index + 1 if self.phase_index + 1 < len(self.phase_specs) else None
            if next_index is not None:
                self.phase_recovery_count += 1
                self._set_phase(
                    next_index,
                    reason='timeout-advance',
                    transition_type='timeout',
                    status='running',
                    detail=timeout_record,
                )
                return True

        # Some assembly phases, especially the final retreat, are bookkeeping after all objects are
        # already locked into their success targets. If that cleanup motion times out, prefer a
        # completed benchmark episode over mislabeling the whole rollout as failed.
        if self.cfg.success_criteria and self._check_success():
            self._set_terminal_state('complete', reason='success-criteria-met', status='success', detail=timeout_record)
            return True

        self.failed = True
        self.success = False
        self._set_terminal_state('failed', reason='timeout-failure', status='failed', detail=timeout_record)
        return True

    def _resolve_phase_target_pose(
        self, robot_name: str, robot_target_spec, default_position_tolerance: float, default_orientation_tolerance
    ):
        target_name, target_position, target_orientation, target_spec = self.resolve_robot_target_pose(
            robot_name,
            robot_target_spec,
        )
        position_tolerance, orientation_tolerance = self._target_tolerances(
            target_spec=target_spec,
            default_position_tolerance=default_position_tolerance,
            default_orientation_tolerance=default_orientation_tolerance,
        )
        current_position, current_orientation = self._get_robot_control_pose(robot_name)
        position_error, orientation_error = pose_error(
            current_position=current_position,
            current_orientation=current_orientation,
            target_position=target_position,
            target_orientation=target_orientation,
        )
        target_reached = pose_within_tolerance(
            current_position=current_position,
            current_orientation=current_orientation,
            target_position=target_position,
            target_orientation=target_orientation,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
        )
        return {
            'target_name': target_name,
            'target_position': None if target_position is None else np.asarray(target_position, dtype=float),
            'target_orientation': None if target_orientation is None else np.asarray(target_orientation, dtype=float),
            'position_tolerance': position_tolerance,
            'orientation_tolerance': orientation_tolerance,
            'position_error': position_error,
            'orientation_error': orientation_error,
            'target_reached': target_reached,
        }

    def _set_terminal_state(
        self,
        terminal_phase: str,
        *,
        reason: str,
        status: str,
        transition_type: str = 'terminal',
        detail: dict | None = None,
    ):
        previous_phase = self.phase
        previous_index = self.phase_index
        self.phase_index = len(self.phase_specs)
        self.phase = terminal_phase
        if not self.phase_history or self.phase_history[-1] != terminal_phase:
            self.phase_history.append(terminal_phase)
        self.phase_status = status
        self.phase_entry_step = self.step_counter
        self.phase_attempts[terminal_phase] = self.phase_attempts.get(terminal_phase, 0) + 1
        self.success = status == 'success'
        self.failed = status == 'failed'
        self.last_transition_reason = reason
        self.terminal_reason = reason
        self.phase_transition_history.append(
            self._transition_details(
                reason=reason,
                transition_type=transition_type,
                from_phase=previous_phase,
                to_phase=terminal_phase,
                from_phase_index=previous_index,
                to_phase_index=self.phase_index,
                status=status,
                detail=detail,
            )
        )
        self._phase_transition_request = None
        self._phase_initialized = False

    def _resolve_object(self, object_name: str):
        if object_name in self._resolved_objects:
            return self._resolved_objects[object_name]

        from isaacsim.core.utils.prims import get_prim_at_path

        scene_object = self.objects[object_name]
        if self._is_static_environment_object(object_name) and not bool(
            getattr(scene_object.config, 'rigid_body', False)
        ):
            from toolkits.factory_dual_franka_assembly.static_object_pose import (
                StaticObjectPose,
            )

            # scene.get() constructs a SingleRigidPrim, even for an XForm.
            # That promotes a static board to a body and makes PhysX replace
            # its triangle collision with a convex hull. Reuse its existing
            # pose wrapper instead; a read must not change collision physics.
            rigid_body = StaticObjectPose(self._scene.unwrap().get_object(scene_object.name))
        else:
            rigid_body = self._scene.get(scene_object.name)
        self._resolved_objects[object_name] = rigid_body
        self._object_prims[object_name] = get_prim_at_path(rigid_body.unwrap().prim_path)
        return rigid_body

    @staticmethod
    def _prim_has_enabled_rigid_body(prim) -> bool:
        try:
            from pxr import UsdPhysics
        except Exception:
            return False
        cursor = prim
        while cursor is not None and cursor.IsValid():
            try:
                if cursor.HasAPI(UsdPhysics.RigidBodyAPI):
                    rigid_body_api = UsdPhysics.RigidBodyAPI(cursor)
                    enabled_attr = rigid_body_api.GetRigidBodyEnabledAttr()
                    enabled = enabled_attr.Get() if enabled_attr.HasAuthoredValueOpinion() else True
                    if bool(enabled):
                        return True
            except Exception:
                return False
            cursor = cursor.GetParent()
        return False

    def _object_kind(self, object_name: str) -> str:
        metadata = self._object_metadata_map.get(object_name) or {}
        return str(metadata.get('kind') or '')

    def _is_static_environment_object(self, object_name: str) -> bool:
        if self._object_kind(object_name) in {'static_cube', 'visual_cube'}:
            return True
        return object_name in {
            'fabrica_fixture',
            'fixture_support',
            'assembly_support',
            'factory_tabletop_visual',
            'optical_board',
        }

    def _lock_static_environment_body(self, object_name: str) -> None:
        """Keep pickup deck/table kinematic. Toggling CollisionEnabled can drop FixedCuboid."""
        prim = self._object_prims.get(object_name)
        if prim is None:
            try:
                self._resolve_object(object_name)
            except Exception:
                return
            prim = self._object_prims.get(object_name)
        if prim is None or not prim.IsValid():
            return
        try:
            from pxr import PhysxSchema, UsdPhysics
        except Exception:
            return
        try:
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return
            rigid_body_api = UsdPhysics.RigidBodyAPI(prim)
            kinematic_attr = rigid_body_api.GetKinematicEnabledAttr()
            if kinematic_attr is None or not kinematic_attr.IsValid():
                kinematic_attr = rigid_body_api.CreateKinematicEnabledAttr()
            kinematic_attr.Set(True)
        except Exception:
            pass
        try:
            physx_api = (
                PhysxSchema.PhysxRigidBodyAPI(prim)
                if prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI)
                else PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            )
            gravity_attr = physx_api.GetDisableGravityAttr()
            if gravity_attr is None or not gravity_attr.IsValid():
                gravity_attr = physx_api.CreateDisableGravityAttr()
            gravity_attr.Set(True)
        except Exception:
            return

    def _ensure_static_environment_locked(self) -> None:
        for object_name in list(self._object_metadata_map):
            if self._is_static_environment_object(object_name):
                self._lock_static_environment_body(object_name)

    def _set_dynamic_mesh_colliders_enabled(self, prim, enabled: bool) -> bool:
        if prim is None or not prim.IsValid():
            return False
        try:
            from pxr import UsdGeom, UsdPhysics
        except Exception:
            return False

        unsupported_approximations = {'', 'none', 'meshsimplification', 'trianglemesh'}
        handled = False

        def _has_sdf_collision(current_prim) -> bool:
            try:
                from pxr import PhysxSchema

                return bool(current_prim.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI))
            except Exception:
                return False

        def _walk(current_prim):
            nonlocal handled
            if current_prim is None or not current_prim.IsValid():
                return
            if current_prim.HasAPI(UsdPhysics.CollisionAPI):
                try:
                    collision_enabled = bool(enabled)
                    dynamic_body = self._prim_has_enabled_rigid_body(current_prim)
                    approximation_name = None
                    if dynamic_body and enabled and current_prim.IsA(UsdGeom.Mesh):
                        mesh_collision_api = (
                            UsdPhysics.MeshCollisionAPI(current_prim)
                            if current_prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                            else UsdPhysics.MeshCollisionAPI.Apply(current_prim)
                        )
                        approximation_attr = mesh_collision_api.GetApproximationAttr()
                        approximation = approximation_attr.Get()
                        approximation_name = '' if approximation is None else str(approximation).strip().lower()
                        if _has_sdf_collision(current_prim):
                            approximation_name = 'sdf'
                        if approximation_name in unsupported_approximations:
                            collision_enabled = False
                    collision_attr = UsdPhysics.CollisionAPI(current_prim).GetCollisionEnabledAttr()
                    current_enabled = collision_attr.Get()
                    if os.environ.get('ROBOASSEMBLYBENCH_DEBUG_COLLIDERS') == '1':
                        print(
                            '[assembly-collider-debug] '
                            + json.dumps(
                                {
                                    'path': str(current_prim.GetPath()),
                                    'requested_enabled': bool(enabled),
                                    'dynamic_body': bool(dynamic_body),
                                    'approximation': approximation_name,
                                    'current_enabled': current_enabled,
                                    'resolved_enabled': bool(collision_enabled),
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
                    if current_enabled is None or bool(current_enabled) != collision_enabled:
                        collision_attr.Set(collision_enabled)
                    handled = True
                except Exception as exc:
                    if os.environ.get('ROBOASSEMBLYBENCH_DEBUG_COLLIDERS') == '1':
                        print(
                            f'[assembly-collider-debug] failed path={current_prim.GetPath()} error={exc!r}',
                            flush=True,
                        )
            for child in current_prim.GetChildren():
                _walk(child)

        _walk(prim)
        return handled

    def _set_object_collision(self, object_name: str, enabled: bool):
        self._trace_beam_state_write('set_object_collision', object_name, {'enabled': enabled})
        if self._is_static_environment_object(object_name):
            # Never disable the pickup deck/table, and never run the dynamic
            # collider path — it can clear kinematic on Isaac FixedCuboid (v48).
            if enabled:
                self._lock_static_environment_body(object_name)
            return
        prim = self._object_prims.get(object_name)
        if prim is None:
            self._resolve_object(object_name)
            prim = self._object_prims.get(object_name)
        if prim is None:
            return
        self._object_collision_enabled[object_name] = bool(enabled)
        try:
            self._set_dynamic_mesh_colliders_enabled(prim, bool(enabled))
            for collision_prim in list(self._iter_collision_prims(prim)) or [prim]:
                try:
                    if enabled:
                        activate_collider(collision_prim)
                    else:
                        deactivate_collider(collision_prim)
                except Exception:
                    continue
        except Exception:
            return

    def _set_object_pair_collision_filter(
        self,
        object_name: str,
        filter_object_names: list[str],
        *,
        enabled: bool,
    ) -> list[str]:
        """Filter collisions between one dynamic part and static supports."""
        try:
            from pxr import Sdf, UsdPhysics
        except Exception:
            return []

        object_prim = self._object_prims.get(object_name)
        if object_prim is None:
            try:
                self._resolve_object(object_name)
            except Exception:
                return []
            object_prim = self._object_prims.get(object_name)
        if object_prim is None or not object_prim.IsValid():
            return []

        filtered_paths: list[str] = []
        other_prims = []
        for other_name in filter_object_names:
            try:
                other = self._resolve_object(str(other_name))
            except Exception:
                continue
            try:
                other_path = str(other.unwrap().prim_path)
            except Exception:
                continue
            if other_path:
                filtered_paths.append(other_path)
            other_prim = self._object_prims.get(str(other_name))
            if other_prim is not None and other_prim.IsValid():
                other_prims.append(other_prim)
        if not filtered_paths:
            return []

        def _apply_filter(prim, paths):
            filtered_pairs_api = UsdPhysics.FilteredPairsAPI.Apply(prim)
            relation = filtered_pairs_api.GetFilteredPairsRel()
            existing = [str(path) for path in (relation.GetTargets() or [])]
            if enabled:
                merged = list(dict.fromkeys([*existing, *paths]))
                relation.SetTargets([Sdf.Path(path) for path in merged])
            else:
                remove = set(paths)
                kept = [path for path in existing if path not in remove]
                relation.SetTargets([Sdf.Path(path) for path in kept])

        object_col_paths = [str(p.GetPath()) for p in self._iter_collision_prims(object_prim)]
        if not object_col_paths:
            object_col_paths = [str(object_prim.GetPath())]
        other_col_paths = list(filtered_paths)
        for other_prim in other_prims:
            other_col_paths.extend(str(p.GetPath()) for p in self._iter_collision_prims(other_prim))
        other_col_paths = list(dict.fromkeys(other_col_paths))
        for col_prim in list(self._iter_collision_prims(object_prim)) or [object_prim]:
            _apply_filter(col_prim, other_col_paths)
        for other_prim in other_prims:
            for col_prim in list(self._iter_collision_prims(other_prim)) or [other_prim]:
                _apply_filter(col_prim, object_col_paths)
        return filtered_paths

    def _iter_rigid_body_prims(self, prim):
        """Yield every prim under root that has RigidBodyAPI (USD parts nest the body)."""
        if prim is None or not prim.IsValid():
            return
        try:
            from pxr import UsdPhysics
        except Exception:
            return
        stack = [prim]
        seen = set()
        while stack:
            current = stack.pop()
            if current is None or not current.IsValid():
                continue
            path = str(current.GetPath())
            if path in seen:
                continue
            seen.add(path)
            try:
                if current.HasAPI(UsdPhysics.RigidBodyAPI):
                    yield current
            except Exception:
                pass
            try:
                stack.extend(list(current.GetChildren()))
            except Exception:
                continue

    def _iter_collision_prims(self, prim):
        """Yield every prim under root that has CollisionAPI."""
        if prim is None or not prim.IsValid():
            return
        try:
            from pxr import UsdPhysics
        except Exception:
            return
        stack = [prim]
        seen = set()
        while stack:
            current = stack.pop()
            if current is None or not current.IsValid():
                continue
            path = str(current.GetPath())
            if path in seen:
                continue
            seen.add(path)
            try:
                if current.HasAPI(UsdPhysics.CollisionAPI):
                    yield current
            except Exception:
                pass
            try:
                stack.extend(list(current.GetChildren()))
            except Exception:
                continue

    def _set_object_gravity_enabled(self, object_name: str, enabled: bool) -> None:
        self._trace_beam_state_write('set_gravity_enabled', object_name, {'enabled': enabled})
        """Toggle PhysX gravity for one rigid part (peel assist without welding)."""
        if self._is_static_environment_object(object_name):
            self._lock_static_environment_body(object_name)
            return
        prim = self._object_prims.get(object_name)
        if prim is None:
            try:
                self._resolve_object(object_name)
            except Exception:
                return
            prim = self._object_prims.get(object_name)
        if prim is None or not prim.IsValid():
            return
        try:
            from pxr import PhysxSchema
        except Exception:
            return
        for rb_prim in self._iter_rigid_body_prims(prim):
            try:
                physx_api = (
                    PhysxSchema.PhysxRigidBodyAPI(rb_prim)
                    if rb_prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI)
                    else PhysxSchema.PhysxRigidBodyAPI.Apply(rb_prim)
                )
                attr = physx_api.GetDisableGravityAttr()
                if attr is None or not attr.IsValid():
                    attr = physx_api.CreateDisableGravityAttr()
                attr.Set(not bool(enabled))
            except Exception:
                continue

    def _set_object_kinematic_enabled(self, object_name: str, enabled: bool) -> None:
        """Toggle RigidBody kinematic so teleported peel poses survive PhysX steps."""
        self._trace_beam_state_write('set_kinematic_enabled', object_name, {'enabled': enabled})
        if self._is_static_environment_object(object_name):
            self._lock_static_environment_body(object_name)
            return
        prim = self._object_prims.get(object_name)
        if prim is None:
            try:
                self._resolve_object(object_name)
            except Exception:
                return
            prim = self._object_prims.get(object_name)
        if prim is None or not prim.IsValid():
            return
        try:
            from pxr import UsdPhysics
        except Exception:
            return
        for rb_prim in self._iter_rigid_body_prims(prim):
            try:
                rigid_body_api = UsdPhysics.RigidBodyAPI(rb_prim)
                attr = rigid_body_api.GetKinematicEnabledAttr()
                if attr is None or not attr.IsValid():
                    attr = rigid_body_api.CreateKinematicEnabledAttr()
                attr.Set(bool(enabled))
            except Exception:
                continue
        if not enabled:
            try:
                self._zero_object_velocity(object_name)
            except Exception:
                return

    def _set_object_rigid_body_simulated(self, object_name: str, enabled: bool) -> None:
        """Enable/disable PhysX integration so carry teleports are not overwritten."""
        self._trace_beam_state_write('set_rigid_body_simulated', object_name, {'enabled': enabled})
        if self._is_static_environment_object(object_name):
            self._lock_static_environment_body(object_name)
            return
        prim = self._object_prims.get(object_name)
        if prim is None:
            try:
                self._resolve_object(object_name)
            except Exception:
                return
            prim = self._object_prims.get(object_name)
        if prim is None or not prim.IsValid():
            return
        try:
            from pxr import UsdPhysics
        except Exception:
            return
        for rb_prim in self._iter_rigid_body_prims(prim):
            try:
                rigid_body_api = UsdPhysics.RigidBodyAPI(rb_prim)
                attr = rigid_body_api.GetRigidBodyEnabledAttr()
                if attr is None or not attr.IsValid():
                    attr = rigid_body_api.CreateRigidBodyEnabledAttr()
                attr.Set(bool(enabled))
            except Exception:
                continue

    def _set_attachment_gripper_collision_filter(
        self,
        object_name: str,
        robot_name: str,
        *,
        enabled: bool,
        filtered_paths: list[str] | None = None,
    ) -> list[str]:
        try:
            from pxr import Sdf, Usd, UsdPhysics
        except Exception:
            return []

        object_prim = self._object_prims.get(object_name)
        if object_prim is None:
            self._resolve_object(object_name)
            object_prim = self._object_prims.get(object_name)
        if object_prim is None or not object_prim.IsValid():
            return []
        source_prims = []
        for candidate_prim in Usd.PrimRange.AllPrims(object_prim):
            if candidate_prim.HasAPI(UsdPhysics.RigidBodyAPI) or candidate_prim.HasAPI(UsdPhysics.CollisionAPI):
                source_prims.append(candidate_prim)
        if not source_prims:
            source_prims.append(object_prim)

        if filtered_paths is None:
            rigid_bodies = [
                self._get_robot_hand_rigid_body(robot_name),
                *self._get_robot_finger_rigid_bodies(robot_name).values(),
                getattr(self.robots[robot_name].articulation, 'end_effector', None),
            ]
            paths = []
            for rigid_body in rigid_bodies:
                if rigid_body is None:
                    continue
                try:
                    prim_path = str(rigid_body.unwrap().prim_path)
                except Exception:
                    continue
                if prim_path and prim_path not in paths:
                    paths.append(prim_path)
            if not paths:
                stage = object_prim.GetStage()
                link_suffixes = {
                    f'/{self._robot_hand_link_name(robot_name)}',
                    f'/{self._robot_left_finger_link_name(robot_name)}',
                    f'/{self._robot_right_finger_link_name(robot_name)}',
                }
                robot_path_token = f'/{robot_name}/'
                for candidate_prim in stage.Traverse():
                    prim_path = str(candidate_prim.GetPath())
                    if robot_path_token not in prim_path:
                        continue
                    if not any(prim_path.endswith(suffix) for suffix in link_suffixes):
                        continue
                    if prim_path not in paths:
                        paths.append(prim_path)
        else:
            paths = [str(path) for path in filtered_paths if path]

        for source_prim in source_prims:
            filtered_pairs_api = UsdPhysics.FilteredPairsAPI.Apply(source_prim)
            relation = filtered_pairs_api.GetFilteredPairsRel()
            for prim_path in paths:
                try:
                    if enabled:
                        relation.AddTarget(Sdf.Path(prim_path))
                    else:
                        relation.RemoveTarget(Sdf.Path(prim_path))
                except Exception:
                    continue
        if os.environ.get('ROBOASSEMBLYBENCH_DEBUG_COLLIDERS') == '1':
            print(
                '[assembly-attachment-filter-debug] '
                + json.dumps(
                    {
                        'object': object_name,
                        'robot': robot_name,
                        'enabled': bool(enabled),
                        'source_paths': [str(prim.GetPath()) for prim in source_prims],
                        'filtered_paths': paths,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        return paths

    def _filter_robot_gripper_from_other_parts(
        self,
        robot_name: str,
        *,
        exclude_object: str | None,
        enabled: bool,
    ) -> None:
        """Keep packed deck neighbors from being knocked by the picking gripper.

        The carried part already mutes its own collider; fingers still hit
        adjacent free parts (v59/v60 part 3 tumbled). Filter gripper↔siblings
        only — deck/table stay solid.
        """
        gripper_paths: list[str] = []
        robot = self.robots.get(robot_name)
        rigid_body_map = getattr(robot, '_rigid_body_map', {}) or {} if robot is not None else {}
        rigid_bodies = list(rigid_body_map.values())
        rigid_bodies.extend(
            [
                self._get_robot_hand_rigid_body(robot_name),
                *self._get_robot_finger_rigid_bodies(robot_name).values(),
            ]
        )
        for rigid_body in rigid_bodies:
            if rigid_body is None:
                continue
            try:
                prim_path = str(rigid_body.unwrap().prim_path)
            except Exception:
                continue
            if prim_path:
                gripper_paths.append(prim_path)
        tracked = tuple(getattr(self.cfg, 'tracked_object_names', ()) or ())
        if gripper_paths:
            try:
                from pxr import Sdf, UsdPhysics
            except Exception:
                UsdPhysics = None
                Sdf = None
            if UsdPhysics is not None:
                for object_name in tracked:
                    if object_name == exclude_object:
                        continue
                    if self._is_static_environment_object(object_name):
                        continue
                    if object_name not in self.objects:
                        continue
                    prim = self._object_prims.get(object_name)
                    if prim is None:
                        try:
                            self._resolve_object(object_name)
                        except Exception:
                            continue
                        prim = self._object_prims.get(object_name)
                    if prim is None or not prim.IsValid():
                        continue
                    for col_prim in list(self._iter_collision_prims(prim)) or [prim]:
                        filtered_pairs_api = UsdPhysics.FilteredPairsAPI.Apply(col_prim)
                        relation = filtered_pairs_api.GetFilteredPairsRel()
                        existing = [str(path) for path in (relation.GetTargets() or [])]
                        if enabled:
                            merged = list(dict.fromkeys([*existing, *gripper_paths]))
                            relation.SetTargets([Sdf.Path(path) for path in merged])
                        else:
                            remove = set(gripper_paths)
                            kept = [path for path in existing if path not in remove]
                            relation.SetTargets([Sdf.Path(path) for path in kept])

    def _robot_rigid_body_by_suffix(self, robot_name: str, suffix: str):
        robot = self.robots.get(robot_name)
        if robot is None:
            return None
        suffix = f'/{str(suffix).strip("/")}'
        rigid_body_map = getattr(robot, '_rigid_body_map', {})
        for prim_path, rigid_body in rigid_body_map.items():
            if prim_path.endswith(suffix):
                return rigid_body
        readers = self.__dict__.setdefault('_robot_link_pose_readers', {})
        for (owner, prim_path), reader in readers.items():
            if owner == robot_name and prim_path.endswith(suffix):
                return reader
        try:
            from isaacsim.core.utils.prims import get_prim_at_path
            from pxr import Usd

            from toolkits.factory_dual_franka_assembly.robot_link_pose import (
                RobotLinkPose,
            )
        except Exception:
            return None
        try:
            articulation = getattr(robot, 'articulation', None)
            root_prims = []

            def _add_root_prim(prim):
                if prim is None or not prim.IsValid():
                    return
                prim_path = str(prim.GetPath())
                if any(str(existing.GetPath()) == prim_path for existing in root_prims):
                    return
                root_prims.append(prim)

            _add_root_prim(getattr(articulation, 'prim', None))
            candidate_paths = [
                getattr(getattr(robot, 'config', None), 'prim_path', None),
                getattr(articulation, '_root_prim_path', None),
                getattr(articulation, 'prim_path', None),
                getattr(robot, 'prim_path', None),
            ]
            for candidate_path in candidate_paths:
                if not candidate_path:
                    continue
                try:
                    candidate_prim = get_prim_at_path(str(candidate_path))
                except Exception:
                    candidate_prim = None
                _add_root_prim(candidate_prim)
                try:
                    parent_path = str(candidate_prim.GetPath().GetParentPath()) if candidate_prim is not None else ''
                    if parent_path and parent_path != '/':
                        _add_root_prim(get_prim_at_path(parent_path))
                except Exception:
                    pass

            for root_prim in root_prims:
                for prim in Usd.PrimRange.AllPrims(root_prim):
                    prim_path = str(prim.GetPath())
                    if not prim_path.endswith(suffix):
                        continue
                    # A pose lookup must not instantiate SingleRigidPrim:
                    # its constructor authors xforms/APIs/sleep policy even
                    # when wrapping an existing articulation link.
                    reader = RobotLinkPose(prim_path)
                    readers[(robot_name, prim_path)] = reader
                    return reader
        except Exception:
            return None
        return None

    def _robot_config_link_name(self, robot_name: str, config_field: str, fallback: str) -> str:
        robot = self.robots.get(robot_name)
        config = getattr(robot, 'config', None) if robot is not None else None
        value = getattr(config, config_field, None)
        return str(value) if value else fallback

    def _robot_hand_link_name(self, robot_name: str) -> str:
        return self._robot_config_link_name(robot_name, 'hand_link_name', self._HAND_LINK_NAME)

    def _robot_left_finger_link_name(self, robot_name: str) -> str:
        return self._robot_config_link_name(robot_name, 'left_finger_link_name', self._LEFT_FINGER_LINK_NAME)

    def _robot_right_finger_link_name(self, robot_name: str) -> str:
        return self._robot_config_link_name(robot_name, 'right_finger_link_name', self._RIGHT_FINGER_LINK_NAME)

    def _get_robot_hand_rigid_body(self, robot_name: str):
        return self._robot_rigid_body_by_suffix(robot_name, self._robot_hand_link_name(robot_name))

    def _get_robot_finger_rigid_bodies(self, robot_name: str):
        return {
            'left': self._robot_rigid_body_by_suffix(robot_name, self._robot_left_finger_link_name(robot_name)),
            'right': self._robot_rigid_body_by_suffix(robot_name, self._robot_right_finger_link_name(robot_name)),
        }

    def _get_contact_probe(self, prim_path: str, filter_prim_path: str):
        try:
            from isaacsim.core.utils.prims import get_prim_at_path
        except ImportError:
            from omni.isaac.core.utils.prims import get_prim_at_path

        prim = get_prim_at_path(prim_path)
        filter_prim = get_prim_at_path(filter_prim_path)
        if not prim or not prim.IsValid() or not filter_prim or not filter_prim.IsValid():
            return None

        key = (prim_path, filter_prim_path)
        probe = self._contact_probes.get(key)
        if probe is not None and probe.is_physics_handle_valid():
            return probe

        probe_name = (
            f"{self.name or 'dual_franka'}_" f"{prim_path.split('/')[-1]}_to_{filter_prim_path.split('/')[-1]}_contact"
        )
        # A RigidPrim wrapper would still author rigid-body/sleep properties
        # even with prepare_contact_sensors=False when force tracking is on.
        # Read the prepared reports directly instead; missing setup must fail
        # visibly rather than silently adding APIs to a running body.
        probe = create_prepared_contact_view(
            prim,
            filter_prim,
            name=probe_name,
            # Scene stabilization is immutable after scene creation. A force
            # reader must preserve it; phase policy controls individual bodies.
            disable_stablization=False,
        )
        self._contact_probes[key] = probe
        return probe

    def _get_contact_sensor(self, prim_path: str):
        try:
            from isaacsim.core.utils.prims import is_prim_path_valid
        except ImportError:
            from omni.isaac.core.utils.prims import is_prim_path_valid

        if not is_prim_path_valid(prim_path):
            return None

        sensor_path = f'{prim_path}/assembly_contact_sensor'
        sensor = self._contact_sensors.get(sensor_path)
        if sensor is not None:
            return sensor

        try:
            from isaacsim.core.simulation_manager import SimulationManager
            from isaacsim.sensors.physics import ContactSensor
        except Exception:
            return None

        try:
            sensor = ContactSensor(
                prim_path=sensor_path,
                name=sensor_path.split('/')[-1],
                dt=self._CONTACT_FORCE_DT,
                translation=np.zeros(3, dtype=float),
                min_threshold=0.0,
                max_threshold=1_000_000.0,
                radius=-1,
            )
            sensor.add_raw_contact_data_to_frame()
            simulation_view = SimulationManager.get_physics_sim_view()
            if simulation_view is not None:
                sensor.initialize(physics_sim_view=simulation_view)
        except Exception:
            return None

        self._contact_sensors[sensor_path] = sensor
        return sensor

    @staticmethod
    def _contact_body_matches(body_name: str | None, filter_prim_path: str) -> bool:
        if body_name is None:
            return False
        body_name = str(body_name)
        filter_prim_path = str(filter_prim_path)
        return bool(
            body_name == filter_prim_path
            or body_name.startswith(filter_prim_path + '/')
            or filter_prim_path.startswith(body_name + '/')
        )

    @staticmethod
    def _contact_physics_dt() -> float:
        from isaacsim.core.api import SimulationContext

        context = SimulationContext.instance()
        if context is None:
            raise RuntimeError('No simulation context for contact force conversion')
        dt = float(context.get_physics_dt())
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f'Invalid physics dt: {dt}')
        return dt

    def _pair_contact_observation(self, prim_path: str, filter_prim_path: str) -> dict:
        from toolkits.factory_dual_franka_assembly.physics_read_cache import (
            read_physics_frame,
        )

        return read_physics_frame(
            self,
            ('pair_contact', prim_path, filter_prim_path, os.environ.get('BEAM_SUPPORT_CONTACT_TRACE') == '1'),
            lambda: self._read_pair_contact_observation(prim_path, filter_prim_path),
        )

    def _read_pair_contact_observation(self, prim_path: str, filter_prim_path: str) -> dict:
        """Read only this finger/object pair; sensor aggregate force is not sufficient."""
        result = {
            'force': 0.0,
            'valid': False,
            'source': 'filtered_contact_probe',
            'body': prim_path,
            'other_body': filter_prim_path,
            'contacts': [],
        }
        try:
            dt = self._contact_physics_dt()
            result['physics_dt'] = dt
            probe = self._get_contact_probe(prim_path, filter_prim_path)
            if probe is None or not probe.is_physics_handle_valid():
                result['error'] = 'contact_probe_unavailable'
                return result
            matrix = self._tensor_to_numpy(probe.get_contact_force_matrix(dt=dt))
            if matrix is None or not np.all(np.isfinite(matrix)):
                result['error'] = 'invalid_force_matrix'
                return result
            vectors = np.asarray(matrix, dtype=float).reshape(-1, 3)
            result.update(
                force=float(np.linalg.norm(vectors.sum(axis=0))), force_world=vectors.sum(axis=0).tolist(), valid=True
            )
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
            return result
        try:
            forces, points, normals, distances, counts, starts = [
                self._tensor_to_numpy(value) for value in probe.get_contact_force_data(dt=dt)
            ]
            if any(value is None for value in (forces, points, normals, distances, counts, starts)):
                raise ValueError('Contact detail buffers unavailable')
            forces, distances = forces.reshape(-1), distances.reshape(-1)
            for count, start in zip(counts.reshape(-1), starts.reshape(-1)):
                for index in range(int(start), int(start) + int(count)):
                    result['contacts'].append(
                        {
                            'point_world': points[index].tolist(),
                            'normal_world': normals[index].tolist(),
                            'normal_force': float(forces[index]),
                            'separation': float(distances[index]),
                        }
                    )
            result['details_valid'] = True
            result['details_at_capacity'] = len(result['contacts']) >= len(forces)
        except Exception as exc:
            result['details_valid'] = False
            result['details_error'] = f'{type(exc).__name__}: {exc}'
        if os.environ.get('BEAM_SUPPORT_CONTACT_TRACE') == '1' and result.get('force', 0.0) > 0.0:
            try:
                forces, points, counts, starts = [self._tensor_to_numpy(v) for v in probe.get_friction_data(dt=dt)]
                if any(v is None for v in (forces, points, counts, starts)):
                    raise ValueError('Friction buffers unavailable')
                forces, points = forces.reshape(-1, 3), points.reshape(-1, 3)
                anchors = []
                for count, start in zip(counts.reshape(-1), starts.reshape(-1)):
                    start, count = int(start), int(count)
                    if start < 0 or count < 0 or start + count > min(len(forces), len(points)):
                        raise ValueError('Invalid friction buffer range')
                    for i in range(start, start + count):
                        if not np.all(np.isfinite(forces[i])):
                            raise ValueError('Non-finite friction force')
                        anchors.append({'force_world': forces[i].tolist(), 'point_world': points[i].tolist()})
                result['friction_anchors'] = anchors
                result['friction_force_world'] = (
                    np.sum([a['force_world'] for a in anchors], axis=0).tolist() if anchors else [0.0, 0.0, 0.0]
                )
                result['friction_valid'] = True
            except Exception as exc:
                result['friction_valid'] = False
                result['friction_error'] = f'{type(exc).__name__}: {exc}'
        return result

    def _contact_observation_between(self, prim_path: str, filter_prim_path: str) -> dict:
        sensor = self._get_contact_sensor(prim_path)
        if sensor is not None:
            try:
                frame = sensor.get_current_frame()
            except Exception:
                frame = None
            if isinstance(frame, dict):
                contacts = frame.get('contacts') or []
                matching_contact = any(
                    self._contact_body_matches(contact.get('body0'), filter_prim_path)
                    or self._contact_body_matches(contact.get('body1'), filter_prim_path)
                    for contact in contacts
                    if isinstance(contact, dict)
                )
                sensor_in_contact = bool(frame.get('in_contact', False))
                if matching_contact or (sensor_in_contact and not contacts):
                    return {
                        'force': float(frame.get('force', 0.0) or 0.0),
                        'valid': True,
                        'source': 'contact_sensor',
                    }

        probe = self._get_contact_probe(prim_path, filter_prim_path)
        probe_valid = bool(probe is not None and getattr(probe, 'is_physics_handle_valid', lambda: False)())
        if not probe_valid:
            return {
                'force': 0.0,
                'valid': False,
                'source': None,
            }
        try:
            force_matrix = probe.get_contact_force_matrix(dt=self._CONTACT_FORCE_DT)
        except Exception:
            return {
                'force': 0.0,
                'valid': False,
                'source': 'contact_probe',
            }
        force_matrix = self._tensor_to_numpy(force_matrix)
        if force_matrix is None or force_matrix.size == 0:
            return {
                'force': 0.0,
                'valid': True,
                'source': 'contact_probe',
            }
        flattened = np.asarray(force_matrix, dtype=float).reshape(-1, 3)
        if flattened.size == 0:
            return {
                'force': 0.0,
                'valid': True,
                'source': 'contact_probe',
            }
        return {
            'force': float(np.max(np.linalg.norm(flattened, axis=1))),
            'valid': True,
            'source': 'contact_probe',
        }

    @staticmethod
    def _tensor_to_numpy(value):
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            return value
        if hasattr(value, 'detach'):
            value = value.detach()
        if hasattr(value, 'cpu'):
            value = value.cpu()
        if hasattr(value, 'numpy'):
            return np.asarray(value.numpy())
        return np.asarray(value)

    def _contact_force_between(self, prim_path: str, filter_prim_path: str) -> float:
        return float(self._contact_observation_between(prim_path, filter_prim_path).get('force', 0.0))

    @staticmethod
    def _force_contact_measurement_enabled(attach_spec: dict | None) -> bool:
        attach_spec = attach_spec or {}
        required = bool(
            attach_spec.get(
                'require_force_contact',
                attach_spec.get('require_contact_report', False),
            )
        )
        return bool(required or attach_spec.get('measure_force_contact', False))

    @staticmethod
    def _point_to_world_aabb_gap(point: np.ndarray, center: np.ndarray, half_extents: np.ndarray) -> float:
        outside = np.maximum(np.abs(point - center) - half_extents, 0.0)
        return float(np.linalg.norm(outside))

    @staticmethod
    def _finger_prim_path(rigid_body) -> str:
        if rigid_body is None:
            return ''
        try:
            return str(rigid_body.unwrap().prim_path).lower()
        except Exception:
            return ''

    def _robotiq_inner_finger_side(self, rigid_body, finger_name: str | None = None) -> str | None:
        prim_path = self._finger_prim_path(rigid_body)
        if 'inner_finger' not in prim_path:
            return None
        finger_name = '' if finger_name is None else str(finger_name).lower()
        for side in ('left', 'right'):
            if side in finger_name or f'{side}_inner_finger' in prim_path:
                return side
        return None

    def _finger_contact_local_positions(self, rigid_body, finger_name: str | None = None):
        robotiq_side = self._robotiq_inner_finger_side(rigid_body, finger_name=finger_name)
        if robotiq_side is None:
            return self._FINGER_CONTACT_SAMPLE_POINTS
        face_y = self._ROBOTIQ_INNER_FINGER_FACE_Y[robotiq_side]
        return tuple((x, face_y, z) for z in self._ROBOTIQ_INNER_FINGER_FACE_Z for x in (0.0, -0.006, 0.006))

    def _finger_contact_point(self, rigid_body, finger_name: str | None = None) -> np.ndarray | None:
        if rigid_body is None:
            return None
        finger_position, finger_orientation = rigid_body.get_pose()
        robotiq_side = self._robotiq_inner_finger_side(rigid_body, finger_name=finger_name)
        if robotiq_side is None:
            local_position = self._FINGERTIP_LOCAL_POSITION
        else:
            local_position = (
                0.0,
                self._ROBOTIQ_INNER_FINGER_FACE_Y[robotiq_side],
                0.120,
            )
        contact_position, _ = compose_pose(
            base_position=np.asarray(finger_position, dtype=float),
            base_orientation=np.asarray(finger_orientation, dtype=float),
            local_position=np.asarray(local_position, dtype=float),
            local_orientation=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float),
        )
        return np.asarray(contact_position, dtype=float)

    def _finger_contact_sample_points(self, rigid_body, finger_name: str | None = None) -> list[np.ndarray]:
        if rigid_body is None:
            return []
        finger_position, finger_orientation = rigid_body.get_pose()
        sample_points = []
        for local_position in self._finger_contact_local_positions(rigid_body, finger_name=finger_name):
            world_position, _ = compose_pose(
                base_position=np.asarray(finger_position, dtype=float),
                base_orientation=np.asarray(finger_orientation, dtype=float),
                local_position=np.asarray(local_position, dtype=float),
                local_orientation=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float),
            )
            sample_points.append(np.asarray(world_position, dtype=float))
        return sample_points

    @staticmethod
    def _point_to_local_frame(world_point, *, origin, orientation) -> np.ndarray:
        return quat_rotate(
            quat_conjugate(np.asarray(orientation, dtype=float)),
            np.asarray(world_point, dtype=float) - np.asarray(origin, dtype=float),
        )

    def _local_surface_contact_metrics(
        self,
        local_point: np.ndarray,
        *,
        half_extents: np.ndarray,
        contact_distance: float,
    ) -> dict:
        axis_labels = ('x', 'y', 'z')
        axis_margins = np.asarray(
            [
                self._ATTACH_DISTANCE_MARGIN,
                self._ATTACH_LATERAL_MARGIN,
                self._ATTACH_VERTICAL_MARGIN,
            ],
            dtype=float,
        )
        axis_metrics = {}
        best_axis = None
        best_gap = None
        for axis_index, axis_name in enumerate(axis_labels):
            other_axes = [index for index in range(3) if index != axis_index]
            within_patch = all(
                abs(float(local_point[other_axis])) <= float(half_extents[other_axis] + axis_margins[other_axis])
                for other_axis in other_axes
            )
            surface_gap = abs(abs(float(local_point[axis_index])) - float(half_extents[axis_index]))
            contact = bool(within_patch and surface_gap <= float(contact_distance))
            axis_metrics[axis_name] = {
                'axis': axis_name,
                'surface_gap': surface_gap,
                'signed_coordinate': float(local_point[axis_index]),
                'within_patch': within_patch,
                'contact': contact,
            }
            if within_patch and (best_gap is None or surface_gap < best_gap):
                best_axis = axis_name
                best_gap = surface_gap
        return {
            'local_point': np.asarray(local_point, dtype=float).tolist(),
            'best_axis': best_axis,
            'best_surface_gap': None if best_gap is None else float(best_gap),
            'axes': axis_metrics,
        }

    def _gripper_contact_metrics(self, object_name: str, robot_name: str, attach_spec: dict | None = None) -> dict:
        attach_spec = attach_spec or {}
        object_rigid_body = self._resolve_object(object_name)
        contact_box_center, contact_box_orientation = self._contact_box_pose(
            object_name,
            attach_spec=attach_spec,
        )
        half_extents = np.maximum(
            self._contact_box_scale(object_name, attach_spec=attach_spec) * 0.5,
            float(attach_spec.get('contact_box_min_half_extent', 0.01)),
        )
        contact_distance = float(attach_spec.get('finger_contact_distance', self._FINGER_CONTACT_DISTANCE))
        contact_force_threshold = float(
            attach_spec.get('contact_force_threshold', self._FINGER_CONTACT_FORCE_THRESHOLD)
        )
        require_dual_contact = bool(attach_spec.get('require_dual_finger_contact', True))
        measure_force_contact = self._force_contact_measurement_enabled(attach_spec)

        object_prim_path = object_rigid_body.unwrap().prim_path
        finger_rigid_bodies = self._get_robot_finger_rigid_bodies(robot_name)
        finger_metrics = {}
        finger_contacts = []
        contact_available = False
        for finger_name, rigid_body in finger_rigid_bodies.items():
            if rigid_body is None:
                finger_metrics[finger_name] = {
                    'prim_path': None,
                    'force': 0.0,
                    'surface_gap': None,
                    'has_contact': False,
                    'force_contact': False,
                    'geometric_contact': False,
                    'local_contact': None,
                }
                finger_contacts.append(False)
                continue

            finger_position, finger_orientation = rigid_body.get_pose()
            finger_position = np.asarray(finger_position, dtype=float)
            fingertip_position = self._finger_contact_point(rigid_body, finger_name=finger_name)
            sample_positions = self._finger_contact_sample_points(rigid_body, finger_name=finger_name)
            if not sample_positions:
                fallback_sample = fingertip_position if fingertip_position is not None else finger_position
                sample_positions = [np.asarray(fallback_sample, dtype=float)]
            origin_gap = self._point_to_world_aabb_gap(finger_position, contact_box_center, half_extents)
            best_sample_position = None
            best_sample_gap = None
            best_local_contact = None
            sample_contacts = []
            geometric_contact = False
            for sample_position in sample_positions:
                local_sample_position = self._point_to_local_frame(
                    sample_position,
                    origin=contact_box_center,
                    orientation=contact_box_orientation,
                )
                local_contact = self._local_surface_contact_metrics(
                    local_sample_position,
                    half_extents=half_extents,
                    contact_distance=contact_distance,
                )
                sample_gap = local_contact.get('best_surface_gap')
                if sample_gap is None:
                    sample_gap = self._point_to_world_aabb_gap(sample_position, contact_box_center, half_extents)
                sample_gap = float(sample_gap)
                sample_contacts.append(
                    {
                        'sample_position': np.asarray(sample_position, dtype=float).tolist(),
                        'surface_gap': sample_gap,
                        'local_contact': local_contact,
                    }
                )
                if best_sample_gap is None or sample_gap < best_sample_gap:
                    best_sample_gap = sample_gap
                    best_sample_position = np.asarray(sample_position, dtype=float)
                    best_local_contact = local_contact
                geometric_contact = geometric_contact or any(
                    axis_info['contact'] for axis_info in local_contact['axes'].values()
                )
            surface_gap = origin_gap if best_sample_gap is None else min(origin_gap, best_sample_gap)
            local_contact = best_local_contact or {
                'local_point': None,
                'best_axis': None,
                'best_surface_gap': None,
                'axes': {},
            }
            observation_fn = (
                self._pair_contact_observation
                if attach_spec.get('require_pair_force_contact')
                else self._contact_observation_between
            )
            contact_observation = (
                observation_fn(
                    rigid_body.unwrap().prim_path,
                    object_prim_path,
                )
                if measure_force_contact
                else {'force': 0.0, 'valid': False, 'source': 'disabled'}
            )
            force = float(contact_observation.get('force', 0.0))
            probe_valid = bool(contact_observation.get('valid', False))
            force_contact = bool(probe_valid and np.isfinite(force) and force >= contact_force_threshold)
            has_contact = force_contact or geometric_contact
            contact_available = contact_available or probe_valid
            finger_metrics[finger_name] = {
                'prim_path': rigid_body.unwrap().prim_path,
                'force': force,
                'force_probe_valid': probe_valid,
                'force_source': contact_observation.get('source'),
                'force_observation': contact_observation,
                'finger_position_world': finger_position.tolist(),
                'finger_orientation_world': np.asarray(finger_orientation).tolist(),
                'surface_gap': surface_gap,
                'origin_gap': origin_gap,
                'fingertip_gap': None
                if fingertip_position is None
                else self._point_to_world_aabb_gap(fingertip_position, contact_box_center, half_extents),
                'fingertip_position': None if fingertip_position is None else fingertip_position.tolist(),
                'sample_count': len(sample_positions),
                'best_sample_position': None if best_sample_position is None else best_sample_position.tolist(),
                'local_contact': local_contact,
                'sample_contacts': sample_contacts,
                'has_contact': has_contact,
                'force_contact': force_contact,
                'geometric_contact': geometric_contact,
            }
            finger_contacts.append(has_contact)

        pinch_axis = None
        pinch_candidates = []
        caging_axis = None
        caging_candidates = []
        caging_contact_distance = float(
            attach_spec.get(
                'caging_contact_distance',
                max(contact_distance * 4.0, 0.01),
            )
        )

        def _sample_local_contacts(metric: dict) -> list[dict]:
            contacts = [
                item.get('local_contact') or {}
                for item in (metric.get('sample_contacts') or [])
                if isinstance(item, dict)
            ]
            if contacts:
                return contacts
            local_contact = metric.get('local_contact') or {}
            return [local_contact] if local_contact else []

        left_contacts = _sample_local_contacts(finger_metrics.get('left') or {})
        right_contacts = _sample_local_contacts(finger_metrics.get('right') or {})
        for axis_name in ('x', 'y', 'z'):
            for left_contact in left_contacts:
                left_axis = (left_contact.get('axes') or {}).get(axis_name)
                if left_axis is None:
                    continue
                for right_contact in right_contacts:
                    right_axis = (right_contact.get('axes') or {}).get(axis_name)
                    if right_axis is None:
                        continue
                    if (
                        float(left_axis.get('signed_coordinate', 0.0)) * float(right_axis.get('signed_coordinate', 0.0))
                        >= 0.0
                    ):
                        continue
                    combined_surface_gap = float(left_axis['surface_gap']) + float(right_axis['surface_gap'])
                    if bool(left_axis.get('contact')) and bool(right_axis.get('contact')):
                        pinch_candidates.append(
                            {
                                'axis': axis_name,
                                'combined_surface_gap': combined_surface_gap,
                                'left_local_point': left_contact.get('local_point'),
                                'right_local_point': right_contact.get('local_point'),
                            }
                        )
                    if (
                        bool(left_axis.get('within_patch'))
                        and bool(right_axis.get('within_patch'))
                        and float(max(left_axis['surface_gap'], right_axis['surface_gap'])) <= caging_contact_distance
                    ):
                        caging_candidates.append(
                            {
                                'axis': axis_name,
                                'combined_surface_gap': combined_surface_gap,
                                'left_local_point': left_contact.get('local_point'),
                                'right_local_point': right_contact.get('local_point'),
                            }
                        )
        pinch_sample_pair = None
        if pinch_candidates:
            pinch_sample_pair = min(pinch_candidates, key=lambda item: item['combined_surface_gap'])
            pinch_axis = pinch_sample_pair['axis']
        caging_sample_pair = None
        if caging_candidates:
            caging_sample_pair = min(caging_candidates, key=lambda item: item['combined_surface_gap'])
            caging_axis = caging_sample_pair['axis']

        dual_finger_contact = bool(
            bool((finger_metrics.get('left') or {}).get('has_contact'))
            and bool((finger_metrics.get('right') or {}).get('has_contact'))
        )
        if require_dual_contact:
            contact_ready = bool(
                pinch_axis is not None
                or (
                    bool((finger_metrics.get('left') or {}).get('force_contact'))
                    and bool((finger_metrics.get('right') or {}).get('force_contact'))
                )
                or dual_finger_contact
                or caging_axis is not None
            )
        else:
            contact_ready = any(finger_contacts)

        return {
            'object': object_name,
            'robot': robot_name,
            'contact_available': contact_available,
            'force_contact_measurement_enabled': measure_force_contact,
            'require_dual_finger_contact': require_dual_contact,
            'contact_force_threshold': contact_force_threshold,
            'contact_distance': contact_distance,
            'dual_finger_contact': dual_finger_contact,
            'left_finger': finger_metrics['left'],
            'right_finger': finger_metrics['right'],
            'pinch_axis': pinch_axis,
            'pinch_sample_pair': pinch_sample_pair,
            'caging_axis': caging_axis,
            'caging_sample_pair': caging_sample_pair,
            'caging_contact_distance': caging_contact_distance,
            'contact_ready': contact_ready,
            'contact_box_center': contact_box_center.tolist(),
            'contact_box_orientation': np.asarray(
                contact_box_orientation,
                dtype=float,
            ).tolist(),
            'contact_box_scale': (half_extents * 2.0).tolist(),
        }

    def _strict_physical_grasp_contact(  # noqa: C901
        self, object_name: str, contact_metrics: dict, attach_spec: dict | None = None
    ) -> dict:
        attach_spec = attach_spec or {}
        left_finger_metrics = contact_metrics.get('left_finger') or {}
        right_finger_metrics = contact_metrics.get('right_finger') or {}
        if attach_spec.get('physical_contact_geometry') == 'force_patch':
            from roboassemblybench.core.physical.contact_patch import (
                bound_pad_friction,
                opposing_force_patch,
            )

            pair = opposing_force_patch(
                contact_metrics,
                margin=float(attach_spec.get('physical_attach_surface_gap', 0.0035)),
                friction_coefficient=bound_pad_friction(self.robots[contact_metrics['robot']]),
            )
            result = dict(
                physical_contact_ready=pair is not None,
                strict_force_contact_pair=pair,
                contact_geometry='force_patch',
            )
            if attach_spec.get('continuous_physics'):
                self._write_physical_contact_trace(object_name, contact_metrics, attach_spec, result)
            return result
        pinch_axis = contact_metrics.get('pinch_axis')
        slender_attach = self._is_slender_attach_object(object_name, attach_spec=attach_spec)
        strict_surface_gap = float(
            attach_spec.get(
                'physical_attach_surface_gap',
                0.0035 if slender_attach else 0.0045,
            )
        )
        dual_force_contact = bool(left_finger_metrics.get('force_contact')) and bool(
            right_finger_metrics.get('force_contact')
        )
        any_force_contact = bool(left_finger_metrics.get('force_contact')) or bool(
            right_finger_metrics.get('force_contact')
        )
        dual_force_probe_valid = bool(left_finger_metrics.get('force_probe_valid')) and bool(
            right_finger_metrics.get('force_probe_valid')
        )

        strict_pinch_contact = False
        if pinch_axis in {'x', 'y', 'z'}:
            left_axis = ((left_finger_metrics.get('local_contact') or {}).get('axes') or {}).get(pinch_axis)
            right_axis = ((right_finger_metrics.get('local_contact') or {}).get('axes') or {}).get(pinch_axis)
            if left_axis is not None and right_axis is not None:
                left_surface_gap = left_axis.get('surface_gap')
                right_surface_gap = right_axis.get('surface_gap')
                if left_surface_gap is not None and right_surface_gap is not None:
                    strict_pinch_contact = bool(
                        bool(left_axis.get('contact'))
                        and bool(right_axis.get('contact'))
                        and max(float(left_surface_gap), float(right_surface_gap)) <= strict_surface_gap
                    )

        configured_axes = attach_spec.get('physical_contact_axes')
        if configured_axes is None:
            attach_mode = self._attachment_mode(attach_spec)
            allowed_axes = ('x', 'y') if attach_mode in self._PHYSICAL_GRASP_ATTACHMENT_MODES else ('x', 'y', 'z')
        elif isinstance(configured_axes, str):
            allowed_axes = tuple(axis.strip().lower() for axis in configured_axes.split(',') if axis.strip())
        else:
            allowed_axes = tuple(str(axis).strip().lower() for axis in configured_axes if str(axis).strip())
        contact_box_scale = np.asarray(contact_metrics.get('contact_box_scale') or [], dtype=float).reshape(-1)
        axis_indices = {'x': 0, 'y': 1, 'z': 2}

        interior_scale = attach_spec.get('physical_contact_interior_scale')
        if interior_scale is not None:
            try:
                interior_scale = float(interior_scale)
            except (TypeError, ValueError):
                interior_scale = 0.0
        try:
            interior_margin = max(
                float(
                    attach_spec.get(
                        'physical_contact_interior_margin',
                        min(strict_surface_gap * 0.5, 0.003),
                    )
                ),
                0.0,
            )
        except (TypeError, ValueError):
            interior_margin = 0.0

        def _sample_local_contacts(metric: dict) -> list[dict]:
            samples = [
                item.get('local_contact') or {}
                for item in (metric.get('sample_contacts') or [])
                if isinstance(item, dict)
            ]
            if samples:
                return samples
            local_contact = metric.get('local_contact') or {}
            return [local_contact] if local_contact else []

        def _inside_patch(local_contact: dict, axis: str) -> bool:
            if interior_scale is None:
                return True
            local_point = local_contact.get('local_point')
            if (
                local_point is None
                or contact_box_scale.size != 3
                or axis not in axis_indices
                or interior_scale <= 0.0
                or interior_scale > 1.0
            ):
                return False
            local_point = np.asarray(local_point, dtype=float).reshape(-1)
            if local_point.size != 3:
                return False
            return all(
                abs(float(local_point[index]))
                <= float(contact_box_scale[index]) * 0.5 * interior_scale + interior_margin
                for candidate_axis, index in axis_indices.items()
                if candidate_axis != axis
            )

        strict_sample_pairs = []
        for axis in allowed_axes:
            if axis not in axis_indices:
                continue
            for left_contact in _sample_local_contacts(left_finger_metrics):
                left_axis = (left_contact.get('axes') or {}).get(axis)
                if left_axis is None or not bool(left_axis.get('contact')) or not _inside_patch(left_contact, axis):
                    continue
                for right_contact in _sample_local_contacts(right_finger_metrics):
                    right_axis = (right_contact.get('axes') or {}).get(axis)
                    if (
                        right_axis is None
                        or not bool(right_axis.get('contact'))
                        or not _inside_patch(right_contact, axis)
                    ):
                        continue
                    left_gap = left_axis.get('surface_gap')
                    right_gap = right_axis.get('surface_gap')
                    left_coordinate = left_axis.get('signed_coordinate')
                    right_coordinate = right_axis.get('signed_coordinate')
                    if None in {left_gap, right_gap, left_coordinate, right_coordinate}:
                        continue
                    if float(left_coordinate) * float(right_coordinate) >= 0.0:
                        continue
                    if max(float(left_gap), float(right_gap)) > strict_surface_gap:
                        continue
                    strict_sample_pairs.append(
                        {
                            'axis': axis,
                            'combined_surface_gap': float(left_gap) + float(right_gap),
                            'left_local_point': left_contact.get('local_point'),
                            'right_local_point': right_contact.get('local_point'),
                        }
                    )
        strict_sample_pair = (
            min(strict_sample_pairs, key=lambda item: item['combined_surface_gap']) if strict_sample_pairs else None
        )
        if strict_sample_pair is not None:
            pinch_axis = strict_sample_pair['axis']
            strict_pinch_contact = True

        strict_dual_finger_contact = self._strict_dual_finger_contact(
            object_name,
            left_finger_metrics,
            right_finger_metrics,
            attach_spec=attach_spec,
        )
        interior_contact_ready = True
        if interior_scale is not None:

            def _finger_inside_contact_patch(metric: dict) -> bool:
                local_point = (metric.get('local_contact') or {}).get('local_point')
                if local_point is None or contact_box_scale.size != 3 or pinch_axis not in axis_indices:
                    return False
                local_point = np.asarray(local_point, dtype=float).reshape(-1)
                if local_point.size != 3 or interior_scale <= 0.0 or interior_scale > 1.0:
                    return False
                return all(
                    abs(float(local_point[index]))
                    <= float(contact_box_scale[index]) * 0.5 * interior_scale + interior_margin
                    for axis, index in axis_indices.items()
                    if axis != pinch_axis
                )

            interior_contact_ready = bool(
                strict_sample_pair is not None
                or (
                    _finger_inside_contact_patch(left_finger_metrics)
                    and _finger_inside_contact_patch(right_finger_metrics)
                )
            )

        require_force_contact = bool(
            attach_spec.get(
                'require_force_contact',
                attach_spec.get('require_contact_report', False),
            )
        )
        require_dual_force_contact = bool(attach_spec.get('require_dual_force_contact', False))
        force_supported_geometric_contact = bool(
            any_force_contact and interior_contact_ready and (strict_pinch_contact or strict_dual_finger_contact)
        )
        physical_contact_ready = bool(
            interior_contact_ready and (dual_force_contact or strict_pinch_contact or strict_dual_finger_contact)
        )
        if require_force_contact:
            physical_contact_ready = bool(
                dual_force_contact or (not require_dual_force_contact and force_supported_geometric_contact)
            )
        if attach_spec.get('require_opposing_force_contact'):
            # Positive pair force must not bypass opposing, in-patch geometry.
            physical_contact_ready = bool(
                dual_force_probe_valid and dual_force_contact and strict_sample_pair is not None
            )

        result = {
            'pinch_axis': pinch_axis,
            'strict_surface_gap_limit': strict_surface_gap,
            'dual_force_contact': dual_force_contact,
            'any_force_contact': any_force_contact,
            'dual_force_probe_valid': dual_force_probe_valid,
            'require_force_contact': require_force_contact,
            'require_dual_force_contact': require_dual_force_contact,
            'force_supported_geometric_contact': force_supported_geometric_contact,
            'strict_pinch_contact': strict_pinch_contact,
            'strict_sample_pair': strict_sample_pair,
            'strict_dual_finger_contact': strict_dual_finger_contact,
            'physical_contact_interior_scale': interior_scale,
            'physical_contact_interior_margin': interior_margin,
            'interior_contact_ready': interior_contact_ready,
            'physical_contact_ready': physical_contact_ready,
        }
        if attach_spec.get('continuous_physics'):
            self._write_physical_contact_trace(object_name, contact_metrics, attach_spec, result)
        return result

    def _write_physical_contact_trace(
        self, object_name, metrics, attach_spec, strict_contact, *, force_write=False, validation_stage='contact_check'
    ):
        path = os.environ.get('BEAM_CONTACT_TRACE_PATH')
        if not path:
            return
        key = (int(self.step_counter), self.phase, object_name, metrics.get('robot'))
        if not force_write and getattr(self, '_last_physical_trace_key', None) == key:
            return
        self._last_physical_trace_key = key
        robot_name = metrics['robot']
        attachment = (
            self._attachment_for(object_name, robot_name)
            if hasattr(self, '_attachment_for')
            else self._attachments.get(object_name)
        )
        object_position, object_orientation = self._resolve_object(object_name).get_pose()
        tcp_position, tcp_orientation = self._get_robot_task_pose(robot_name)
        relative_position, relative_orientation = self._current_relative_pose(object_name, robot_name)
        slim_metrics = copy.deepcopy(metrics)
        for side in ('left_finger', 'right_finger'):
            slim_metrics[side].pop('sample_contacts', None)
        record = {
            'step': int(self.step_counter),
            'phase': self.phase,
            'validation_stage': validation_stage,
            'failure_snapshot': bool(force_write),
            'phase_step': int(self.phase_step_counter),
            'object': object_name,
            'robot': robot_name,
            'gripper_q': self._get_robot_gripper_opening(robot_name),
            'gripper_command': self._current_gripper_command(self.get_current_phase_spec(), robot_name),
            'object_position': np.asarray(object_position).tolist(),
            'object_orientation': np.asarray(object_orientation).tolist(),
            'object_velocity': self._object_velocity_metrics(object_name),
            'tcp_position': np.asarray(tcp_position).tolist(),
            'tcp_orientation': np.asarray(tcp_orientation).tolist(),
            'relative_position': np.asarray(relative_position).tolist(),
            'relative_orientation': np.asarray(relative_orientation).tolist(),
            'grasp_reference_position': None if attachment is None else attachment.get('position'),
            'grasp_reference_orientation': None if attachment is None else attachment.get('orientation'),
            'hold_grasp_reference': None if attachment is None else attachment.get('hold_grasp_reference'),
            'attach_step': None if attachment is None else attachment.get('attach_step'),
            'contact_metrics': slim_metrics,
            'strict_contact': strict_contact,
            'collision_enabled': self._object_collision_enabled.get(object_name),
            'rigid_body_state': [],
        }
        prim = self._object_prims.get(object_name)
        robot = getattr(self, 'robots', {}).get(robot_name)
        diagnostics = getattr(robot, 'get_gripper_diagnostics', None)
        if callable(diagnostics):
            record['gripper_diagnostics'] = diagnostics()
        if os.environ.get('BEAM_SUPPORT_CONTACT_TRACE') == '1':
            record['support_contacts'] = []
            target_path = self._resolve_object(object_name).unwrap().prim_path
            body_paths = [target_path] + [metrics[s].get('prim_path') for s in ('left_finger', 'right_finger')]
            expanded = bool(force_write or int(self.step_counter) % 8 == 0)
            record['full_gripper_environment_sample'] = expanded
            if expanded:
                record['gripper_bodies'] = []
                for link in (
                    'base_link',
                    'left_outer_knuckle',
                    'left_outer_finger',
                    'left_inner_finger',
                    'left_inner_knuckle',
                    'right_outer_knuckle',
                    'right_outer_finger',
                    'right_inner_finger',
                    'right_inner_knuckle',
                ):
                    body = self._robot_rigid_body_by_suffix(robot_name, 'Robotiq_2F_85/' + link)
                    if body is None:
                        record['gripper_bodies'].append({'link': link, 'valid': False})
                        continue
                    # USD prim paths are case sensitive. The classification
                    # helper lowercases names and cannot be used for a probe.
                    body_path = str(body.unwrap().prim_path)
                    position, orientation = body.get_pose()
                    record['gripper_bodies'].append(
                        {
                            'link': link,
                            'valid': True,
                            'path': body_path,
                            'position': np.asarray(position).tolist(),
                            'orientation': np.asarray(orientation).tolist(),
                        }
                    )
                    body_paths.append(body_path)
                if robot is not None:
                    record['last_applied_actions'] = robot.get_last_action()
                    record['articulation_joint_positions'] = np.asarray(
                        robot.articulation.get_joint_positions()
                    ).tolist()
                    record['articulation_joint_velocities'] = np.asarray(
                        robot.articulation.get_joint_velocities()
                    ).tolist()
                from isaacsim.core.api import SimulationContext

                context = SimulationContext.instance()
                record['physics_time'] = float(context.current_time)
                record['physics_step_index'] = int(context.current_time_step_index)
            for support_name in (
                'fabrica_fixture',
                'fixture_support',
                'factory_tabletop_visual',
                'optical_board',
                'assembly_support',
            ):
                if support_name not in self._object_prims:
                    continue
                support_path = str(self._object_prims[support_name].GetPath())
                for body_path in dict.fromkeys(body_paths):
                    if body_path:
                        observation = self._pair_contact_observation(body_path, support_path)
                        observation['support_object'] = support_name
                        record['support_contacts'].append(observation)
            if validation_stage == 'pregrasp' and expanded:
                record['neighbor_contacts'] = []
                for name, other in self._object_prims.items():
                    if not name.startswith('fabrica_beam_') or name == object_name:
                        continue
                    for body_path in dict.fromkeys(body_paths):
                        if body_path:
                            observation = self._pair_contact_observation(body_path, str(other.GetPath()))
                            observation['other_object'] = name
                            record['neighbor_contacts'].append(observation)
        if prim is not None:
            for body in self._iter_rigid_body_prims(prim):
                record['rigid_body_state'].append(
                    {
                        'path': str(body.GetPath()),
                        'kinematic': body.GetAttribute('physics:kinematicEnabled').Get(),
                        'disable_gravity': body.GetAttribute('physxRigidBody:disableGravity').Get(),
                    }
                )
        # Fail visibly if requested diagnostics cannot be written.
        with open(path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record) + '\n')

    def _strict_dual_finger_contact(
        self,
        object_name: str,
        left_finger_metrics: dict,
        right_finger_metrics: dict,
        *,
        attach_spec: dict | None = None,
    ) -> bool:
        attach_spec = attach_spec or {}
        slender_attach = self._is_slender_attach_object(object_name, attach_spec=attach_spec)
        strict_surface_gap = float(
            attach_spec.get(
                'physical_attach_surface_gap',
                0.0025 if slender_attach else 0.004,
            )
        )
        attach_mode = self._attachment_mode(attach_spec)
        configured_axes = attach_spec.get('physical_contact_axes')
        if configured_axes is None:
            allowed_axes = ('x', 'y') if attach_mode in self._PHYSICAL_GRASP_ATTACHMENT_MODES else ('x', 'y', 'z')
        elif isinstance(configured_axes, str):
            allowed_axes = tuple(axis.strip().lower() for axis in configured_axes.split(',') if axis.strip())
        else:
            allowed_axes = tuple(str(axis).strip().lower() for axis in configured_axes if str(axis).strip())

        def _axis_contact(metric: dict, axis: str) -> bool:
            axis_contact = (((metric or {}).get('local_contact') or {}).get('axes') or {}).get(axis)
            if axis_contact is None:
                return False
            surface_gap = axis_contact.get('surface_gap')
            if surface_gap is None:
                return False
            return bool(bool(axis_contact.get('contact')) and float(surface_gap) <= strict_surface_gap)

        def _opposite_sides(axis: str) -> bool:
            left_axis = (((left_finger_metrics or {}).get('local_contact') or {}).get('axes') or {}).get(axis)
            right_axis = (((right_finger_metrics or {}).get('local_contact') or {}).get('axes') or {}).get(axis)
            if left_axis is None or right_axis is None:
                return False
            left_coordinate = left_axis.get('signed_coordinate')
            right_coordinate = right_axis.get('signed_coordinate')
            if left_coordinate is None or right_coordinate is None:
                return False
            return float(left_coordinate) * float(right_coordinate) < 0.0

        if not bool((left_finger_metrics or {}).get('geometric_contact')):
            return False
        if not bool((right_finger_metrics or {}).get('geometric_contact')):
            return False
        if bool(attach_spec.get('allow_cross_axis_dual_finger_contact', False)):
            left_surface_gap = left_finger_metrics.get('surface_gap')
            right_surface_gap = right_finger_metrics.get('surface_gap')
            if (
                left_surface_gap is not None
                and right_surface_gap is not None
                and max(float(left_surface_gap), float(right_surface_gap)) <= strict_surface_gap
            ):
                return True
        return any(
            _axis_contact(left_finger_metrics, axis)
            and _axis_contact(right_finger_metrics, axis)
            and _opposite_sides(axis)
            for axis in allowed_axes
        )

    def _attachment_joint_path(self, object_name: str, *, compliant: bool = False) -> str:
        """Return a stable, mode-specific attachment joint path.

        PhysX processes USD prim deletion asynchronously while a simulation is
        playing.  Replacing a FixedJoint with a generic Joint at the same path
        in one control tick can therefore remove relationships authored for the
        new joint.  Keep the two lifetimes separate so this transition is safe
        for every robot and assembly part.
        """

        object_rigid_body = self._resolve_object(object_name)
        joint_name = 'assembly_compliant_attachment_joint' if compliant else 'assembly_attachment_joint'
        return f'{object_rigid_body.unwrap().prim_path}/{joint_name}'

    @staticmethod
    def _joint_has_expected_bodies(joint_prim, *, body0: str, body1: str) -> bool:
        """Verify that a newly-authored joint retained both rigid-body targets."""

        try:
            body0_targets = [str(path) for path in joint_prim.GetRelationship('physics:body0').GetTargets()]
            body1_targets = [str(path) for path in joint_prim.GetRelationship('physics:body1').GetTargets()]
        except Exception:
            return False
        return body0_targets == [str(body0)] and body1_targets == [str(body1)]

    def _remove_attachment_joint(self, object_name: str):
        try:
            from isaacsim.core.utils.prims import delete_prim
        except ImportError:
            from omni.isaac.core.utils.prims import delete_prim

        joint_path = self._attachment_joints.pop(object_name, None)
        if joint_path is None:
            return
        try:
            delete_prim(joint_path)
        except Exception:
            return

    def relax_fixed_attachment_to_physical_hold(
        self,
        object_name: str,
        *,
        locked_linear_world_direction=None,
    ) -> bool:
        attachment_state = self._attachments.get(str(object_name))
        if attachment_state is None:
            return False
        if attachment_state.get('mode') == 'compliant_joint':
            return True
        if attachment_state.get('mode') != 'fixed_joint':
            return False

        robot_name = attachment_state.get('robot_name')
        if robot_name is None:
            return False
        attach_spec = dict(attachment_state.get('attach_spec') or {})
        if locked_linear_world_direction is not None:
            locked_direction = np.asarray(locked_linear_world_direction, dtype=float)
            locked_direction_norm = float(np.linalg.norm(locked_direction))
            if (
                locked_direction.shape != (3,)
                or not np.all(np.isfinite(locked_direction))
                or not np.isfinite(locked_direction_norm)
                or locked_direction_norm <= 1e-9
            ):
                raise ValueError('locked_linear_world_direction must be a finite non-zero 3-vector.')
            attach_spec['compliant_hold_locked_linear_world_direction'] = (
                locked_direction / locked_direction_norm
            ).tolist()
        collision_disabled = bool(attachment_state.get('collision_disabled', False))
        contact_metrics = (
            copy.deepcopy(attachment_state.get('contact_metrics') or {})
            if collision_disabled
            else self._gripper_contact_metrics(
                str(object_name),
                str(robot_name),
                attach_spec=attach_spec,
            )
        )
        strict_contact = self._strict_physical_grasp_contact(
            str(object_name),
            contact_metrics,
            attach_spec=attach_spec,
        )
        if not bool(strict_contact.get('physical_contact_ready')):
            return False

        relative_position, relative_orientation = self._current_relative_pose(
            str(object_name),
            str(robot_name),
        )
        filtered_paths = attachment_state.get('filtered_gripper_collision_paths') or []
        self._remove_attachment_joint(str(object_name))
        joint_path = self._create_compliant_attachment_joint(
            str(object_name),
            str(robot_name),
            attach_spec=attach_spec,
        )
        if joint_path is None:
            replacement_path = self._create_attachment_joint(str(object_name), str(robot_name))
            attachment_state['joint_path'] = replacement_path
            return False
        filter_gripper_collisions = bool(attach_spec.get('compliant_hold_filter_gripper_collisions', True))
        if filter_gripper_collisions and not filtered_paths:
            filtered_paths = self._set_attachment_gripper_collision_filter(
                str(object_name),
                str(robot_name),
                enabled=True,
            )
        elif filtered_paths and not filter_gripper_collisions:
            self._set_attachment_gripper_collision_filter(
                str(object_name),
                str(robot_name),
                enabled=False,
                filtered_paths=filtered_paths,
            )
            filtered_paths = []
        attachment_state.update(
            {
                'mode': 'compliant_joint',
                'joint_path': joint_path,
                'position': np.asarray(relative_position, dtype=float).tolist(),
                'orientation': normalize_quat(relative_orientation).tolist(),
                'attach_spec': attach_spec,
                'filtered_gripper_collision_paths': list(filtered_paths),
                'collision_disabled': False,
                'attach_step': int(self.step_counter),
                'relaxed_from_fixed_joint_step': int(self.step_counter),
            }
        )
        if collision_disabled:
            self._set_object_collision(str(object_name), True)
        return True

    def _create_compliant_attachment_joint(
        self,
        object_name: str,
        robot_name: str,
        *,
        attach_spec: dict,
    ) -> str | None:
        self._trace_beam_state_write('create_compliant_attachment_joint', object_name, {'robot': robot_name})
        object_rigid_body = self._resolve_object(object_name)
        hand_rigid_body = self._get_robot_hand_rigid_body(robot_name)
        if hand_rigid_body is None:
            return None

        # Use a distinct prim from the fixed joint that is being removed in
        # relax_fixed_attachment_to_physical_hold().
        joint_path = self._attachment_joint_path(object_name, compliant=True)
        object_position, object_orientation = object_rigid_body.get_pose()
        hand_position, hand_orientation = hand_rigid_body.get_pose()
        hand_relative_position, hand_relative_orientation = relative_pose(
            base_position=np.asarray(hand_position, dtype=float),
            base_orientation=np.asarray(hand_orientation, dtype=float),
            world_position=np.asarray(object_position, dtype=float),
            world_orientation=np.asarray(object_orientation, dtype=float),
        )
        object_rigid_body.set_linear_velocity(np.zeros(3))
        try:
            object_rigid_body.unwrap().set_angular_velocity(np.zeros(3))
        except Exception:
            pass

        try:
            object_mass = float(object_rigid_body.get_mass())
        except Exception:
            object_mass = 1.0
        drive_parameters = self._compliant_attachment_drive_parameters(
            object_mass=object_mass,
            grasp_lever_arm=float(np.linalg.norm(hand_relative_position)),
            attach_spec=attach_spec,
        )

        try:
            from pxr import UsdPhysics

            locked_linear_world_direction = attach_spec.get('compliant_hold_locked_linear_world_direction')
            if locked_linear_world_direction is None:
                parent_frame_orientation = np.array(
                    [1.0, 0.0, 0.0, 0.0],
                    dtype=float,
                )
                child_frame_orientation = np.asarray(
                    hand_relative_orientation,
                    dtype=float,
                )
            else:
                joint_world_orientation = self._quat_align_local_z(locked_linear_world_direction)
                parent_frame_orientation = normalize_quat(
                    quat_multiply(
                        quat_conjugate(object_orientation),
                        joint_world_orientation,
                    )
                )
                child_frame_orientation = normalize_quat(
                    quat_multiply(
                        quat_conjugate(hand_orientation),
                        joint_world_orientation,
                    )
                )

            joint_prim = create_joint(
                prim_path=joint_path,
                joint_type='Joint',
                body0=object_rigid_body.unwrap().prim_path,
                body1=hand_rigid_body.unwrap().prim_path,
                enabled=True,
                joint_frame_in_parent_frame_pos=np.zeros(3, dtype=float),
                joint_frame_in_parent_frame_quat=parent_frame_orientation,
                joint_frame_in_child_frame_pos=np.asarray(hand_relative_position, dtype=float),
                joint_frame_in_child_frame_quat=child_frame_orientation,
            )
            if not self._joint_has_expected_bodies(
                joint_prim,
                body0=object_rigid_body.unwrap().prim_path,
                body1=hand_rigid_body.unwrap().prim_path,
            ):
                raise RuntimeError('created compliant joint is missing one or both rigid-body relationships')
            linear_limit = drive_parameters['linear_limit']
            locked_linear_limit = drive_parameters['locked_linear_limit']
            angular_limit_degrees = drive_parameters['angular_limit_degrees']
            linear_drive = {
                'type': 'force',
                'max_force': drive_parameters['linear_max_force'],
                'target_position': 0.0,
                'target_velocity': 0.0,
                'damping': drive_parameters['linear_damping'],
                'stiffness': drive_parameters['linear_stiffness'],
            }
            angular_drive = {
                'type': 'force',
                'max_force': drive_parameters['angular_max_force'],
                'target_position': 0.0,
                'target_velocity': 0.0,
                'damping': drive_parameters['angular_damping'],
                'stiffness': drive_parameters['angular_stiffness'],
            }
            for drive_name in ('transX', 'transY', 'transZ'):
                axis_limit = (
                    locked_linear_limit
                    if locked_linear_world_direction is not None and drive_name == 'transZ'
                    else linear_limit
                )
                limit_api = UsdPhysics.LimitAPI.Apply(joint_prim, drive_name)
                limit_api.CreateLowAttr(-axis_limit)
                limit_api.CreateHighAttr(axis_limit)
                self._apply_configured_joint_drive(
                    joint_prim,
                    {'name': drive_name, **linear_drive},
                )
            for drive_name in ('rotX', 'rotY', 'rotZ'):
                limit_api = UsdPhysics.LimitAPI.Apply(joint_prim, drive_name)
                limit_api.CreateLowAttr(-angular_limit_degrees)
                limit_api.CreateHighAttr(angular_limit_degrees)
                self._apply_configured_joint_drive(
                    joint_prim,
                    {'name': drive_name, **angular_drive},
                )
        except Exception as exc:
            print(
                '[ur5e-insertion-compliance-error] ' f'object={object_name} robot={robot_name} error={exc!r}',
                flush=True,
            )
            return None
        self._attachment_joints[object_name] = joint_path
        print(
            '[ur5e-compliant-joint] '
            f'object={object_name} robot={robot_name} mass={object_mass} '
            f'lever_arm={float(np.linalg.norm(hand_relative_position))} '
            f'linear_max_force={drive_parameters["linear_max_force"]} '
            f'linear_stiffness={drive_parameters["linear_stiffness"]} '
            f'linear_damping={drive_parameters["linear_damping"]} '
            f'angular_max_force={drive_parameters["angular_max_force"]} '
            f'angular_stiffness={drive_parameters["angular_stiffness"]} '
            f'angular_damping={drive_parameters["angular_damping"]} '
            f'locked_linear_world_direction={locked_linear_world_direction} '
            f'locked_linear_limit={drive_parameters["locked_linear_limit"]}',
            flush=True,
        )
        return joint_path

    @staticmethod
    def _quat_align_local_z(world_direction) -> np.ndarray:
        direction = np.asarray(world_direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if direction.shape != (3,) or not np.all(np.isfinite(direction)) or not np.isfinite(norm) or norm <= 1e-9:
            raise ValueError('Joint alignment direction must be a finite non-zero 3-vector.')
        direction = direction / norm
        local_z = np.asarray([0.0, 0.0, 1.0], dtype=float)
        dot = float(np.clip(np.dot(local_z, direction), -1.0, 1.0))
        if dot <= -1.0 + 1e-9:
            return np.asarray([0.0, 1.0, 0.0, 0.0], dtype=float)
        cross = np.cross(local_z, direction)
        return normalize_quat([1.0 + dot, *cross])

    @staticmethod
    def _compliant_attachment_drive_parameters(
        *,
        object_mass: float,
        grasp_lever_arm: float,
        attach_spec: dict,
    ) -> dict[str, float]:
        mass = max(float(object_mass), 1e-3)
        lever_arm = max(float(grasp_lever_arm), 0.02)
        linear_limit = max(
            float(attach_spec.get('compliant_hold_linear_limit', 0.006)),
            1e-4,
        )
        locked_linear_limit = max(
            float(attach_spec.get('compliant_hold_locked_linear_limit', 0.00025)),
            0.0,
        )
        angular_limit_degrees = max(
            float(attach_spec.get('compliant_hold_angular_limit_degrees', 6.0)),
            0.1,
        )
        angular_limit = np.deg2rad(angular_limit_degrees)
        gravity_multiplier = max(
            float(attach_spec.get('compliant_hold_gravity_force_multiplier', 6.0)),
            1.0,
        )
        damping_ratio = max(
            float(attach_spec.get('compliant_hold_drive_damping_ratio', 1.0)),
            0.0,
        )
        torque_force_fraction = max(
            float(attach_spec.get('compliant_hold_torque_force_fraction', 0.5)),
            0.0,
        )

        minimum_linear_force = float(attach_spec.get('compliant_hold_linear_max_force', 20.0))
        linear_force_cap = max(
            float(attach_spec.get('compliant_hold_linear_force_cap', 120.0)),
            minimum_linear_force,
        )
        linear_max_force = min(
            max(minimum_linear_force, mass * 9.81 * gravity_multiplier),
            linear_force_cap,
        )
        linear_stiffness = max(
            float(attach_spec.get('compliant_hold_linear_stiffness', 500.0)),
            linear_max_force / (2.0 * linear_limit),
        )
        linear_damping = max(
            float(attach_spec.get('compliant_hold_linear_damping', 10.0)),
            2.0 * damping_ratio * float(np.sqrt(linear_stiffness * mass)),
        )

        minimum_angular_force = float(attach_spec.get('compliant_hold_angular_max_force', 2.0))
        angular_force_cap = max(
            float(attach_spec.get('compliant_hold_angular_force_cap', 12.0)),
            minimum_angular_force,
        )
        angular_max_force = min(
            max(
                minimum_angular_force,
                linear_max_force * lever_arm * torque_force_fraction,
            ),
            angular_force_cap,
        )
        angular_stiffness = max(
            float(attach_spec.get('compliant_hold_angular_stiffness', 5.0)),
            angular_max_force / (2.0 * angular_limit),
        )
        rotational_inertia = max(mass * lever_arm * lever_arm, 1e-4)
        angular_damping = max(
            float(attach_spec.get('compliant_hold_angular_damping', 0.2)),
            2.0 * damping_ratio * float(np.sqrt(angular_stiffness * rotational_inertia)),
        )
        return {
            'linear_limit': linear_limit,
            'locked_linear_limit': min(locked_linear_limit, linear_limit),
            'angular_limit_degrees': angular_limit_degrees,
            'linear_max_force': linear_max_force,
            'linear_stiffness': linear_stiffness,
            'linear_damping': linear_damping,
            'angular_max_force': angular_max_force,
            'angular_stiffness': angular_stiffness,
            'angular_damping': angular_damping,
        }

    def _create_attachment_joint(self, object_name: str, robot_name: str) -> str | None:
        self._trace_beam_state_write('create_fixed_attachment_joint', object_name, {'robot': robot_name})
        object_rigid_body = self._resolve_object(object_name)
        hand_rigid_body = self._get_robot_hand_rigid_body(robot_name)
        if hand_rigid_body is None:
            return None

        joint_path = self._attachment_joint_path(object_name)
        self._remove_attachment_joint(object_name)
        object_position, object_orientation = object_rigid_body.get_pose()
        hand_position, hand_orientation = hand_rigid_body.get_pose()
        hand_relative_position, hand_relative_orientation = relative_pose(
            base_position=np.asarray(hand_position, dtype=float),
            base_orientation=np.asarray(hand_orientation, dtype=float),
            world_position=np.asarray(object_position, dtype=float),
            world_orientation=np.asarray(object_orientation, dtype=float),
        )
        object_rigid_body.set_linear_velocity(np.zeros(3))
        try:
            object_rigid_body.unwrap().set_angular_velocity(np.zeros(3))
        except Exception:
            pass
        try:
            object_prim = self._object_prims.get(object_name)
            object_body_path = str(object_rigid_body.unwrap().prim_path)
            rb_prims = list(self._iter_rigid_body_prims(object_prim)) if object_prim is not None else []
            if rb_prims:
                object_body_path = str(rb_prims[0].GetPath())
            # Pin the fixed-joint anchor to the object's current world pose so both bodies agree on
            # the same frame when the joint is created. Leaving these frames implicit allows PhysX
            # to infer slightly disjoint anchors, which shows up as snap / hover artifacts.
            create_joint(
                prim_path=joint_path,
                joint_type='FixedJoint',
                body0=object_body_path,
                body1=hand_rigid_body.unwrap().prim_path,
                enabled=True,
                joint_frame_in_parent_frame_pos=np.zeros(3, dtype=float),
                joint_frame_in_parent_frame_quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
                joint_frame_in_child_frame_pos=np.asarray(hand_relative_position, dtype=float),
                joint_frame_in_child_frame_quat=np.asarray(hand_relative_orientation, dtype=float),
            )
        except Exception:
            return None
        self._attachment_joints[object_name] = joint_path
        return joint_path

    def _clear_attachment_state(
        self,
        object_name: str,
        *,
        enable_collision: bool = True,
        clear_gripper_collision_filter: bool = True,
    ):
        attachment_state = self._attachments.pop(object_name, None)
        self._remove_attachment_joint(object_name)
        if attachment_state is not None:
            if attachment_state.get('kinematic_peel_carry'):
                self._set_object_kinematic_enabled(object_name, False)
            if str(attachment_state.get('mode', '')).lower() == 'fixed_joint' and not (
                attachment_state.get('attach_spec') or {}
            ).get('continuous_physics'):
                # Only the legacy fixed-joint demonstration clears its release
                # impulse. Continuous physical grasping retains measured motion.
                self._zero_object_velocity(object_name)
            filtered_paths = attachment_state.get('filtered_gripper_collision_paths') or []
            preconfigured_key = (
                str(object_name),
                str(attachment_state.get('robot_name', '')),
            )
            filter_is_preconfigured = preconfigured_key in getattr(
                self,
                '_preconfigured_attachment_collision_filters',
                {},
            )
            if filtered_paths and not filter_is_preconfigured and clear_gripper_collision_filter:
                self._set_attachment_gripper_collision_filter(
                    object_name,
                    str(attachment_state.get('robot_name', '')),
                    enabled=False,
                    filtered_paths=filtered_paths,
                )
            elif filtered_paths and not filter_is_preconfigured and not clear_gripper_collision_filter:
                # Keep filters; remember so a later phase can clear them.
                self._pending_gripper_collision_filters = getattr(self, '_pending_gripper_collision_filters', {})
                self._pending_gripper_collision_filters[object_name] = {
                    'robot_name': str(attachment_state.get('robot_name', '')),
                    'filtered_paths': list(filtered_paths),
                }
        continuous = bool(((attachment_state or {}).get('attach_spec') or {}).get('continuous_physics'))
        if enable_collision and (not continuous or not self._object_collision_enabled.get(object_name, True)):
            self._set_object_collision(object_name, True)
        return attachment_state

    def _get_robot_eef_pose(self, robot_name: str):
        try:
            robot = self.robots[robot_name]
            reader = getattr(robot, 'get_measured_eef_pose', robot.articulation.end_effector.get_pose)
            return reader()
        except Exception:
            robot = self.robots[robot_name]
            try:
                return robot.articulation.get_pose()
            except Exception:
                return np.zeros(3, dtype=float), np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    def _get_robot_kinematics_pose(self, robot_name: str):
        """Return Lula's Panda hand pose when the IK controller exposes one."""

        robot = self.robots[robot_name]
        controller = robot.controllers.get(self._ARM_IK_CONTROLLER_NAME)
        if controller is not None:
            try:
                controller_obs = controller.get_obs()
            except Exception:
                controller_obs = None
            if controller_obs:
                position = controller_obs.get('eef_position')
                orientation = controller_obs.get('eef_orientation')
                if position is not None and orientation is not None:
                    return np.asarray(position, dtype=float), np.asarray(orientation, dtype=float)
        return None

    def _get_robot_control_pose(self, robot_name: str):
        """Return the frame used by Cartesian targets and the IK controller."""

        kinematics_pose = self._get_robot_kinematics_pose(robot_name)
        if kinematics_pose is not None:
            return kinematics_pose
        return self._get_robot_task_pose(robot_name)

    def _physical_relative_pose_to_control_frame(
        self,
        robot_name: str,
        local_position,
        local_orientation,
    ):
        """Express a physical-gripper relative pose in Lula's control frame."""

        physical_position, physical_orientation = self._get_robot_task_pose(robot_name)
        control_position, control_orientation = self._get_robot_control_pose(robot_name)
        world_position, world_orientation = compose_pose(
            base_position=physical_position,
            base_orientation=physical_orientation,
            local_position=local_position,
            local_orientation=local_orientation,
        )
        return relative_pose(
            base_position=control_position,
            base_orientation=control_orientation,
            world_position=world_position,
            world_orientation=world_orientation,
        )

    def _get_robot_pose_frame_diagnostic(self, robot_name: str) -> dict:
        """Expose the physical-hand versus Lula-frame agreement for rollouts."""

        physical_position, physical_orientation = self._get_robot_eef_pose(robot_name)
        diagnostic = {
            'physical_position': np.asarray(physical_position, dtype=float),
            'physical_orientation': np.asarray(physical_orientation, dtype=float),
            'kinematics_position': None,
            'kinematics_orientation': None,
            'position_error': None,
            'orientation_error': None,
        }
        kinematics_pose = self._get_robot_kinematics_pose(robot_name)
        if kinematics_pose is None:
            return diagnostic
        kinematics_position, kinematics_orientation = kinematics_pose
        position_error, orientation_error = pose_error(
            current_position=np.asarray(physical_position, dtype=float),
            current_orientation=np.asarray(physical_orientation, dtype=float),
            target_position=np.asarray(kinematics_position, dtype=float),
            target_orientation=np.asarray(kinematics_orientation, dtype=float),
        )
        diagnostic.update(
            {
                'kinematics_position': np.asarray(kinematics_position, dtype=float),
                'kinematics_orientation': np.asarray(kinematics_orientation, dtype=float),
                'position_error': position_error,
                'orientation_error': orientation_error,
            }
        )
        return diagnostic

    def _get_robot_task_pose(self, robot_name: str):
        """Use the simulated hand frame for contact, attachment, and recording.

        Lula is the IK solver, not the source of truth for physical interaction.
        Keeping this contract explicit prevents a solver/USD TCP mismatch from
        producing visually plausible but physically detached grasps.
        """

        if getattr(self, '_preserve_beam_v169_task_pose', False):
            # v169's continuous Beam controller and captured relative grasps
            # share the measured-joint Lula frame. Preserve that interface;
            # physical-body poses remain available to contact probes and the
            # explicit frame diagnostic without introducing any state writes.
            kinematics_pose = self._get_robot_kinematics_pose(robot_name)
            if kinematics_pose is not None:
                return kinematics_pose
        return self._get_robot_eef_pose(robot_name)

    def _get_robot_attach_reference_position(self, robot_name: str) -> np.ndarray:
        finger_rigid_bodies = self._get_robot_finger_rigid_bodies(robot_name)
        contact_points = []
        for finger_name, rigid_body in finger_rigid_bodies.items():
            fingertip_position = self._finger_contact_point(rigid_body, finger_name=finger_name)
            if fingertip_position is not None:
                contact_points.append(np.asarray(fingertip_position, dtype=float))
                continue
            if rigid_body is not None:
                finger_position, _ = rigid_body.get_pose()
                contact_points.append(np.asarray(finger_position, dtype=float))
        if contact_points:
            return np.mean(np.asarray(contact_points, dtype=float), axis=0)
        robot_position, _ = self._get_robot_task_pose(robot_name)
        return np.asarray(robot_position, dtype=float)

    def _get_robot_gripper_opening(self, robot_name: str) -> float | None:
        robot = self.robots[robot_name]
        controller = robot.controllers.get(self._GRIPPER_CONTROLLER_NAME)
        if controller is None:
            return None
        try:
            controller_obs = controller.get_obs()
        except Exception:
            return None
        gripper_positions = controller_obs.get('gripper_pos')
        if gripper_positions is None:
            return None
        gripper_positions = np.asarray(gripper_positions, dtype=float)
        if gripper_positions.size == 0:
            return None
        return float(np.max(np.abs(gripper_positions)))

    def _gripper_normalized_openness(self, robot_name: str) -> float | None:
        """Read measured opening in [closed=0, open=1], not raw joint radians."""
        config = self.robots[robot_name].config
        open_q = getattr(config, 'gripper_open_position', None)
        closed_q = getattr(config, 'gripper_closed_position', None)
        measured = self._get_robot_gripper_opening(robot_name)
        if any(value is None or not np.isfinite(value) for value in (open_q, closed_q, measured)):
            return None
        if abs(open_q - closed_q) < 1e-8:
            return None
        return float(np.clip((measured - closed_q) / (open_q - closed_q), 0.0, 1.0))

    @staticmethod
    def _contact_axis_for_gripper_limit(contact_metrics: dict | None) -> str | None:
        if not isinstance(contact_metrics, dict):
            return None
        axis = contact_metrics.get('pinch_axis') or contact_metrics.get('caging_axis')
        if axis in {'x', 'y', 'z'}:
            return axis
        return None

    def _gripper_opening_limit(
        self,
        object_name: str,
        attach_spec: dict,
        *,
        contact_metrics: dict | None = None,
        hold_phase: bool = False,
        within_grace: bool = False,
    ) -> float:
        if attach_spec.get('continuous_physics') and 'release_open_openness' in attach_spec:
            config = self.robots[attach_spec['robot']].config
            open_q = getattr(config, 'gripper_open_position', None)
            closed_q = getattr(config, 'gripper_closed_position', None)
            if open_q is not None and closed_q is not None and closed_q > open_q:
                # Robotiq driver radians increase while closing. The Franka
                # upper-width test would reject a stronger, valid pinch. Here
                # force/contact/slip gates establish grasp; this is a range guard.
                return float(closed_q) + 0.01
        base_threshold = float(attach_spec.get('gripper_closed_threshold', self._GRIPPER_CLOSED_THRESHOLD))
        default_margin = 0.004 if hold_phase else 0.002
        base_margin = float(attach_spec.get('gripper_closed_margin', default_margin))
        opening_limit = base_threshold + base_margin

        contact_axis = self._contact_axis_for_gripper_limit(contact_metrics)
        if contact_axis is not None:
            axis_index = {'x': 0, 'y': 1, 'z': 2}[contact_axis]
            object_scale = self._contact_box_scale(object_name, attach_spec=attach_spec)
            if object_scale.size > axis_index:
                object_half_extent = max(float(object_scale[axis_index]) * 0.5, 0.0)
                object_margin_key = 'hold_gripper_object_margin' if hold_phase else 'attach_gripper_object_margin'
                default_object_margin = 0.010 if hold_phase else 0.008
                opening_limit = max(
                    opening_limit,
                    object_half_extent + float(attach_spec.get(object_margin_key, default_object_margin)),
                )

        if within_grace:
            opening_limit += float(attach_spec.get('hold_grace_extra_opening', 0.008))

        return opening_limit

    def _physical_hold_within_grace(self, attachment_state: dict, attach_spec: dict) -> bool:
        hold_grace_steps = max(int(attach_spec.get('hold_grace_steps', 12)), 0)
        if hold_grace_steps <= 0:
            return False
        # Fresh grace window after kinematic→dynamic peel handoff (v46).
        handoff_step = attachment_state.get('kinematic_handoff_step')
        if handoff_step is not None:
            try:
                if int(self.step_counter) - int(handoff_step) <= max(
                    hold_grace_steps,
                    int(attach_spec.get('kinematic_handoff_grace_steps', 240)),
                ):
                    return True
            except Exception:
                pass
        attach_step = attachment_state.get('attach_step')
        if attach_step is None:
            return False
        try:
            attach_step = int(attach_step)
        except Exception:
            return False
        return int(self.step_counter) - attach_step <= hold_grace_steps

    def _pure_physical_release_ready(self, object_name: str, attachment_state: dict) -> bool:
        robot_name = attachment_state.get('robot_name')
        if robot_name is None:
            return False
        phase_spec = self.get_current_phase_spec() or {}
        gripper_command = self._current_gripper_command(phase_spec, robot_name)

        if gripper_command != 'open':
            return False

        attach_spec = attachment_state.get('attach_spec') or {}
        min_release_steps = max(int(attach_spec.get('release_min_steps', 4)), 0)
        if int(self.phase_step_counter) < min_release_steps:
            return False

        partial = phase_spec.get('physical_gripper_release') or {}
        if partial.get('robot') == robot_name and partial.get('object') == object_name:
            from toolkits.factory_dual_franka_assembly.physical_release import (
                clear_contact_ready,
            )

            metrics = self._gripper_contact_metrics(object_name, robot_name, attach_spec=attach_spec)
            fingers = [metrics.get(side, {}) for side in ('left_finger', 'right_finger')]
            key = (self.phase_index, self.phase_entry_step)
            state = attachment_state.setdefault('release_contact_qualification', {})
            if state.get('phase_key') != key:
                state.clear()
                state['phase_key'] = key
            return clear_contact_ready(
                state,
                step=int(self.step_counter),
                openness=self._gripper_normalized_openness(robot_name),
                minimum_openness=partial['minimum_openness'],
                stable_steps=partial['clear_force_steps'],
                forces=[f.get('force') for f in fingers],
                probes_valid=all(f.get('force_probe_valid') for f in fingers),
                threshold=float(attach_spec.get('contact_force_threshold', 0.1)),
            )

        if 'release_open_openness' in attach_spec:
            openness = self._gripper_normalized_openness(robot_name)
            if openness is None or openness < float(attach_spec['release_open_openness']):
                return False
            metrics = self._gripper_contact_metrics(object_name, robot_name, attach_spec=attach_spec)
            threshold = float(attach_spec.get('contact_force_threshold', 0.1))
            # A missing probe is not evidence of release; nor is losing just
            # one contact while the other finger still loads the part.
            for side in ('left_finger', 'right_finger'):
                finger = metrics.get(side, {})
                try:
                    force = float(finger.get('force', np.nan))
                except (TypeError, ValueError):
                    return False
                if not finger.get('force_probe_valid') or not np.isfinite(force) or not 0.0 <= force < threshold:
                    return False
            return True

        gripper_opening = self._get_robot_gripper_opening(robot_name)
        physical_grasp_min_opening = float(
            attach_spec.get(
                'physical_grasp_min_opening',
                max(
                    float(attach_spec.get('physical_grasp_min_opening_ratio', 0.45))
                    * max(float(np.min(self._contact_box_scale(object_name, attach_spec=attach_spec)[:2])), 0.0)
                    * 0.5,
                    0.008,
                ),
            )
        )
        release_contact_spec = dict(attach_spec)
        release_contact_distance = attach_spec.get('release_finger_contact_distance')
        if release_contact_distance is not None:
            release_contact_spec['finger_contact_distance'] = float(release_contact_distance)
        contact_metrics = self._gripper_contact_metrics(object_name, robot_name, attach_spec=release_contact_spec)
        strict_contact = self._strict_physical_grasp_contact(
            object_name,
            contact_metrics,
            attach_spec=release_contact_spec,
        )
        release_opening_threshold = float(
            attach_spec.get(
                'release_gripper_opening_threshold',
                max(
                    float(attach_spec.get('gripper_closed_threshold', self._GRIPPER_CLOSED_THRESHOLD)) + 0.010,
                    physical_grasp_min_opening + 0.012,
                    0.026,
                ),
            )
        )
        release_axis = self._contact_axis_for_gripper_limit(contact_metrics)
        if release_axis in {'x', 'y', 'z'}:
            axis_index = {'x': 0, 'y': 1, 'z': 2}[release_axis]
            object_scale = self._contact_box_scale(object_name, attach_spec=attach_spec)
            if object_scale.size > axis_index:
                release_opening_threshold = max(
                    release_opening_threshold,
                    max(float(object_scale[axis_index]) * 0.5, 0.0)
                    # Franka gripper observations are reported as a single-finger
                    # displacement, so half the contacted object width is the
                    # physical clearance point.
                    + float(attach_spec.get('release_gripper_object_margin', 0.0)),
                )
        physical_contact_ready = bool(strict_contact.get('physical_contact_ready'))
        release_contact_ready = physical_contact_ready
        if bool(attach_spec.get('allow_caging_contact_for_physical_grasp', False)):
            release_contact_ready = bool(
                release_contact_ready
                or (contact_metrics.get('contact_ready') and contact_metrics.get('caging_axis') in {'x', 'y'})
            )
        if bool(attach_spec.get('release_require_contact_clear', False)) and release_contact_ready:
            return False
        if gripper_opening is not None and float(gripper_opening) >= release_opening_threshold:
            return True

        return not release_contact_ready

    def _get_object_scale(self, object_name: str) -> np.ndarray:
        metadata = self._object_metadata_map.get(object_name, {})
        return np.asarray(metadata.get('scale', [1.0, 1.0, 1.0]), dtype=float)

    def _contact_box_scale(self, object_name: str, attach_spec: dict | None = None) -> np.ndarray:
        attach_spec = attach_spec or {}
        contact_box_scale = attach_spec.get('contact_box_scale')
        if contact_box_scale is not None:
            return np.asarray(contact_box_scale, dtype=float)
        contact_box_half_extents = attach_spec.get('contact_box_half_extents')
        if contact_box_half_extents is not None:
            return np.asarray(contact_box_half_extents, dtype=float) * 2.0
        return self._get_object_scale(object_name)

    def _contact_box_pose(self, object_name: str, attach_spec: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        attach_spec = attach_spec or {}
        object_position, object_orientation = self._resolve_object(object_name).get_pose()
        object_position = np.asarray(object_position, dtype=float)
        object_orientation = np.asarray(object_orientation, dtype=float)
        contact_box_offset = attach_spec.get('contact_box_offset')
        if contact_box_offset is not None:
            object_position = object_position + quat_rotate(
                object_orientation,
                np.asarray(contact_box_offset, dtype=float),
            )
        return object_position, object_orientation

    def _is_slender_attach_object(self, object_name: str, attach_spec: dict | None = None) -> bool:
        attach_spec = attach_spec or {}
        if attach_spec.get('slender_object') is not None:
            return bool(attach_spec['slender_object'])
        scale = self._get_object_scale(object_name)
        if scale.size == 0:
            return False
        lateral_dims = scale[:2] if scale.size >= 2 else scale
        lateral_threshold = float(attach_spec.get('slender_lateral_threshold', 0.04))
        return float(np.max(lateral_dims)) <= lateral_threshold

    def _sampled_object_position(self, object_name: str):
        metadata = self._object_metadata_map.get(object_name, {})
        sampled_position = metadata.get('sampled_position')
        if sampled_position is None:
            return None
        return np.asarray(sampled_position, dtype=float)

    def _attach_proximity_metrics(self, object_name: str, robot_name: str, *, target_position=None) -> dict:
        object_position, _ = self._resolve_object(object_name).get_pose()
        robot_position = self._get_robot_attach_reference_position(robot_name)
        object_position = np.asarray(object_position, dtype=float)
        delta = robot_position - object_position
        scale = self._get_object_scale(object_name)
        half_extents = np.maximum(scale * 0.5, np.array([0.01, 0.01, 0.01], dtype=float))
        if target_position is not None:
            desired_delta = np.asarray(target_position, dtype=float) - object_position
            delta_error = delta - desired_delta
            center_distance = float(np.linalg.norm(delta_error))
            lateral_distance = float(np.linalg.norm(delta_error[:2]))
            vertical_offset = float(abs(delta_error[2]))
            distance_limit = float(self._ATTACH_DISTANCE_MARGIN + 0.01)
            lateral_limit = float(self._ATTACH_LATERAL_MARGIN + 0.01)
            vertical_limit = float(self._ATTACH_VERTICAL_MARGIN + 0.01)
        else:
            center_distance = float(np.linalg.norm(delta))
            lateral_distance = float(np.linalg.norm(delta[:2]))
            vertical_offset = float(abs(delta[2]))
            distance_limit = float(np.linalg.norm(half_extents) + self._ATTACH_DISTANCE_MARGIN)
            lateral_limit = float(np.linalg.norm(half_extents[:2]) + self._ATTACH_LATERAL_MARGIN)
            vertical_limit = float(half_extents[2] + self._ATTACH_VERTICAL_MARGIN)
        return {
            'center_distance': center_distance,
            'lateral_distance': lateral_distance,
            'vertical_offset': vertical_offset,
            'distance_limit': distance_limit,
            'lateral_limit': lateral_limit,
            'vertical_limit': vertical_limit,
            'within_proximity': (
                center_distance <= distance_limit
                and lateral_distance <= lateral_limit
                and vertical_offset <= vertical_limit
            ),
        }

    def _zero_object_velocity(self, object_name: str, *, rigid_body=None):
        self._trace_beam_state_write('zero_object_velocity', object_name)
        attach_state = self._attachments.get(object_name) or {}
        # Kinematic bodies reject setLinearVelocity (v70: 46k PhysX errors) and
        # the failed write leaves the rendered mesh behind the USD pose.
        if self._is_static_environment_object(object_name) or attach_state.get('kinematic_peel_carry'):
            return
        if rigid_body is None:
            rigid_body = self._resolve_object(object_name)
        zero_velocity = np.zeros(3, dtype=float)
        try:
            rigid_body.set_linear_velocity(zero_velocity)
        except Exception:
            pass

        try:
            rigid_body.unwrap().set_angular_velocity(zero_velocity)
        except Exception:
            try:
                rigid_body.set_angular_velocity(zero_velocity)
            except Exception:
                pass

    def _set_object_pose(self, object_name: str, position, orientation):
        self._trace_beam_state_write('set_object_pose', object_name, {'position': position, 'orientation': orientation})
        rigid_body = self._resolve_object(object_name)
        position = np.asarray(position, dtype=float)
        orientation = np.asarray(orientation, dtype=float)
        self._zero_object_velocity(object_name, rigid_body=rigid_body)
        posed = False
        for method_name in ('set_world_pose', 'set_pose'):
            method = getattr(rigid_body, method_name, None)
            if method is None:
                continue
            try:
                method(position, orientation)
                posed = True
                break
            except TypeError:
                try:
                    method(position=position, orientation=orientation)
                    posed = True
                    break
                except Exception:
                    continue
            except Exception:
                continue
        if not posed:
            try:
                rigid_body.set_pose(position, orientation)
            except Exception:
                pass
        inner = getattr(rigid_body, 'unwrap', lambda: None)()
        if inner is not None:
            for method_name in ('set_world_pose', 'set_pose'):
                method = getattr(inner, method_name, None)
                if method is None:
                    continue
                try:
                    method(position, orientation)
                    break
                except Exception:
                    continue
        self._zero_object_velocity(object_name, rigid_body=rigid_body)

    def _trace_beam_state_write(self, event, object_name, arguments=None):
        if os.environ.get('BEAM_PHYSICS_DIAGNOSTICS') == '1':
            from toolkits.factory_dual_franka_assembly.beam_physics_diagnostics import (
                record_state_write,
            )

            record_state_write(self, event, object_name=object_name, arguments=arguments)

    def _object_state_sanity_config_float(self, field_name: str) -> float | None:
        value = getattr(self.cfg, field_name, None)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _object_state_sanity_config_int(self, field_name: str, default: int) -> int:
        value = getattr(self.cfg, field_name, default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return int(default)

    def _object_state_sanity_record(self, object_name: str, violation: str, **detail) -> dict:
        return {
            'object': object_name,
            'violation': violation,
            'phase': self.phase,
            'phase_index': int(self.phase_index),
            'step_counter': int(self.step_counter),
            'phase_step_counter': int(self.phase_step_counter),
            **detail,
        }

    def _object_state_reference_positions(self, object_name: str) -> list[np.ndarray]:
        reference_positions: list[np.ndarray] = []
        metadata = self._object_metadata_map.get(object_name, {})
        for key in ('sampled_position', 'position'):
            if key not in metadata:
                continue
            try:
                reference_position = np.asarray(metadata[key], dtype=float).reshape(-1)
            except Exception:
                continue
            if reference_position.size == 3 and np.all(np.isfinite(reference_position)):
                reference_positions.append(reference_position)
                break

        for target_pose in self.target_poses.values():
            try:
                target_position = np.asarray(target_pose['position'], dtype=float).reshape(-1)
            except Exception:
                continue
            if target_position.size == 3 and np.all(np.isfinite(target_position)):
                reference_positions.append(target_position)
        return reference_positions

    def _pose_state_sanity_violation(
        self,
        object_name: str,
        position,
        orientation,
        *,
        include_reference_bounds: bool = True,
    ) -> dict | None:
        try:
            position_array = np.asarray(position, dtype=float).reshape(-1)
            orientation_array = np.asarray(orientation, dtype=float).reshape(-1)
        except Exception as exc:
            return self._object_state_sanity_record(
                object_name,
                'pose-unreadable',
                error=str(exc),
            )

        if position_array.size != 3:
            return self._object_state_sanity_record(
                object_name,
                'invalid-position-shape',
                position=np.asarray(position_array).tolist(),
            )
        if orientation_array.size != 4:
            return self._object_state_sanity_record(
                object_name,
                'invalid-orientation-shape',
                orientation=np.asarray(orientation_array).tolist(),
            )
        if not np.all(np.isfinite(position_array)):
            return self._object_state_sanity_record(
                object_name,
                'nonfinite-position',
                position=position_array.tolist(),
            )
        if not np.all(np.isfinite(orientation_array)):
            return self._object_state_sanity_record(
                object_name,
                'nonfinite-orientation',
                orientation=orientation_array.tolist(),
            )

        orientation_norm = float(np.linalg.norm(orientation_array))
        if not np.isfinite(orientation_norm) or orientation_norm <= 1e-8 or orientation_norm > 10.0:
            return self._object_state_sanity_record(
                object_name,
                'invalid-orientation-norm',
                orientation=orientation_array.tolist(),
                orientation_norm=orientation_norm,
            )

        position_norm = float(np.linalg.norm(position_array))
        max_position_norm = self._object_state_sanity_config_float('object_state_sanity_max_position_norm')
        if max_position_norm is not None and position_norm > max_position_norm:
            return self._object_state_sanity_record(
                object_name,
                'position-norm-exceeded',
                position=position_array.tolist(),
                position_norm=position_norm,
                max_position_norm=float(max_position_norm),
            )

        max_reference_distance = self._object_state_sanity_config_float('object_state_sanity_max_reference_distance')
        if include_reference_bounds and max_reference_distance is not None:
            reference_positions = self._object_state_reference_positions(object_name)
            if reference_positions:
                reference_distances = [
                    float(np.linalg.norm(position_array - reference_position))
                    for reference_position in reference_positions
                ]
                min_reference_distance = min(reference_distances)
                if min_reference_distance > float(max_reference_distance):
                    return self._object_state_sanity_record(
                        object_name,
                        'reference-distance-exceeded',
                        position=position_array.tolist(),
                        min_reference_distance=min_reference_distance,
                        max_reference_distance=float(max_reference_distance),
                    )
        return None

    def _object_state_sanity_violation(self, object_name: str) -> dict | None:
        try:
            position, orientation = self._resolve_object(object_name).get_pose()
        except Exception as exc:
            return self._object_state_sanity_record(
                object_name,
                'pose-read-failed',
                error=str(exc),
            )

        pose_violation = self._pose_state_sanity_violation(object_name, position, orientation)
        if pose_violation is not None:
            return pose_violation

        max_linear_speed = self._object_state_sanity_config_float('object_state_sanity_max_linear_speed')
        max_angular_speed = self._object_state_sanity_config_float('object_state_sanity_max_angular_speed')
        velocity_metrics = self._object_velocity_metrics(
            object_name,
            linear_threshold=0.0 if max_linear_speed is None else float(max_linear_speed),
            angular_threshold=0.0 if max_angular_speed is None else float(max_angular_speed),
        )
        if not velocity_metrics.get('valid'):
            return None

        for velocity_key, violation_name in (
            ('linear_velocity', 'nonfinite-linear-velocity'),
            ('angular_velocity', 'nonfinite-angular-velocity'),
        ):
            velocity = velocity_metrics.get(velocity_key)
            if velocity is None:
                continue
            velocity_array = np.asarray(velocity, dtype=float).reshape(-1)
            if velocity_array.size != 3 or not np.all(np.isfinite(velocity_array)):
                return self._object_state_sanity_record(
                    object_name,
                    violation_name,
                    position=np.asarray(position, dtype=float).reshape(-1).tolist(),
                    velocity=velocity_array.tolist(),
                    velocity_metrics=velocity_metrics,
                )

        linear_speed = velocity_metrics.get('linear_speed')
        if linear_speed is not None:
            linear_speed = float(linear_speed)
            if not np.isfinite(linear_speed):
                return self._object_state_sanity_record(
                    object_name,
                    'nonfinite-linear-speed',
                    position=np.asarray(position, dtype=float).reshape(-1).tolist(),
                    velocity_metrics=velocity_metrics,
                )
            if max_linear_speed is not None and linear_speed > float(max_linear_speed):
                return self._object_state_sanity_record(
                    object_name,
                    'linear-speed-exceeded',
                    position=np.asarray(position, dtype=float).reshape(-1).tolist(),
                    linear_speed=linear_speed,
                    max_linear_speed=float(max_linear_speed),
                    velocity_metrics=velocity_metrics,
                )

        angular_speed = velocity_metrics.get('angular_speed')
        if angular_speed is not None:
            angular_speed = float(angular_speed)
            if not np.isfinite(angular_speed):
                return self._object_state_sanity_record(
                    object_name,
                    'nonfinite-angular-speed',
                    position=np.asarray(position, dtype=float).reshape(-1).tolist(),
                    velocity_metrics=velocity_metrics,
                )
            if max_angular_speed is not None and angular_speed > float(max_angular_speed):
                return self._object_state_sanity_record(
                    object_name,
                    'angular-speed-exceeded',
                    position=np.asarray(position, dtype=float).reshape(-1).tolist(),
                    angular_speed=angular_speed,
                    max_angular_speed=float(max_angular_speed),
                    velocity_metrics=velocity_metrics,
                )
        return None

    def _pose_within_object_state_sanity_bounds(self, object_name: str, position, orientation) -> bool:
        return self._pose_state_sanity_violation(object_name, position, orientation) is None

    def _object_state_sanity_recovery_pose(
        self,
        object_name: str,
        violation: dict,
    ) -> tuple[np.ndarray, np.ndarray, str] | None:
        try:
            current_position, current_orientation = self._resolve_object(object_name).get_pose()
        except Exception:
            current_position = None
            current_orientation = None

        if (
            violation.get('violation') in {'linear-speed-exceeded', 'angular-speed-exceeded'}
            and current_position is not None
            and current_orientation is not None
            and self._pose_within_object_state_sanity_bounds(object_name, current_position, current_orientation)
        ):
            return (
                np.asarray(current_position, dtype=float),
                np.asarray(current_orientation, dtype=float),
                'current-pose-zero-velocity',
            )

        history = self._object_pose_history.get(object_name)
        if history:
            for sample_step, sample_position, sample_orientation in reversed(history):
                if int(sample_step) == int(self.step_counter):
                    continue
                if self._pose_within_object_state_sanity_bounds(object_name, sample_position, sample_orientation):
                    return (
                        np.asarray(sample_position, dtype=float),
                        np.asarray(sample_orientation, dtype=float),
                        'recent-valid-pose',
                    )

        metadata = self._object_metadata_map.get(object_name, {})
        sampled_position = metadata.get('sampled_position')
        sampled_orientation = metadata.get('sampled_orientation')
        if sampled_position is not None:
            if sampled_orientation is None:
                sampled_orientation = [1.0, 0.0, 0.0, 0.0]
            if self._pose_within_object_state_sanity_bounds(object_name, sampled_position, sampled_orientation):
                return (
                    np.asarray(sampled_position, dtype=float),
                    np.asarray(sampled_orientation, dtype=float),
                    'sampled-initial-pose',
                )
        return None

    def _try_recover_object_state_sanity(self, object_name: str, violation: dict) -> bool:
        action = str(getattr(self.cfg, 'object_state_sanity_action', 'fail')).lower()
        if action not in {'recover', 'recovery', 'stabilize', 'stabilise', 'reset'}:
            return False
        if object_name in self._attachments:
            return False

        max_attempts = max(
            0,
            self._object_state_sanity_config_int('object_state_sanity_recovery_attempts', 3),
        )
        attempts = int(self._object_state_sanity_recovery_attempts.get(object_name, 0))
        if attempts >= max_attempts:
            return False

        recovery_pose = self._object_state_sanity_recovery_pose(object_name, violation)
        if recovery_pose is None:
            return False

        recovery_position, recovery_orientation, recovery_source = recovery_pose
        self._set_object_pose(object_name, recovery_position, recovery_orientation)
        history = self._object_pose_history.setdefault(object_name, deque(maxlen=24))
        recovery_sample = (
            int(self.step_counter),
            np.asarray(recovery_position, dtype=float).copy(),
            np.asarray(recovery_orientation, dtype=float).copy(),
        )
        if history and history[-1][0] == int(self.step_counter):
            history[-1] = recovery_sample
        else:
            history.append(recovery_sample)
        self._object_state_sanity_recovery_attempts[object_name] = attempts + 1
        recovery_record = {
            **copy.deepcopy(violation),
            'event': 'object-state-sanity-recovery',
            'action': action,
            'recovery_pose_source': recovery_source,
            'recovery_position': recovery_position.tolist(),
            'recovery_orientation': recovery_orientation.tolist(),
            'attempt': attempts + 1,
            'max_attempts': max_attempts,
        }
        self._recovery_history.append(recovery_record)
        self.phase_recovery_count += 1
        self.phase_transition_history.append(
            self._transition_details(
                reason='object-state-sanity-recovery',
                transition_type='recovery',
                from_phase=self.phase,
                to_phase=self.phase,
                from_phase_index=self.phase_index,
                to_phase_index=self.phase_index,
                status=self.phase_status,
                detail=recovery_record,
            )
        )
        return True

    def _fail_object_state_sanity(self, object_name: str, violation: dict):
        failure_record = {
            **copy.deepcopy(violation),
            'event': 'object-state-sanity-failure',
            'action': 'fail',
        }
        self._set_terminal_state(
            'failed',
            reason=f'object-state-invalid:{object_name}',
            status='failed',
            transition_type='failure',
            detail=failure_record,
        )

    def _check_object_state_sanity(self) -> bool:
        if not bool(getattr(self.cfg, 'object_state_sanity_enabled', True)):
            return True

        tracked_object_names = tuple(self.cfg.tracked_object_names) or tuple(self.objects.keys())
        for object_name in tracked_object_names:
            if object_name not in self.objects:
                continue
            if self._is_static_environment_object(object_name):
                continue
            attach_state = self._attachments.get(object_name) or {}
            # Kinematic carry teleports create bogus PhysX speeds (v56 place 125 m/s
            # with 2 mm pose drift). Do not fail the episode on that spike.
            if attach_state.get('kinematic_peel_carry'):
                continue
            violation = self._object_state_sanity_violation(object_name)
            if violation is None:
                continue
            if self._try_recover_object_state_sanity(object_name, violation):
                continue
            self._fail_object_state_sanity(object_name, violation)
            return False
        return True

    def _current_gripper_command(self, phase_spec: dict, robot_name: str) -> str | None:
        gripper_command = phase_spec.get('gripper_commands', {}).get(robot_name)
        if gripper_command is None:
            return None
        return str(gripper_command).lower()

    def _default_robot_orientation_tolerance(
        self, phase_spec: dict, robot_name: str, robot_target_spec
    ) -> float | None:
        try:
            target_name, _, target_orientation, _ = self._resolve_target_pose_spec(robot_target_spec)
        except Exception:
            return None
        if target_orientation is None:
            return None
        descriptor = f"{phase_spec.get('name', '')} {target_name or ''}".lower()
        if 'wait' in descriptor or 'retreat' in descriptor or 'hover' in descriptor:
            return None
        if 'insert' in descriptor or 'preinsert' in descriptor:
            return 0.30
        if 'pick' in descriptor or 'grasp' in descriptor:
            return 0.40
        return None

    def _resolve_phase_robot_target(
        self,
        phase_spec: dict,
        robot_name: str,
        *,
        default_tolerance: float,
        default_orientation_tolerance: float | None = None,
    ):
        robot_target_spec = phase_spec.get('robot_targets', {}).get(robot_name)
        if robot_target_spec is None:
            return None
        robot_target_spec = self._coerce_phase_target_spec(phase_spec, robot_name, robot_target_spec)
        if default_orientation_tolerance is None:
            default_orientation_tolerance = self._default_robot_orientation_tolerance(
                phase_spec,
                robot_name,
                robot_target_spec,
            )
        return self._resolve_phase_target_pose(
            robot_name=robot_name,
            robot_target_spec=robot_target_spec,
            default_position_tolerance=default_tolerance,
            default_orientation_tolerance=default_orientation_tolerance,
        )

    def _resolve_attach_target_info(self, phase_spec: dict, attach_spec: dict):
        robot_name = attach_spec['robot']
        target_like = attach_spec.get('target') or phase_spec.get('robot_targets', {}).get(robot_name)
        if target_like is not None:
            target_like = self._coerce_phase_target_spec(phase_spec, robot_name, target_like)
            return self._resolve_phase_target_pose(
                robot_name=robot_name,
                robot_target_spec=target_like,
                default_position_tolerance=float(
                    attach_spec.get('position_tolerance', attach_spec.get('tolerance', self._ATTACH_POSITION_TOLERANCE))
                ),
                default_orientation_tolerance=attach_spec.get('orientation_tolerance')
                if attach_spec.get('orientation_tolerance') is not None
                else self._default_robot_orientation_tolerance(phase_spec, robot_name, target_like),
            )
        elif phase_spec.get('robot_targets', {}).get(robot_name) is not None:
            return self._resolve_phase_robot_target(
                phase_spec=phase_spec,
                robot_name=robot_name,
                default_tolerance=float(
                    attach_spec.get('position_tolerance', attach_spec.get('tolerance', self._ATTACH_POSITION_TOLERANCE))
                ),
                default_orientation_tolerance=attach_spec.get('orientation_tolerance'),
            )
        return None

    def _attachment_relative_pose_from_source(
        self,
        *,
        object_name: str,
        robot_name: str,
        attach_spec: dict,
    ):
        source = attach_spec.get('attachment_relative_pose_source')
        if source is None:
            return None
        source = str(source).strip().lower()
        if source in {'official_fabrica_pickup', 'fabrica_official_pickup'}:
            try:
                from toolkits.factory_dual_franka_assembly.fabrica_online_planner_adapter import (
                    official_fabrica_attachment_relative_pose,
                )

                return official_fabrica_attachment_relative_pose(self, robot_name, object_name)
            except Exception:
                return None
        if source in {'current', 'runtime', 'observed'}:
            return self._current_relative_pose(object_name, robot_name)
        return None

    def _attach_object(  # noqa: C901
        self, object_name: str, robot_name: str, *, phase_spec: dict | None = None, attach_spec: dict | None = None
    ):
        rigid_body = self._resolve_object(object_name)
        object_pose = rigid_body.get_pose()
        robot_pose = self._get_robot_task_pose(robot_name)
        object_position = np.asarray(object_pose[0], dtype=float)
        object_orientation = np.asarray(object_pose[1], dtype=float)
        desired_object_position = object_position
        desired_object_orientation = object_orientation
        attach_spec = attach_spec or {}
        point_reference = attach_spec.get('hold_position_slip_reference') == 'grasp_point'
        if point_reference:
            existing = self._attachment_for(object_name, robot_name)
            if existing is not None:
                # Repeated registration is not a new grasp. Never refresh a
                # missing/old anchor to make a slipping hold valid again.
                return
        continuous_grasp = bool(attach_spec.get('continuous_physics')) and self._attachment_mode(attach_spec) in {
            'pure_physical_grasp',
            'contact_pure_physical_grasp',
        }

        # A continuous friction grasp records observed state only. Even writing
        # the same pose resets velocities and can rebuild the contact manifold.
        snap_local_offset = None if continuous_grasp else attach_spec.get('snap_object_local_offset_on_attach')
        snap_world_offset = None if continuous_grasp else attach_spec.get('snap_object_world_offset_on_attach')
        if snap_local_offset is not None:
            snap_offset = np.asarray(snap_local_offset, dtype=float)
            if snap_offset.shape == (3,) and np.all(np.isfinite(snap_offset)):
                desired_object_position = desired_object_position + quat_rotate(
                    desired_object_orientation,
                    snap_offset,
                )
        if snap_world_offset is not None:
            snap_offset = np.asarray(snap_world_offset, dtype=float)
            if snap_offset.shape == (3,) and np.all(np.isfinite(snap_offset)):
                desired_object_position = desired_object_position + snap_offset
        if snap_local_offset is not None or snap_world_offset is not None:
            self._set_object_pose(object_name, desired_object_position, desired_object_orientation)

        relative_position, relative_orientation = relative_pose(
            base_position=robot_pose[0],
            base_orientation=robot_pose[1],
            world_position=desired_object_position,
            world_orientation=desired_object_orientation,
        )
        local_position_override = attach_spec.get(
            'attachment_local_position',
            attach_spec.get('attach_local_position', attach_spec.get('local_position')),
        )
        local_orientation_override = attach_spec.get(
            'attachment_local_orientation',
            attach_spec.get('attach_local_orientation', attach_spec.get('local_orientation')),
        )
        source_relative_pose = None
        if not continuous_grasp and local_position_override is None and local_orientation_override is None:
            source_relative_pose = self._attachment_relative_pose_from_source(
                object_name=object_name,
                robot_name=robot_name,
                attach_spec=attach_spec,
            )
        if source_relative_pose is not None:
            source_position, source_orientation = source_relative_pose
            local_position_override = np.asarray(source_position, dtype=float)
            local_orientation_override = normalize_quat(np.asarray(source_orientation, dtype=float))
        if not continuous_grasp and (local_position_override is not None or local_orientation_override is not None):
            if local_position_override is not None:
                relative_position = np.asarray(local_position_override, dtype=float)
            if local_orientation_override is not None:
                relative_orientation = normalize_quat(np.asarray(local_orientation_override, dtype=float))
            desired_object_position, desired_object_orientation = compose_pose(
                base_position=robot_pose[0],
                base_orientation=robot_pose[1],
                local_position=relative_position,
                local_orientation=relative_orientation,
            )
            self._set_object_pose(object_name, desired_object_position, desired_object_orientation)
        contact_metrics = self._gripper_contact_metrics(object_name, robot_name, attach_spec=attach_spec)
        attach_mode = self._attachment_mode(attach_spec)
        uses_joint_attachment = attach_mode in self._JOINT_ATTACHMENT_MODES
        requested_joint_attachment = uses_joint_attachment
        joint_contact_ready = bool(contact_metrics.get('contact_ready'))
        if bool(attach_spec.get('require_force_contact', attach_spec.get('require_contact_report', False))):
            joint_contact_ready = bool(
                self._strict_physical_grasp_contact(
                    object_name,
                    contact_metrics,
                    attach_spec=attach_spec,
                ).get('physical_contact_ready')
            )
        force_symbolic_attachment = bool(attach_spec.get('force_symbolic_attachment', False))
        allow_noncontact_joint_attachment = bool(
            attach_spec.get(
                'allow_noncontact_joint_attachment',
                attach_spec.get('allow_noncontact_fixed_joint', False),
            )
        )
        if uses_joint_attachment and (
            force_symbolic_attachment or (not joint_contact_ready and not allow_noncontact_joint_attachment)
        ):
            # A fixed joint created from an off-gripper pose behaves like a hard
            # constraint pulling the object through space.  Use the existing
            # kinematic attachment path for non-contact fallbacks; recipes that
            # truly need a magnetic fixed joint can opt in explicitly.
            uses_joint_attachment = False
        if attach_mode in {'physical_hold', 'physical', 'contact_hold', 'physical_grasp', 'contact_physical_grasp'}:
            self._attachments[object_name] = {
                'robot_name': robot_name,
                'position': relative_position.tolist(),
                'orientation': relative_orientation.tolist(),
                'mode': 'physical_hold',
                'joint_path': None,
                'contact_metrics': copy.deepcopy(contact_metrics),
                'collision_disabled': False,
                'attach_spec': copy.deepcopy(attach_spec),
                'phase': None if phase_spec is None else phase_spec.get('name'),
                'attach_step': int(self.step_counter),
            }
            locked_collision_state = self._locked_collision_states.pop(object_name, None)
            if locked_collision_state is not None:
                self._set_object_collision(object_name, bool(locked_collision_state))
            self._locked_targets.pop(object_name, None)
            self._frozen_lock_poses.pop(object_name, None)
            return
        if attach_mode in {'pure_physical_grasp', 'contact_pure_physical_grasp'}:
            hold_reference = None
            if point_reference:
                if not continuous_grasp:
                    raise ValueError('grasp_point slip reference requires a continuous pure physical grasp.')
                try:
                    if not joint_contact_ready:
                        raise ValueError('Strict physical contact is not ready.')
                    hold_reference = capture_grasp_reference(
                        object_position=object_position,
                        object_orientation=object_orientation,
                        tcp_position=robot_pose[0],
                        tcp_orientation=robot_pose[1],
                        contact_metrics=contact_metrics,
                        target_prim_path=str(rigid_body.unwrap().prim_path),
                        step=int(self.step_counter),
                    )
                except ValueError as exc:
                    self._maybe_write_attach_debug(
                        {
                            'step_counter': int(self.step_counter),
                            'object': object_name,
                            'robot': robot_name,
                            'blocked_by': 'grasp_reference_unavailable',
                            'detail': str(exc),
                        }
                    )
                    return
            new_state = {
                'robot_name': robot_name,
                'position': relative_position.tolist(),
                'orientation': relative_orientation.tolist(),
                'mode': 'pure_physical_grasp',
                'joint_path': None,
                'contact_metrics': copy.deepcopy(contact_metrics),
                'collision_disabled': False,
                'attach_spec': copy.deepcopy(attach_spec),
                'phase': None if phase_spec is None else phase_spec.get('name'),
                'attach_step': int(self.step_counter),
                # World pose at attach — object_lifted must not use spawn z
                # (settled parts sit below authored nests; v39–v42 peel timed out).
                'attach_world_position': np.asarray(desired_object_position, dtype=float).tolist(),
                'attach_world_orientation': np.asarray(desired_object_orientation, dtype=float).tolist(),
            }
            if hold_reference is not None:
                new_state['hold_grasp_reference'] = hold_reference
            if attach_spec.get('allow_shared_physical_grasp'):
                self._store_physical_grasp(object_name, new_state)
            else:
                self._attachments[object_name] = new_state
            # Friction grasps must not restore a fixture's collision-off state —
            # that drops the free part through the thin table (beam v25/v26).
            force_enable_collision = bool(attach_spec.get('force_enable_collision_on_attach', False))
            if force_enable_collision:
                if not continuous_grasp:
                    self._set_object_collision(object_name, True)
                self._locked_collision_states[object_name] = True
            else:
                locked_collision_state = self._locked_collision_states.pop(object_name, None)
                if locked_collision_state is not None and not continuous_grasp:
                    self._set_object_collision(object_name, bool(locked_collision_state))
            # Keep fixture pin until an explicit unlock (e.g. lift handoff).
            # Releasing the lock at attach leaves the part free before the
            # fingers have a stable friction hold.
            if bool(attach_spec.get('release_lock_on_attach', True)):
                self._locked_targets.pop(object_name, None)
                self._frozen_lock_poses.pop(object_name, None)
            if not attach_spec.get('continuous_physics'):
                self._filter_robot_gripper_from_other_parts(
                    str(robot_name),
                    exclude_object=object_name,
                    enabled=True,
                )
            return
        collision_disabled = bool(attach_spec.get('disable_collision_on_attach', requested_joint_attachment))
        if collision_disabled:
            self._set_object_collision(object_name, False)
        filtered_gripper_collision_paths = []
        if uses_joint_attachment and bool(attach_spec.get('filter_gripper_collisions_on_attach', True)):
            filtered_gripper_collision_paths = list(
                getattr(self, '_preconfigured_attachment_collision_filters', {}).get(
                    (str(object_name), str(robot_name)),
                    [],
                )
            )
        if (
            uses_joint_attachment
            and not collision_disabled
            and bool(attach_spec.get('filter_gripper_collisions_on_attach', True))
            and not filtered_gripper_collision_paths
        ):
            filtered_gripper_collision_paths = self._set_attachment_gripper_collision_filter(
                object_name,
                robot_name,
                enabled=True,
            )
        joint_path = None
        if uses_joint_attachment:
            joint_path = self._create_attachment_joint(object_name, robot_name)
            if joint_path is None and collision_disabled:
                self._set_object_collision(object_name, True)
        self._attachments[object_name] = {
            'robot_name': robot_name,
            'position': relative_position.tolist(),
            'orientation': relative_orientation.tolist(),
            'mode': 'fixed_joint' if joint_path is not None else 'symbolic',
            'joint_path': joint_path,
            'contact_metrics': copy.deepcopy(contact_metrics),
            'collision_disabled': collision_disabled,
            'filtered_gripper_collision_paths': filtered_gripper_collision_paths,
            'attach_spec': copy.deepcopy(attach_spec),
            'phase': None if phase_spec is None else phase_spec.get('name'),
            'attach_step': int(self.step_counter),
        }
        locked_collision_state = self._locked_collision_states.pop(object_name, None)
        self._locked_targets.pop(object_name, None)
        self._frozen_lock_poses.pop(object_name, None)
        # Fixture pins store collision=False. Only override that restored state when
        # the attach recipe explicitly asks to enable world collision on pickup.
        if collision_disabled:
            self._set_object_collision(object_name, False)
        elif bool(attach_spec.get('force_enable_collision_on_attach', False)):
            self._set_object_collision(object_name, True)
        elif locked_collision_state is not None:
            self._set_object_collision(object_name, bool(locked_collision_state))
        if collision_disabled and joint_path is None:
            self._set_object_collision(object_name, False)

    def _normalized_attach_spec(self, attach_spec):
        if isinstance(attach_spec, dict):
            return dict(attach_spec)
        if isinstance(attach_spec, str):
            return {'object': attach_spec}
        return None

    @staticmethod
    def _phase_attach_spec_for_robot(phase_spec: dict, robot_name: str) -> dict | None:
        attach_entries = phase_spec.get('attach', [])
        if isinstance(attach_entries, dict):
            attach_entries = [attach_entries]
        for attach_spec in attach_entries:
            if isinstance(attach_spec, dict) and attach_spec.get('robot') == robot_name:
                return dict(attach_spec)
        return None

    def _phase_requires_grasp_orientation_lock(self, phase_spec: dict, robot_name: str, target_like) -> bool:
        if target_like is None:
            return False
        attach_spec = self._phase_attach_spec_for_robot(phase_spec, robot_name)
        attach_mode = self._attachment_mode(attach_spec)
        if attach_mode not in self._PHYSICAL_GRASP_ATTACHMENT_MODES:
            return False
        if attach_spec is not None and bool(attach_spec.get('allow_orientation_free_grasp', False)):
            return False
        try:
            _, _, target_orientation, _ = self._resolve_target_pose_spec(target_like)
        except Exception:
            return False
        return target_orientation is not None

    def _coerce_phase_target_spec(self, phase_spec: dict, robot_name: str, target_like):
        if not isinstance(target_like, dict):
            return target_like
        if not self._phase_requires_grasp_orientation_lock(phase_spec, robot_name, target_like):
            return target_like
        target_spec = dict(target_like)
        target_spec.pop('position_only', None)
        target_spec.pop('ignore_orientation', None)
        return target_spec

    @staticmethod
    def _attachment_mode(attach_spec: dict | None) -> str:
        if not isinstance(attach_spec, dict):
            return 'fixed_joint'
        return str(attach_spec.get('attachment_mode', 'fixed_joint')).lower()

    def _current_relative_pose(self, object_name: str, robot_name: str):
        object_pose = self._resolve_object(object_name).get_pose()
        robot_pose = self._get_robot_task_pose(robot_name)
        return relative_pose(
            base_position=robot_pose[0],
            base_orientation=robot_pose[1],
            world_position=object_pose[0],
            world_orientation=object_pose[1],
        )

    def _record_physical_hold_result(self, object_name, attachment_state, reasons, **detail) -> bool:
        """Record the rejection before the attachment is removed, without changing its gate."""
        valid = not reasons
        if (attachment_state.get('attach_spec') or {}).get('continuous_physics'):
            self._beam_hold_sample_index = getattr(self, '_beam_hold_sample_index', 0) + 1
            result = {
                'step': int(self.step_counter),
                'phase': self.phase,
                'object': object_name,
                'robot': attachment_state.get('robot_name'),
                'valid': valid,
                'sample_index': self._beam_hold_sample_index,
                'validation_stage': attachment_state.get('hold_validation_stage', 'unspecified'),
                'reasons': reasons,
                **detail,
            }
            attachment_state['last_hold_validation'] = result
            trace_path = os.environ.get('BEAM_HOLD_TRACE_PATH')
            if trace_path:
                with open(trace_path, 'a', encoding='utf-8') as handle:
                    handle.write(json.dumps(result) + '\n')
        return valid

    def _physical_hold_valid(self, object_name: str, attachment_state: dict, *, validation_stage='unspecified') -> bool:
        attachment_state['hold_validation_stage'] = validation_stage
        robot_name = attachment_state.get('robot_name')
        if robot_name is None:
            return self._record_physical_hold_result(object_name, attachment_state, ['robot_unavailable'])

        attach_spec = attachment_state.get('attach_spec') or {}
        contact_metrics = self._gripper_contact_metrics(object_name, robot_name, attach_spec=attach_spec)
        strict_contact = self._strict_physical_grasp_contact(
            object_name,
            contact_metrics,
            attach_spec=attach_spec,
        )
        attachment_state['current_contact_metrics'] = copy.deepcopy(contact_metrics)
        attachment_state['current_contact_step'] = int(self.step_counter)
        within_grace = self._physical_hold_within_grace(attachment_state, attach_spec)
        gripper_opening = self._get_robot_gripper_opening(robot_name)
        gripper_opening_limit = self._gripper_opening_limit(
            object_name,
            attach_spec,
            contact_metrics=contact_metrics,
            hold_phase=True,
            within_grace=within_grace,
        )
        if gripper_opening is not None and gripper_opening > gripper_opening_limit:
            return self._record_physical_hold_result(
                object_name,
                attachment_state,
                ['gripper_opening'],
                gripper_opening=float(gripper_opening),
                gripper_opening_limit=float(gripper_opening_limit),
            )

        relative_position, relative_orientation = self._current_relative_pose(object_name, robot_name)
        anchor_position = np.asarray(attachment_state.get('position', relative_position), dtype=float)
        anchor_orientation = np.asarray(attachment_state.get('orientation', relative_orientation), dtype=float)
        position_slip = float(np.linalg.norm(np.asarray(relative_position, dtype=float) - anchor_position))
        slip_detail = {'position_slip_reference': 'object_origin', 'object_origin_position_slip': position_slip}
        if attach_spec.get('hold_position_slip_reference') == 'grasp_point':
            try:
                measured = measure_grasp_point_slip(
                    attachment_state.get('hold_grasp_reference'),
                    relative_position=relative_position,
                    relative_orientation=relative_orientation,
                )
            except ValueError as exc:
                return self._record_physical_hold_result(
                    object_name,
                    attachment_state,
                    ['grasp_reference_invalid'],
                    position_slip_reference='grasp_point',
                    reference_error=str(exc),
                )
            # Position/orientation transport anchors remain untouched. The hold
            # check uses its independently frozen reference, never current contact.
            position_slip = measured.pop('position_slip')
            anchor_orientation = np.asarray(measured.pop('orientation_anchor'), dtype=float)
            slip_detail = measured
        _, orientation_slip = pose_error(
            current_position=np.zeros(3, dtype=float),
            current_orientation=np.asarray(relative_orientation, dtype=float),
            target_position=np.zeros(3, dtype=float),
            target_orientation=anchor_orientation,
        )
        max_position_slip = float(attach_spec.get('hold_position_slip_tolerance', self._PHYSICAL_HOLD_POSITION_SLIP))
        max_orientation_slip = float(
            attach_spec.get('hold_orientation_slip_tolerance', self._PHYSICAL_HOLD_ORIENTATION_SLIP)
        )
        if within_grace:
            max_position_slip = max(
                max_position_slip,
                float(attach_spec.get('hold_grace_position_slip_tolerance', max_position_slip * 2.0)),
            )
            max_orientation_slip = max(
                max_orientation_slip,
                float(attach_spec.get('hold_grace_orientation_slip_tolerance', max_orientation_slip * 1.5)),
            )
        contact_ready = bool(strict_contact.get('physical_contact_ready'))
        allow_caging_hold = bool(
            attachment_state.get('mode') == 'pure_physical_grasp'
            and attach_spec.get(
                'allow_caging_hold_for_physical_grasp',
                attach_spec.get('allow_caging_contact_for_physical_grasp', False),
            )
        )
        if not contact_ready and self._jaw_width_contact(str(robot_name), attach_spec):
            contact_ready = True
        if not contact_ready and allow_caging_hold:
            # Broad parts can remain physically carried by the gripper jaws even
            # when the tighter surface-gap probe flickers during the initial lift.
            contact_ready = bool(
                contact_metrics.get('contact_ready') and contact_metrics.get('caging_axis') in {'x', 'y'}
            )
        # Right after fixture unlock the contact probes often flicker for a few
        # frames even though the fingers are still closed around the part.
        # Allow a closed-jaw provisional hold during grace so the handoff can
        # re-establish friction contact without clearing the symbolic grasp.
        if (
            not contact_ready
            and within_grace
            and attachment_state.get('mode') == 'pure_physical_grasp'
            and bool(attach_spec.get('hold_grace_allow_missing_contact', False))
            and gripper_opening is not None
            and float(gripper_opening)
            <= float(attach_spec.get('gripper_closed_threshold', self._GRIPPER_CLOSED_THRESHOLD)) + 0.05
        ):
            contact_ready = True
        reasons = []
        if not position_slip <= max_position_slip:
            reasons.append('position_slip')
        if not (orientation_slip is None or orientation_slip <= max_orientation_slip):
            reasons.append('orientation_slip')
        if not contact_ready:
            reasons.append('contact_missing')
        if reasons and attach_spec.get('continuous_physics'):
            # The ordinary trace is deduplicated per task step. A post-physics
            # failure can occur after that step's valid pre-action sample.
            self._write_physical_contact_trace(
                object_name,
                contact_metrics,
                attach_spec,
                strict_contact,
                force_write=True,
                validation_stage=validation_stage,
            )
        return self._record_physical_hold_result(
            object_name,
            attachment_state,
            reasons,
            position_slip=position_slip,
            max_position_slip=max_position_slip,
            orientation_slip=orientation_slip,
            max_orientation_slip=max_orientation_slip,
            gripper_opening=None if gripper_opening is None else float(gripper_opening),
            gripper_opening_limit=float(gripper_opening_limit),
            contact_ready=contact_ready,
            strict_contact_ready=bool(strict_contact.get('physical_contact_ready')),
            within_grace=within_grace,
            **slip_detail,
            fingers={
                name: {
                    key: contact_metrics.get(name, {}).get(key)
                    for key in ('force', 'force_probe_valid', 'force_contact')
                }
                for name in ('left_finger', 'right_finger')
            },
        )

    def _detach_object(self, object_name: str, detach_spec=None):
        detach_spec = detach_spec if isinstance(detach_spec, dict) else {}
        state = self._attachment_for(object_name, detach_spec.get('robot'))
        if state is None:
            # Release interactions run every tick. Never turn later no-ops
            # into repeated velocity resets after the physical state is gone.
            return
        if state.get('attach_spec', {}).get('allow_shared_physical_grasp'):
            self._remove_physical_grasp(object_name, state['robot_name'])
            return
        continuous_physics = bool(
            ((self._attachments.get(object_name) or {}).get('attach_spec') or {}).get('continuous_physics')
        )
        # Closed-gripper physical set_down must break the carry weld without
        # suddenly restoring finger↔part collision while still overlapped.
        keep_filter = bool(detach_spec.get('keep_gripper_collision_filter', False))
        # World collision must be on before the weld breaks so the next physics
        # step can catch the part on the board/support.
        if not continuous_physics:
            self._set_object_collision(object_name, True)
        self._clear_attachment_state(
            object_name,
            enable_collision=True,
            clear_gripper_collision_filter=not keep_filter,
        )
        if not continuous_physics:
            self._zero_object_velocity(object_name)

    def _rebase_targets_from_object(self, spec: dict) -> None:
        """Shift assembly targets onto the placed object without pinning it."""
        if not isinstance(spec, dict):
            return
        object_name = spec.get('object')
        anchor_name = spec.get('anchor_target') or spec.get('anchor')
        if object_name is None or anchor_name is None or anchor_name not in self.target_poses:
            return
        if object_name in self._rebased_anchors:
            return
        if spec.get('require_released') and object_name in self._attachments:
            return
        current_position, current_orientation = self._resolve_object(object_name).get_pose()
        anchor_target = self.target_poses[anchor_name]
        if not pose_within_tolerance(
            current_position=current_position,
            current_orientation=current_orientation,
            target_position=anchor_target['position'],
            target_orientation=anchor_target['orientation'],
            position_tolerance=float(spec.get('position_tolerance', 0.012)),
            orientation_tolerance=spec.get('orientation_tolerance', 0.12),
        ):
            return
        anchor_target_position = np.asarray(anchor_target['position'], dtype=float).copy()
        anchor_target_orientation = normalize_quat(anchor_target['orientation'])
        target_names = list(dict.fromkeys([*self._as_list(spec.get('targets')), anchor_name]))
        for target_name in target_names:
            if target_name not in self.target_poses:
                raise KeyError(f'Unknown rebase target: {target_name}')
            target_pose = self.target_poses[target_name]
            local_position, local_orientation = relative_pose(
                base_position=anchor_target_position,
                base_orientation=anchor_target_orientation,
                world_position=target_pose['position'],
                world_orientation=target_pose['orientation'],
            )
            world_position, world_orientation = compose_pose(
                base_position=current_position,
                base_orientation=current_orientation,
                local_position=local_position,
                local_orientation=local_orientation,
            )
            world_position = np.asarray(world_position, dtype=float)
            if bool(spec.get('preserve_z', False)):
                world_position[2] = float(np.asarray(target_pose['position'], dtype=float)[2])
            self.target_poses[target_name] = {
                'position': world_position,
                'orientation': normalize_quat(world_orientation),
            }
        self._rebased_anchors.add(object_name)
        attachment_state = self._attachments.get(object_name)
        continuous = bool(((attachment_state or {}).get('attach_spec') or {}).get('continuous_physics'))
        if bool(spec.get('enable_collision', False)):
            if not continuous or not self._object_collision_enabled.get(object_name, False):
                self._set_object_collision(object_name, True)
            self._locked_collision_states[object_name] = True
            if not continuous and attachment_state is not None and bool(spec.get('filter_gripper_collision', False)):
                filtered_paths = self._set_attachment_gripper_collision_filter(
                    object_name,
                    str(attachment_state.get('robot_name', '')),
                    enabled=True,
                )
                attachment_state['filtered_gripper_collision_paths'] = filtered_paths
        self._maybe_write_attach_debug(
            {
                'event': 'rebase_targets',
                'step': int(self.step_counter),
                'object': object_name,
                'continuous_physics': continuous,
                'requested_gripper_filter': bool(spec.get('filter_gripper_collision', False)),
                'object_position': np.asarray(current_position).tolist(),
                'old_anchor_position': anchor_target_position.tolist(),
            }
        )

    def _lock_object(self, object_name: str, target_name: str, *, lock_spec: dict | None = None):
        lock_spec = lock_spec or {}
        if self._locked_targets.get(object_name) == target_name and not bool(lock_spec.get('force_relock', False)):
            return
        if not hasattr(self, '_locked_collision_states'):
            self._locked_collision_states = {}
        # lock_ready stays true after the first lock; avoid re-running teleport /
        # detach / pose writes every physics step.
        if self._locked_targets.get(object_name) == target_name:
            return
        current_position, current_orientation = self._resolve_object(object_name).get_pose()
        rebase_targets = self._as_list(lock_spec.get('rebase_targets'))
        if rebase_targets:
            if target_name not in self.target_poses:
                raise KeyError(f'Unknown lock anchor target: {target_name}')
            anchor_target = self.target_poses[target_name]
            anchor_target_position = np.asarray(anchor_target['position'], dtype=float).copy()
            anchor_target_orientation = normalize_quat(anchor_target['orientation'])
            rebased_names = list(dict.fromkeys([*rebase_targets, target_name]))
            for rebased_name in rebased_names:
                if rebased_name not in self.target_poses:
                    raise KeyError(f'Unknown rebase target: {rebased_name}')
                target_pose = self.target_poses[rebased_name]
                local_position, local_orientation = relative_pose(
                    base_position=anchor_target_position,
                    base_orientation=anchor_target_orientation,
                    world_position=target_pose['position'],
                    world_orientation=target_pose['orientation'],
                )
                world_position, world_orientation = compose_pose(
                    base_position=current_position,
                    base_orientation=current_orientation,
                    local_position=local_position,
                    local_orientation=local_orientation,
                )
                self.target_poses[rebased_name] = {
                    'position': np.asarray(world_position, dtype=float),
                    'orientation': normalize_quat(world_orientation),
                }
        collision_enabled = not bool(lock_spec.get('disable_collision_on_lock', False))
        # Enable world collision before breaking the carry weld so the next
        # physics step can catch the part on the support surface.
        if collision_enabled:
            self._set_object_collision(object_name, True)
        self._clear_attachment_state(object_name, enable_collision=collision_enabled)
        self._zero_object_velocity(object_name)
        self._locked_targets[object_name] = target_name
        pin_pose = bool(lock_spec.get('pin_pose', True))
        self._lock_pin_pose[object_name] = pin_pose
        lock_pose_source = str(lock_spec.get('lock_pose_source', '')).strip().lower()
        freeze_current_pose = bool(lock_spec.get('freeze_current_pose', False)) or lock_pose_source in {
            'current',
            'observed',
            'release',
            'release_pose',
        }
        teleport_once = bool(lock_spec.get('teleport_to_target_once', False))
        if not pin_pose:
            self._frozen_lock_poses.pop(object_name, None)
            if teleport_once and target_name in self.target_poses:
                target_pose = self.target_poses[target_name]
                self._set_object_pose(object_name, target_pose['position'], target_pose['orientation'])
                self._zero_object_velocity(object_name)
        elif freeze_current_pose:
            frozen_pose = {
                'position': np.asarray(current_position, dtype=float).copy(),
                'orientation': normalize_quat(np.asarray(current_orientation, dtype=float)),
            }
            self._frozen_lock_poses[object_name] = frozen_pose
            self._set_object_pose(object_name, frozen_pose['position'], frozen_pose['orientation'])
        else:
            self._frozen_lock_poses.pop(object_name, None)
            target_pose = self.target_poses[target_name]
            self._set_object_pose(object_name, target_pose['position'], target_pose['orientation'])
        self._locked_collision_states[object_name] = collision_enabled
        self._set_object_collision(object_name, collision_enabled)

    def _unlock_object(self, object_name: str):
        self._locked_targets.pop(object_name, None)
        self._frozen_lock_poses.pop(object_name, None)
        self._lock_pin_pose.pop(object_name, None)
        collision_enabled = self._locked_collision_states.pop(object_name, None)
        attachment_state = self._attachments.get(object_name)
        if bool(((attachment_state or {}).get('attach_spec') or {}).get('continuous_physics')):
            # An already dynamic physical grasp has no pin to release. Preserve
            # momentum, the original slip anchor, and the captured drive command.
            if not self._object_collision_enabled.get(object_name, False):
                self._set_object_collision(object_name, True)
            return
        if collision_enabled is not None:
            self._set_object_collision(object_name, True)
        else:
            # Friction handoff: keep world collision on after releasing a pin.
            self._set_object_collision(object_name, True)
        if isinstance(attachment_state, dict) and attachment_state.get('mode') == 'pure_physical_grasp':
            # Re-anchor the slip check to the post-unlock relative pose and
            # restart hold grace so the first free physics steps are not
            # treated as an immediate grasp failure.
            robot_name = attachment_state.get('robot_name')
            if robot_name is not None:
                relative_position, relative_orientation = self._current_relative_pose(
                    object_name,
                    str(robot_name),
                )
                attachment_state['position'] = np.asarray(relative_position, dtype=float).tolist()
                attachment_state['orientation'] = np.asarray(relative_orientation, dtype=float).tolist()
            attachment_state['attach_step'] = int(self.step_counter)
            self._zero_object_velocity(object_name)

    def _maybe_write_attach_debug(self, payload: dict):
        debug_path = os.environ.get('DUAL_FRANKA_ATTACH_DEBUG_PATH')
        if not debug_path:
            return
        try:
            with open(debug_path, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(payload) + '\n')
        except Exception:
            return

    def _strict_contact_target_refinement(
        self,
        *,
        phase_spec: dict,
        attach_spec: dict,
        target_info: dict,
        strict_contact: dict,
    ) -> dict:
        enabled = bool(attach_spec.get('allow_strict_contact_target_refinement', False))
        detail = {
            'enabled': enabled,
            'ready': False,
        }
        if not enabled or not bool(strict_contact.get('physical_contact_ready')):
            return detail

        robot_name = str(attach_spec['robot'])
        local_skill_spec = phase_spec.get('local_skill') or {}
        local_skill_name = local_skill_spec.get('name') if isinstance(local_skill_spec, dict) else None
        if local_skill_name is None:
            detail['reason'] = 'missing_local_skill'
            return detail
        completion = self._local_skill_completions.get(
            (
                self.phase_index,
                self.phase_entry_step,
                robot_name,
                str(local_skill_name),
            )
        )
        if not isinstance(completion, dict):
            detail['reason'] = 'local_skill_incomplete'
            return detail
        contact_detail = completion.get('contact_detail') or {}
        if not bool(contact_detail.get('strict_contact_ready')):
            detail['reason'] = 'local_skill_strict_contact_missing'
            return detail

        recenter_detail = completion.get('recenter') or {}
        try:
            recenter_offset = np.asarray(
                recenter_detail.get('offset_world'),
                dtype=float,
            )
        except (TypeError, ValueError):
            recenter_offset = np.asarray([], dtype=float)
        if recenter_offset.shape != (3,) or not np.all(np.isfinite(recenter_offset)):
            detail['reason'] = 'invalid_refinement_offset'
            return detail
        refinement_distance = float(np.linalg.norm(recenter_offset))
        max_refinement_distance = max(
            float(attach_spec.get('strict_contact_target_refinement_max_distance', 0.0)),
            0.0,
        )
        if refinement_distance <= 1e-12 or refinement_distance > max_refinement_distance:
            detail.update(
                {
                    'reason': 'refinement_distance_out_of_bounds',
                    'refinement_distance': refinement_distance,
                    'max_refinement_distance': max_refinement_distance,
                }
            )
            return detail

        position_error = target_info.get('position_error')
        position_tolerance = target_info.get(
            'position_tolerance',
            attach_spec.get('position_tolerance', attach_spec.get('tolerance')),
        )
        tracking_tolerance = max(
            float(attach_spec.get('strict_contact_target_refinement_tracking_tolerance', 0.0)),
            0.0,
        )
        try:
            allowed_position_error = float(position_tolerance) + refinement_distance + tracking_tolerance
            position_ready = bool(
                position_error is not None
                and np.isfinite(float(position_error))
                and float(position_error) <= allowed_position_error
            )
        except (TypeError, ValueError):
            allowed_position_error = None
            position_ready = False

        orientation_error = target_info.get('orientation_error')
        orientation_tolerance = target_info.get(
            'orientation_tolerance',
            attach_spec.get('orientation_tolerance'),
        )
        orientation_ready = bool(
            orientation_tolerance is None
            or orientation_error is None
            or (np.isfinite(float(orientation_error)) and float(orientation_error) <= float(orientation_tolerance))
        )
        detail.update(
            {
                'ready': bool(position_ready and orientation_ready),
                'refinement_distance': refinement_distance,
                'max_refinement_distance': max_refinement_distance,
                'tracking_tolerance': tracking_tolerance,
                'position_error': position_error,
                'allowed_position_error': allowed_position_error,
                'position_ready': position_ready,
                'orientation_error': orientation_error,
                'orientation_tolerance': orientation_tolerance,
                'orientation_ready': orientation_ready,
            }
        )
        return detail

    def _jaw_width_contact(self, robot_name: str, attach_spec: dict | None) -> bool:
        """True when the driver joint is stopped on the part's pinch thickness.

        v80 closed onto the 1.8 cm beam (joint 0.65 rad) but the surface probe
        never latched, so the lift was never commanded.
        """
        attach_spec = attach_spec or {}
        if not bool(attach_spec.get('allow_jaw_width_contact_for_physical_grasp', False)):
            return False
        thickness = attach_spec.get('jaw_width_thickness_m')
        if thickness is None:
            return False
        gripper_opening = self._get_robot_gripper_opening(robot_name)
        if gripper_opening is None:
            return False
        stroke = float(attach_spec.get('jaw_width_stroke_m', 0.085))
        if stroke <= 0.0:
            return False
        ratio = min(max(float(thickness) / stroke, 0.0), 1.0)
        expected_q = (1.0 - ratio) * 0.8
        tolerance = float(attach_spec.get('jaw_width_joint_tolerance', 0.08))
        return abs(float(gripper_opening) - expected_q) <= tolerance

    def _attach_ready(self, phase_spec: dict, attach_spec: dict) -> bool:  # noqa: C901
        object_name = attach_spec['object']
        robot_name = attach_spec['robot']
        attachment_state = self._attachment_for(object_name, robot_name)
        if attachment_state is not None and attachment_state.get('robot_name') == robot_name:
            return True

        if self._current_gripper_command(phase_spec, robot_name) != 'close':
            return False

        min_attach_steps = max(int(attach_spec.get('min_attach_steps', attach_spec.get('attach_min_steps', 0))), 0)
        if self.phase_step_counter < min_attach_steps:
            self._maybe_write_attach_debug(
                {
                    'step_counter': int(self.step_counter),
                    'phase_step_counter': int(self.phase_step_counter),
                    'phase': phase_spec.get('name'),
                    'object': object_name,
                    'robot': robot_name,
                    'blocked_by': 'min_attach_steps',
                    'min_attach_steps': min_attach_steps,
                }
            )
            return False

        require_local_skill_complete = bool(
            attach_spec.get(
                'require_local_skill_complete_for_attach',
                attach_spec.get('attach_when_local_skill_complete', False),
            )
        )
        if require_local_skill_complete:
            local_skill_spec = phase_spec.get('local_skill') or {}
            local_skill_name = local_skill_spec.get('name') if isinstance(local_skill_spec, dict) else None
            if local_skill_name is None or not self.is_local_skill_complete(robot_name, str(local_skill_name)):
                self._maybe_write_attach_debug(
                    {
                        'step_counter': int(self.step_counter),
                        'phase_step_counter': int(self.phase_step_counter),
                        'phase': phase_spec.get('name'),
                        'object': object_name,
                        'robot': robot_name,
                        'blocked_by': 'local_skill_incomplete',
                        'local_skill': local_skill_name,
                    }
                )
                return False

        target_info = self._resolve_attach_target_info(phase_spec=phase_spec, attach_spec=attach_spec)
        target_configured = target_info is not None
        if target_info is None:
            if not bool(attach_spec.get('require_contact', True)):
                return False
            target_info = {
                'target_reached': False,
                'position_error': None,
                'orientation_error': None,
            }
        debug_payload = {
            'step_counter': int(self.step_counter),
            'phase_step_counter': int(self.phase_step_counter),
            'phase': phase_spec.get('name'),
            'object': object_name,
            'robot': robot_name,
        }
        gripper_opening = self._get_robot_gripper_opening(robot_name)
        debug_payload.update(
            {
                'target_configured': target_configured,
                'target_reached': bool(target_info['target_reached']),
                'position_error': None
                if target_info['position_error'] is None
                else float(target_info['position_error']),
                'orientation_error': None
                if target_info['orientation_error'] is None
                else float(target_info['orientation_error']),
                'gripper_opening': None if gripper_opening is None else float(gripper_opening),
            }
        )
        min_gripper_opening = attach_spec.get('min_gripper_opening')
        if min_gripper_opening is not None:
            debug_payload['min_gripper_opening'] = float(min_gripper_opening)
        if min_gripper_opening is not None and gripper_opening is not None:
            if float(gripper_opening) < float(min_gripper_opening):
                debug_payload['blocked_by'] = 'gripper_too_closed'
                self._maybe_write_attach_debug(debug_payload)
                return False
        proximity_metrics = self._attach_proximity_metrics(object_name=object_name, robot_name=robot_name)
        debug_payload['proximity'] = copy.deepcopy(proximity_metrics)
        support_height_tolerance = attach_spec.get('support_height_tolerance', self._ATTACH_SUPPORT_HEIGHT_MARGIN)
        sampled_object_position = self._sampled_object_position(object_name)
        if support_height_tolerance is not None:
            support_height_tolerance = max(float(support_height_tolerance), 0.0)
            if sampled_object_position is not None:
                object_position, _ = self._resolve_object(object_name).get_pose()
                debug_payload['support_height_delta'] = float(object_position[2] - sampled_object_position[2])
                if float(object_position[2]) > float(sampled_object_position[2]) + support_height_tolerance:
                    debug_payload['blocked_by'] = 'support_height'
                    self._maybe_write_attach_debug(debug_payload)
                    return False
        slender_attach = self._is_slender_attach_object(object_name, attach_spec=attach_spec)
        allow_top_contact_fallback = bool(attach_spec.get('allow_top_contact_fallback', not slender_attach))
        attach_mode = str(attach_spec.get('attachment_mode', 'fixed_joint')).lower()
        uses_physical_grasp = attach_mode in self._PHYSICAL_GRASP_ATTACHMENT_MODES
        default_require_target_reached = slender_attach or attach_mode in {
            'physical_hold',
            'physical',
            'contact_hold',
            'physical_grasp',
            'contact_physical_grasp',
        }
        if uses_physical_grasp:
            default_require_target_reached = bool(attach_spec.get('require_target_reached_for_attach', False))
        require_target_reached = bool(
            attach_spec.get('require_target_reached_for_attach', default_require_target_reached)
        )
        top_contact_ready = False
        max_top_clearance = attach_spec.get('top_clearance', self._ATTACH_TOP_CLEARANCE)
        if max_top_clearance is not None:
            max_top_clearance = max(float(max_top_clearance), 0.0)
            object_position, _ = self._resolve_object(object_name).get_pose()
            robot_position = self._get_robot_attach_reference_position(robot_name)
            object_position = np.asarray(object_position, dtype=float)
            robot_position = np.asarray(robot_position, dtype=float)
            half_height = float(max(self._get_object_scale(object_name)[2] * 0.5, 0.01))
            top_clearance = float(robot_position[2] - (object_position[2] + half_height))
            debug_payload['top_clearance'] = top_clearance
            if top_clearance > max_top_clearance:
                debug_payload['blocked_by'] = 'top_clearance'
                self._maybe_write_attach_debug(debug_payload)
                return False
            top_contact_ready = top_clearance <= min(max_top_clearance, 0.003)
        contact_metrics = self._gripper_contact_metrics(object_name, robot_name, attach_spec=attach_spec)
        strict_contact = self._strict_physical_grasp_contact(
            object_name,
            contact_metrics,
            attach_spec=attach_spec,
        )
        target_refinement = self._strict_contact_target_refinement(
            phase_spec=phase_spec,
            attach_spec=attach_spec,
            target_info=target_info,
            strict_contact=strict_contact,
        )
        debug_payload['contact_metrics'] = copy.deepcopy(contact_metrics)
        debug_payload['strict_contact'] = copy.deepcopy(strict_contact)
        debug_payload['strict_contact_target_refinement'] = copy.deepcopy(target_refinement)
        gripper_opening_limit = self._gripper_opening_limit(
            object_name,
            attach_spec,
            contact_metrics=contact_metrics,
            hold_phase=False,
            within_grace=False,
        )
        gripper_closed_threshold = float(attach_spec.get('gripper_closed_threshold', self._GRIPPER_CLOSED_THRESHOLD))
        debug_payload['gripper_opening_limit'] = gripper_opening_limit
        strict_contact_ready = bool(strict_contact.get('physical_contact_ready'))
        allow_contact_blocked_opening = bool(attach_spec.get('allow_contact_blocked_gripper_opening', True))
        contact_blocked_opening = bool(strict_contact_ready and allow_contact_blocked_opening)
        debug_payload['allow_contact_blocked_gripper_opening'] = allow_contact_blocked_opening
        debug_payload['contact_blocked_gripper_opening'] = contact_blocked_opening
        if gripper_opening is not None and gripper_opening > gripper_opening_limit and not contact_blocked_opening:
            debug_payload['blocked_by'] = 'gripper_open'
            self._maybe_write_attach_debug(debug_payload)
            return False
        contact_ready = bool(contact_metrics['contact_ready'])
        uses_physical_joint = attach_mode in self._JOINT_ATTACHMENT_MODES
        left_finger_metrics = contact_metrics.get('left_finger') or {}
        right_finger_metrics = contact_metrics.get('right_finger') or {}

        def _surface_gap(metric: dict) -> float | None:
            local_contact = metric.get('local_contact') or {}
            best_surface_gap = local_contact.get('best_surface_gap')
            if best_surface_gap is not None:
                return float(best_surface_gap)
            surface_gap = metric.get('surface_gap')
            return None if surface_gap is None else float(surface_gap)

        left_surface_gap = _surface_gap(left_finger_metrics)
        right_surface_gap = _surface_gap(right_finger_metrics)
        strict_surface_gap = float(
            attach_spec.get(
                'physical_attach_surface_gap',
                0.0025 if slender_attach else 0.004,
            )
        )
        strict_dual_finger_contact = self._strict_dual_finger_contact(
            object_name,
            left_finger_metrics,
            right_finger_metrics,
            attach_spec=attach_spec,
        )
        require_physical_contact = bool(attach_spec.get('require_physical_contact', False))
        debug_payload['strict_dual_finger_contact'] = strict_dual_finger_contact
        debug_payload['strict_surface_gap_limit'] = strict_surface_gap
        debug_payload['left_surface_gap'] = left_surface_gap
        debug_payload['right_surface_gap'] = right_surface_gap
        if allow_top_contact_fallback:
            contact_ready = bool(contact_ready or top_contact_ready)
        enclosure_ready = False
        allow_enclosure_fallback = bool(attach_spec.get('allow_enclosure_fallback', not slender_attach))
        if (
            allow_enclosure_fallback
            and not contact_ready
            and not slender_attach
            and gripper_opening is not None
            and target_info['target_reached']
            and proximity_metrics['within_proximity']
        ):
            enclosure_gripper_threshold = float(
                attach_spec.get(
                    'enclosure_gripper_threshold',
                    min(gripper_closed_threshold * 0.35, 0.012),
                )
            )
            if float(gripper_opening) <= enclosure_gripper_threshold:
                object_position, _ = self._resolve_object(object_name).get_pose()
                object_position = np.asarray(object_position, dtype=float)
                lateral_sample_delta = 0.0
                if sampled_object_position is not None:
                    lateral_sample_delta = float(
                        np.linalg.norm(object_position[:2] - np.asarray(sampled_object_position[:2], dtype=float))
                    )
                enclosure_lateral_tolerance = float(
                    attach_spec.get(
                        'enclosure_lateral_tolerance',
                        max(float(np.min(self._get_object_scale(object_name)[:2])) * 0.5, 0.015),
                    )
                )
                enclosure_ready = lateral_sample_delta <= enclosure_lateral_tolerance
        contact_ready = bool(contact_ready or enclosure_ready)
        if uses_physical_grasp:
            if gripper_opening is not None:
                scale = self._contact_box_scale(object_name, attach_spec=attach_spec)
                grasp_axis = self._contact_axis_for_gripper_limit(contact_metrics)
                if grasp_axis in {'x', 'y', 'z'}:
                    axis_index = {'x': 0, 'y': 1, 'z': 2}[grasp_axis]
                else:
                    lateral_dims = scale[:2] if scale.size >= 2 else scale
                    axis_index = int(np.argmin(lateral_dims)) if lateral_dims.size else 0
                half_extent = max(float(scale[axis_index]) * 0.5, 0.0)
                physical_grasp_min_opening = float(
                    attach_spec.get(
                        'physical_grasp_min_opening',
                        max(
                            float(attach_spec.get('physical_grasp_min_opening_ratio', 0.45)) * half_extent,
                            0.008,
                        ),
                    )
                )
                debug_payload['physical_grasp_min_opening'] = physical_grasp_min_opening
                if float(gripper_opening) < physical_grasp_min_opening:
                    debug_payload['blocked_by'] = 'gripper_overclosed'
                    self._maybe_write_attach_debug(debug_payload)
                    return False
            # Generic physical grasp mode is strict by default. Recipes may opt in
            # to caging when the object still has to be carried by PhysX afterward.
            contact_ready = bool(strict_contact['physical_contact_ready'])
            if bool(attach_spec.get('allow_caging_contact_for_physical_grasp', False)):
                contact_ready = bool(contact_ready or contact_metrics.get('contact_ready'))
            if self._jaw_width_contact(robot_name, attach_spec):
                contact_ready = True
                debug_payload['jaw_width_contact'] = True
            enclosure_ready = False
            top_contact_ready = False
        elif uses_physical_joint and (slender_attach or require_physical_contact):
            # Use the same all-sample opposing-finger check as the local close
            # skill. The single "best" point on each finger may lie on
            # different faces even when another sampled pair forms a valid
            # physical pinch.
            contact_ready = bool(strict_contact['physical_contact_ready'])
        debug_payload['enclosure_ready'] = enclosure_ready
        debug_payload['contact_ready'] = contact_ready
        if bool(attach_spec.get('require_contact', True)) and not contact_ready:
            debug_payload['blocked_by'] = 'contact'
            self._maybe_write_attach_debug(debug_payload)
            return False
        effective_target_reached = bool(target_info['target_reached'] or target_refinement.get('ready'))
        debug_payload['effective_target_reached'] = effective_target_reached
        if require_target_reached and not effective_target_reached:
            debug_payload['blocked_by'] = 'target'
            self._maybe_write_attach_debug(debug_payload)
            return False
        attach_ready = bool(proximity_metrics['within_proximity'] and (effective_target_reached or contact_ready))
        debug_payload['attach_ready'] = attach_ready
        if not attach_ready:
            debug_payload['blocked_by'] = 'proximity_or_target'
        self._maybe_write_attach_debug(debug_payload)
        return attach_ready

    def _detach_ready(self, phase_spec: dict, object_name: str, detach_spec=None) -> bool:
        attachment_state = self._attachment_for(
            object_name, detach_spec.get('robot') if isinstance(detach_spec, dict) else None
        )
        if attachment_state is None:
            return True
        robot_name = attachment_state.get('robot_name')
        if robot_name is None:
            return True
        detach_spec = detach_spec if isinstance(detach_spec, dict) else {}
        # Official hold set_down keeps fingers closed for contact while breaking
        # the carry weld so PhysX (SDF) can seat the part. Default still requires
        # an open gripper so ordinary releases do not drop under a closed jaw.
        require_open_gripper = bool(detach_spec.get('require_open_gripper', True))
        if require_open_gripper and self._current_gripper_command(phase_spec, robot_name) != 'open':
            return False
        min_release_steps = int(detach_spec.get('release_min_steps', detach_spec.get('min_steps', 0)))
        if self.phase_step_counter < min_release_steps:
            return False
        release_gripper_opening_threshold = detach_spec.get('release_gripper_opening_threshold')
        if release_gripper_opening_threshold is not None:
            gripper_opening = self._get_robot_gripper_opening(robot_name)
            if gripper_opening is None or float(gripper_opening) < float(release_gripper_opening_threshold):
                return False
        if attachment_state.get('mode') == 'pure_physical_grasp':
            return self._pure_physical_release_ready(object_name, attachment_state)
        if not require_open_gripper:
            # Closed-gripper weld break: no TCP target gate — part must stay by contact/PhysX.
            return True
        target_info = self._resolve_phase_robot_target(
            phase_spec=phase_spec,
            robot_name=robot_name,
            default_tolerance=self._DETACH_POSITION_TOLERANCE,
            default_orientation_tolerance=None,
        )
        if target_info is None:
            return True
        return bool(target_info['target_reached'])

    def _lock_ready(self, phase_spec: dict, lock_spec: dict) -> bool:
        object_name = lock_spec['object']
        target_name = lock_spec.get('target') or lock_spec.get('target_name')
        if target_name is None:
            return False
        if self._locked_targets.get(object_name) == target_name:
            return True

        attachment_state = self._attachments.get(object_name)
        if attachment_state is not None:
            robot_name = attachment_state.get('robot_name')
            allow_detach_on_lock = bool(lock_spec.get('detach_on_lock', False))
            if (
                robot_name is not None
                and not allow_detach_on_lock
                and self._current_gripper_command(phase_spec, robot_name) != 'open'
            ):
                return False

        object_position, object_orientation = self._resolve_object(object_name).get_pose()
        _, target_position, target_orientation, target_spec = self._resolve_target_pose_spec(target_name)
        position_tolerance, orientation_tolerance = self._target_tolerances(
            target_spec=target_spec,
            default_position_tolerance=float(
                lock_spec.get('position_tolerance', lock_spec.get('tolerance', self._LOCK_POSITION_TOLERANCE))
            ),
            default_orientation_tolerance=lock_spec.get('orientation_tolerance'),
        )
        # Target tolerances are the benchmark-wide defaults. A release phase
        # may provide a geometry-derived placement envelope, which must take
        # precedence or an insertion accepted by that same envelope can never
        # be locked on the following step.
        if 'position_tolerance' in lock_spec or 'tolerance' in lock_spec:
            position_tolerance = float(lock_spec.get('position_tolerance', lock_spec.get('tolerance')))
        if 'orientation_tolerance' in lock_spec:
            orientation_tolerance = (
                None if lock_spec.get('orientation_tolerance') is None else float(lock_spec['orientation_tolerance'])
            )
        lock_position_error, lock_orientation_error = pose_error(
            current_position=object_position,
            current_orientation=object_orientation,
            target_position=target_position,
            target_orientation=target_orientation,
        )
        lock_pose_ready = bool(
            lock_position_error <= position_tolerance
            and (
                orientation_tolerance is None
                or (lock_orientation_error is not None and lock_orientation_error <= orientation_tolerance)
            )
        )
        if os.environ.get('ROBOASSEMBLYBENCH_DEBUG_COLLIDERS') == '1' and self.phase_step_counter <= 2:
            print(
                '[assembly-lock-debug] '
                + json.dumps(
                    {
                        'phase': self.phase,
                        'phase_step': int(self.phase_step_counter),
                        'object': object_name,
                        'target': target_name,
                        'attached': attachment_state is not None,
                        'object_position': np.asarray(object_position, dtype=float).tolist(),
                        'target_position': np.asarray(target_position, dtype=float).tolist(),
                        'position_error': float(lock_position_error),
                        'position_tolerance': float(position_tolerance),
                        'orientation_error': None if lock_orientation_error is None else float(lock_orientation_error),
                        'orientation_tolerance': orientation_tolerance,
                        'pose_ready': lock_pose_ready,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if lock_pose_ready:
            return True

        if bool(lock_spec.get('snap_free_object', False)) and attachment_state is None:
            min_snap_steps = int(lock_spec.get('free_snap_steps', lock_spec.get('snap_steps', 0)))
            return self.phase_step_counter >= min_snap_steps

        # Keep pose snapping opt-in. Release/finalize phase names used to enable this
        # implicitly, which made objects look like they were magnetically pulled into place.
        if not bool(lock_spec.get('snap_on_open', False)):
            return False

        if attachment_state is None:
            return False
        robot_name = attachment_state.get('robot_name')
        if robot_name is None or self._current_gripper_command(phase_spec, robot_name) != 'open':
            return False

        min_release_steps = int(lock_spec.get('release_snap_steps', self._RELEASE_LOCK_MIN_STEPS))
        return self.phase_step_counter >= min_release_steps

    def _handoff_ready(self, phase_spec: dict, handoff_spec) -> bool:
        handoff_spec = self._resolve_handoff_spec(handoff_spec)
        if not handoff_spec:
            return True
        object_name = handoff_spec.get('object')
        target_robot = (
            handoff_spec.get('to_robot')
            or handoff_spec.get('target_robot')
            or handoff_spec.get('destination_robot')
            or handoff_spec.get('to')
        )
        source_robot = handoff_spec.get('from_robot') or handoff_spec.get('source_robot') or handoff_spec.get('from')
        if object_name is None or target_robot is None:
            return True

        attachment_state = self._attachments.get(object_name)
        if attachment_state is not None and attachment_state.get('robot_name') == target_robot:
            return True

        for robot_name in [source_robot, target_robot]:
            if robot_name is None:
                continue
            target_info = self._resolve_phase_robot_target(
                phase_spec=phase_spec,
                robot_name=robot_name,
                default_tolerance=self._ATTACH_POSITION_TOLERANCE,
            )
            if target_info is not None and not target_info['target_reached']:
                return False
        return True

    def _process_phase_interactions(self, phase_spec: dict):
        if not phase_spec:
            return

        rebase_spec = phase_spec.get('rebase_from_object')
        if isinstance(rebase_spec, dict):
            self._rebase_targets_from_object(rebase_spec)

        lock_targets = {
            lock_spec['object']: lock_spec.get('target') or lock_spec.get('target_name')
            for lock_spec in self._as_list(phase_spec.get('lock'))
            if isinstance(lock_spec, dict) and lock_spec.get('object') is not None
        }

        for unlock_spec in self._as_list(phase_spec.get('unlock_after_steps')):
            if not isinstance(unlock_spec, dict):
                continue
            object_name = self._extract_object_name(unlock_spec)
            if object_name is None:
                continue
            unlock_after_steps = max(
                int(unlock_spec.get('steps', unlock_spec.get('min_steps', 0))),
                0,
            )
            if self.phase_step_counter >= unlock_after_steps:
                self._unlock_object(object_name)

        for attach_spec in self._as_list(phase_spec.get('attach')):
            attach_spec = self._normalized_attach_spec(attach_spec)
            if not attach_spec or 'object' not in attach_spec or 'robot' not in attach_spec:
                continue
            attachment_state = self._attachment_for(attach_spec['object'], attach_spec['robot'])
            if attachment_state is not None and attachment_state.get('robot_name') == attach_spec['robot']:
                continue
            if self._attach_ready(phase_spec, attach_spec):
                self._attach_object(
                    object_name=attach_spec['object'],
                    robot_name=attach_spec['robot'],
                    phase_spec=phase_spec,
                    attach_spec=attach_spec,
                )

        for handoff_spec in self._as_list(phase_spec.get('handoff')) + self._as_list(phase_spec.get('transfer')):
            if self._handoff_ready(phase_spec, handoff_spec):
                self._handoff_object(handoff_spec)

        for lock_spec in self._as_list(phase_spec.get('lock')):
            if not isinstance(lock_spec, dict):
                continue
            target_name = lock_spec.get('target') or lock_spec.get('target_name')
            if target_name is None:
                continue
            if self._locked_targets.get(lock_spec.get('object')) == target_name and not bool(
                lock_spec.get('force_relock', False)
            ):
                continue
            if self._lock_ready(phase_spec, lock_spec):
                self._lock_object(
                    object_name=lock_spec['object'],
                    target_name=target_name,
                    lock_spec=lock_spec,
                )

        for object_entry in self._as_list(phase_spec.get('detach')):
            object_name = self._extract_object_name(object_entry)
            if object_name is None:
                continue
            if object_name in lock_targets and self._locked_targets.get(object_name) == lock_targets[object_name]:
                continue
            if self._detach_ready(phase_spec, object_name, object_entry):
                self._detach_object(object_name, object_entry)

    def _phase_interactions_complete(self, phase_spec: dict) -> bool:
        if not phase_spec:
            return True

        if not self._phase_payloads_held(phase_spec):
            return False

        for attach_spec in self._as_list(phase_spec.get('attach')):
            attach_spec = self._normalized_attach_spec(attach_spec)
            if not attach_spec or 'object' not in attach_spec or 'robot' not in attach_spec:
                continue
            attachment_state = self._attachment_for(attach_spec['object'], attach_spec['robot'])
            if attachment_state is None or attachment_state.get('robot_name') != attach_spec['robot']:
                return False
            if attachment_state.get('mode') in {'physical_hold', 'pure_physical_grasp'}:
                attach_step = attachment_state.get('attach_step')
                settle_steps = max(
                    int(
                        attach_spec.get(
                            'post_attach_settle_steps',
                            attach_spec.get('grasp_settle_steps', 16),
                        )
                    ),
                    0,
                )
                if attach_step is None:
                    return False
                try:
                    attach_age = int(self.step_counter) - int(attach_step)
                except Exception:
                    attach_age = -1
                if attach_age < settle_steps:
                    return False
                if not self._physical_hold_valid(
                    attach_spec['object'],
                    attachment_state,
                ):
                    return False

        for handoff_spec in self._as_list(phase_spec.get('handoff')) + self._as_list(phase_spec.get('transfer')):
            handoff_spec = self._resolve_handoff_spec(handoff_spec)
            if not handoff_spec:
                continue
            object_name = handoff_spec.get('object')
            target_robot = (
                handoff_spec.get('to_robot')
                or handoff_spec.get('target_robot')
                or handoff_spec.get('destination_robot')
                or handoff_spec.get('to')
            )
            if object_name is None or target_robot is None:
                continue
            attachment_state = self._attachments.get(object_name)
            if attachment_state is None or attachment_state.get('robot_name') != target_robot:
                return False

        lock_objects = set()
        for lock_spec in self._as_list(phase_spec.get('lock')):
            if not isinstance(lock_spec, dict):
                continue
            object_name = lock_spec.get('object')
            target_name = lock_spec.get('target') or lock_spec.get('target_name')
            if object_name is None or target_name is None:
                continue
            lock_objects.add(object_name)
            if self._locked_targets.get(object_name) != target_name:
                return False

        for object_entry in self._as_list(phase_spec.get('detach')):
            object_name = self._extract_object_name(object_entry)
            if object_name is None or object_name in lock_objects:
                continue
            if (
                self._attachment_for(object_name, object_entry.get('robot') if isinstance(object_entry, dict) else None)
                is not None
            ):
                return False

        for _, attachment_state in self._all_physical_grasps():
            if attachment_state.get('mode') != 'pure_physical_grasp':
                continue
            robot_name = attachment_state.get('robot_name')
            if robot_name is not None and self._current_gripper_command(phase_spec, robot_name) == 'open':
                return False

        return True

    def _phase_payloads_held(self, phase_spec: dict) -> bool:
        for robot_name, target_spec in phase_spec.get('robot_targets', {}).items():
            if not isinstance(target_spec, dict):
                continue
            payload_object = target_spec.get('payload_object')
            if payload_object is None:
                continue
            if target_spec.get('require_payload_attached') is False:
                continue

            payload_object = str(payload_object)
            attachment_state = self._attachment_for(payload_object, robot_name)
            if attachment_state is None or attachment_state.get('robot_name') != robot_name:
                return False

            if attachment_state.get('mode') in {'physical_hold', 'pure_physical_grasp'}:
                if not self._physical_hold_valid(payload_object, attachment_state):
                    return False

        return True

    def _initialize_phase(self):
        if self._phase_initialized:
            return

        self._ensure_configured_scene_joints()
        phase_spec = self.get_current_phase_spec()
        self._apply_phase_actions(phase_spec)

        self._phase_initialized = True

    def _invalidate_continuous_grasp(self, object_name, attachment_state):
        if not attachment_state.get('attach_spec', {}).get('continuous_physics'):
            return
        generations = getattr(self, '_continuous_grasp_loss_generation', None)
        if generations is None:
            generations = {}
            self._continuous_grasp_loss_generation = generations
        generations[object_name] = generations.get(object_name, 0) + 1
        robot_name = attachment_state['robot_name']
        events = getattr(self, '_continuous_grasp_loss_events', [])
        force = getattr(self, '_ur5e_contact_hold_commands', {}).get(robot_name, {})
        events.append(
            dict(
                step=int(self.step_counter),
                phase=self.phase,
                object=object_name,
                robot=robot_name,
                validation=copy.deepcopy(attachment_state.get('last_hold_validation')),
                contacts=copy.deepcopy(attachment_state.get('current_contact_metrics')),
                force_control=copy.deepcopy(force.get('loaded_force_state', {}).get('last_control')),
            )
        )
        self._continuous_grasp_loss_events = events[-32:]
        for key in list(self._local_skill_completions):
            if key[:3] == (self.phase_index, self.phase_entry_step, robot_name) and key[3] in {
                'ur5e_close_gripper',
                'close_gripper',
            }:
                self._local_skill_completions.pop(key)
        getattr(self, '_ur5e_contact_hold_commands', {}).pop(robot_name, None)

    def _sync_object_states(self):
        phase_spec = self.get_current_phase_spec()
        pending_detach_objects = {
            object_name
            for object_entry in self._as_list((phase_spec or {}).get('detach'))
            for object_name in [self._extract_object_name(object_entry)]
            if object_name is not None
        }
        for object_name, attach_state in self._all_physical_grasps():
            if attach_state.get('mode') not in {'physical_hold', 'pure_physical_grasp'}:
                continue
            if attach_state.get('mode') == 'pure_physical_grasp' and self._pure_physical_release_ready(
                object_name,
                attach_state,
            ):
                if attach_state.get('attach_spec', {}).get('allow_shared_physical_grasp'):
                    self._remove_physical_grasp(object_name, attach_state['robot_name'])
                else:
                    self._clear_attachment_state(object_name, enable_collision=True)
                continue
            if attach_state.get('kinematic_peel_carry'):
                # Peel assist: keep the symbolic grasp while we servo the part.
                continue
            valid = self._physical_hold_valid(object_name, attach_state, validation_stage='state_sync')
            from toolkits.factory_dual_franka_assembly.contact_recovery import (
                retain_contact_recovery,
            )

            recovering = retain_contact_recovery(self, object_name, attach_state)
            if valid or recovering:
                continue
            if object_name in pending_detach_objects and any(
                self._extract_object_name(e) == object_name
                and (
                    not isinstance(e, dict) or e.get('robot', attach_state['robot_name']) == attach_state['robot_name']
                )
                for e in self._as_list((phase_spec or {}).get('detach'))
            ):
                continue
            self._invalidate_continuous_grasp(object_name, attach_state)
            if attach_state.get('attach_spec', {}).get('allow_shared_physical_grasp'):
                self._remove_physical_grasp(object_name, attach_state['robot_name'])
            else:
                self._clear_attachment_state(object_name, enable_collision=True)

        for object_name, target_name in self._locked_targets.items():
            if not self._lock_pin_pose.get(object_name, True):
                continue
            locked_pose = self._frozen_lock_poses.get(object_name)
            if locked_pose is None:
                locked_pose = self.target_poses[target_name]
            self._set_object_pose(object_name, locked_pose['position'], locked_pose['orientation'])

        for object_name, attach_state in self._attachments.items():
            if attach_state.get('mode') in {
                'fixed_joint',
                'compliant_joint',
                'physical_hold',
            }:
                continue
            if attach_state.get('mode') == 'pure_physical_grasp' and not attach_state.get('kinematic_peel_carry'):
                continue
            if attach_state.get('kinematic_peel_carry'):
                self._set_object_collision(object_name, False)
                self._set_object_kinematic_enabled(object_name, True)
            robot_pose = self._get_robot_task_pose(attach_state['robot_name'])
            position, orientation = compose_pose(
                base_position=robot_pose[0],
                base_orientation=robot_pose[1],
                local_position=attach_state['position'],
                local_orientation=attach_state['orientation'],
            )
            self._set_object_pose(object_name, position, orientation)
            try:
                self._zero_object_velocity(object_name)
            except Exception:
                pass

        self._record_object_pose_history()
        self._check_object_state_sanity()

    def _record_object_pose_history(self):
        tracked_object_names = set(self.cfg.tracked_object_names) or set(self.objects.keys())
        for object_name in tracked_object_names:
            try:
                position, orientation = self._resolve_object(object_name).get_pose()
            except Exception:
                continue
            history = self._object_pose_history.setdefault(object_name, deque(maxlen=24))
            sample = (
                int(self.step_counter),
                np.asarray(position, dtype=float).copy(),
                np.asarray(orientation, dtype=float).copy(),
            )
            if history and history[-1][0] == int(self.step_counter):
                history[-1] = sample
            else:
                history.append(sample)

    def _robot_targets_reached(self, phase_spec: dict, tolerance: float, orientation_tolerance: float | None) -> bool:
        effective_tolerance = self._effective_robot_target_tolerance(tolerance)
        for robot_name in phase_spec.get('robot_targets', {}):
            robot_target_spec = phase_spec.get('robot_targets', {}).get(robot_name)
            if robot_target_spec is None:
                continue
            if isinstance(robot_target_spec, dict) and robot_target_spec.get('blocking') is False:
                continue
            target_info = self._resolve_phase_robot_target(
                phase_spec=phase_spec,
                robot_name=robot_name,
                default_tolerance=effective_tolerance,
                default_orientation_tolerance=orientation_tolerance,
            )
            if not target_info['target_reached']:
                return False
        return True

    def _object_targets_reached(
        self,
        object_targets: list[dict],
        tolerance: float,
        orientation_tolerance: float | None,
    ) -> bool:
        for object_target in object_targets:
            object_name = object_target['object']
            target_name = object_target.get('target') or object_target.get('target_name')
            target_like = object_target.get('target_pose', target_name)
            object_position, object_orientation = self._resolve_object(object_name).get_pose()
            _, target_position, target_orientation, target_spec = self._resolve_target_pose_spec(target_like)
            if target_position is None:
                return False
            position_tolerance, orientation_tolerance = self._target_tolerances(
                target_spec=target_spec,
                default_position_tolerance=float(
                    object_target.get('tolerance', object_target.get('position_tolerance', tolerance))
                ),
                default_orientation_tolerance=object_target.get('orientation_tolerance', orientation_tolerance),
            )
            if not pose_within_tolerance(
                current_position=object_position,
                current_orientation=object_orientation,
                target_position=target_position,
                target_orientation=target_orientation,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                position_reference_point=object_target.get('position_reference_point'),
                orientation_axis=object_target.get('orientation_axis'),
                twist_tolerance=object_target.get('twist_tolerance'),
            ):
                return False
        return True

    def _object_lifted(self, lift_specs: list[dict], *, default_min_lift: float = 0.04) -> bool:
        for lift_spec in lift_specs:
            if not isinstance(lift_spec, dict):
                object_name = self._extract_object_name(lift_spec)
                lift_spec = {'object': object_name}
            object_name = lift_spec.get('object')
            if object_name is None:
                return False

            attachment_state = self._attachments.get(object_name)
            if bool(lift_spec.get('require_attached', True)):
                if attachment_state is None:
                    return False
                robot_name = lift_spec.get('robot')
                if robot_name is not None and attachment_state.get('robot_name') != robot_name:
                    return False
                if attachment_state.get('mode') in {
                    'physical_hold',
                    'pure_physical_grasp',
                } and not self._physical_hold_valid(
                    object_name,
                    attachment_state,
                ):
                    return False

            sampled_position = self._sampled_object_position(object_name)
            object_position, _ = self._resolve_object(object_name).get_pose()
            object_position = np.asarray(object_position, dtype=float)
            attach_world = None
            if isinstance(attachment_state, dict):
                attach_world = attachment_state.get('attach_world_position')
            if attach_world is not None:
                baseline_z = float(np.asarray(attach_world, dtype=float)[2])
            elif lift_spec.get('baseline_z') is not None:
                baseline_z = float(lift_spec.get('baseline_z'))
            elif sampled_position is None:
                baseline_z = float(object_position[2])
            else:
                baseline_z = float(np.asarray(sampled_position, dtype=float)[2])

            min_height = lift_spec.get('min_height')
            if min_height is not None and float(object_position[2]) < float(min_height):
                return False
            min_lift = float(lift_spec.get('min_lift', default_min_lift))
            if float(object_position[2] - baseline_z) < min_lift:
                return False
        return True

    def _robot_object_contact(self, contact_specs) -> bool:
        for contact_spec in self._as_list(contact_specs):
            if not isinstance(contact_spec, dict):
                return False
            object_name = contact_spec.get('object')
            robot_name = contact_spec.get('robot')
            if object_name is None or robot_name is None:
                return False

            normalized_contact_spec = dict(contact_spec)
            contact_metrics = self._gripper_contact_metrics(
                object_name,
                robot_name,
                attach_spec=normalized_contact_spec,
            )
            attach_mode = self._attachment_mode(normalized_contact_spec)
            if attach_mode in self._PHYSICAL_GRASP_ATTACHMENT_MODES:
                strict_contact = self._strict_physical_grasp_contact(
                    object_name,
                    contact_metrics,
                    attach_spec=normalized_contact_spec,
                )
                contact_ready = bool(strict_contact.get('physical_contact_ready'))
                if bool(normalized_contact_spec.get('allow_caging_contact_for_physical_grasp', False)):
                    contact_ready = bool(contact_ready or contact_metrics.get('contact_ready'))
            else:
                strict_contact = self._strict_physical_grasp_contact(
                    object_name,
                    contact_metrics,
                    attach_spec=normalized_contact_spec,
                )
                if bool(normalized_contact_spec.get('require_physical_contact', False)):
                    contact_ready = bool(strict_contact.get('physical_contact_ready'))
                else:
                    contact_ready = bool(contact_metrics.get('contact_ready'))
            if not contact_ready:
                return False
        return True

    def _object_velocity_metrics(
        self,
        object_name: str,
        *,
        linear_threshold: float = 1e-2,
        angular_threshold: float = 0.5,
        pose_stability_position_tolerance: float = 2e-3,
        pose_stability_orientation_tolerance: float = 0.05,
        pose_stability_min_samples: int = 8,
    ) -> dict:
        rigid_body = self._resolve_object(object_name)

        def _read_velocity(method_name: str):
            try:
                return np.asarray(getattr(rigid_body, method_name)(), dtype=float)
            except Exception:
                pass
            try:
                return np.asarray(getattr(rigid_body.unwrap(), method_name)(), dtype=float)
            except Exception:
                return None

        linear_velocity = _read_velocity('get_linear_velocity')
        angular_velocity = _read_velocity('get_angular_velocity')
        if linear_velocity is None or angular_velocity is None:
            return {
                'valid': False,
                'linear_velocity': None if linear_velocity is None else linear_velocity.tolist(),
                'angular_velocity': None if angular_velocity is None else angular_velocity.tolist(),
                'linear_speed': None,
                'angular_speed': None,
                'linear_threshold': float(linear_threshold),
                'angular_threshold': float(angular_threshold),
                'is_static': False,
            }

        linear_speed = float(np.linalg.norm(linear_velocity))
        angular_speed = float(np.linalg.norm(angular_velocity))
        pose_stable_override = False
        pose_stability_position_drift = None
        pose_stability_orientation_drift = None
        history = self._object_pose_history.get(object_name)
        if history is not None and len(history) >= int(pose_stability_min_samples):
            start_step, start_position, start_orientation = history[0]
            end_step, end_position, end_orientation = history[-1]
            if end_step > start_step:
                position_drifts = []
                orientation_drifts = []
                for _, sample_position, sample_orientation in history:
                    position_drifts.append(
                        float(
                            np.linalg.norm(
                                np.asarray(sample_position, dtype=float) - np.asarray(end_position, dtype=float)
                            )
                        )
                    )
                    _, orientation_drift = pose_error(
                        current_position=np.asarray(end_position, dtype=float),
                        current_orientation=np.asarray(end_orientation, dtype=float),
                        target_position=np.asarray(sample_position, dtype=float),
                        target_orientation=np.asarray(sample_orientation, dtype=float),
                    )
                    orientation_drifts.append(float(orientation_drift or 0.0))
                pose_stability_position_drift = max(position_drifts)
                pose_stability_orientation_drift = max(orientation_drifts)
                pose_stable_override = bool(
                    pose_stability_position_drift <= float(pose_stability_position_tolerance)
                    and pose_stability_orientation_drift <= float(pose_stability_orientation_tolerance)
                )
        is_static = bool(
            (linear_speed <= float(linear_threshold) and angular_speed <= float(angular_threshold))
            or pose_stable_override
        )
        return {
            'valid': True,
            'linear_velocity': linear_velocity.tolist(),
            'angular_velocity': angular_velocity.tolist(),
            'linear_speed': linear_speed,
            'angular_speed': angular_speed,
            'linear_threshold': float(linear_threshold),
            'angular_threshold': float(angular_threshold),
            'pose_stable_override': pose_stable_override,
            'pose_stability_position_drift': pose_stability_position_drift,
            'pose_stability_orientation_drift': pose_stability_orientation_drift,
            'is_static': is_static,
        }

    def _objects_static(
        self,
        object_specs,
        *,
        linear_threshold: float = 1e-2,
        angular_threshold: float = 0.5,
    ) -> bool:
        for object_spec in self._as_list(object_specs):
            object_name = self._extract_object_name(object_spec)
            if object_name is None:
                return False
            if isinstance(object_spec, dict):
                object_linear_threshold = float(object_spec.get('linear_velocity_threshold', linear_threshold))
                object_angular_threshold = float(object_spec.get('angular_velocity_threshold', angular_threshold))
            else:
                object_linear_threshold = float(linear_threshold)
                object_angular_threshold = float(angular_threshold)
            static_metrics = self._object_velocity_metrics(
                object_name,
                linear_threshold=object_linear_threshold,
                angular_threshold=object_angular_threshold,
            )
            if isinstance(object_spec, dict) and object_spec.get('free_axial_spin'):
                static_metrics = free_spin_metrics(
                    static_metrics, self._resolve_object(object_name).get_pose()[1], object_spec
                )
            if not bool(static_metrics.get('valid')) or not bool(static_metrics.get('is_static')):
                return False
        return True

    def _physical_settle_ready(self, advance: dict, *, support_object: str | None = None) -> bool:
        """Verify released bodies without writing their physical state.

        Unloaded verification requires low raw world velocity. Under an
        explicitly validated support grasp, check a fixed relative-pose window
        instead; the supporting arm prevents sleep and can produce contact
        velocity chatter. Duplicate calls in one task step do not count.
        """
        token = (self.phase_index, self.phase_entry_step, support_object)
        state = getattr(self, '_physical_settle_state', None)
        if state is None or state['token'] != token:
            state = self._physical_settle_state = {'token': token, 'step': None, 'count': 0, 'poses': {}}
        step = int(self.step_counter)
        required = max(2, int(advance.get('stable_steps', 120)))
        if state['step'] == step:
            return state['count'] >= required
        if state['step'] is not None and step != state['step'] + 1:
            state.update(count=0, poses={})
        state['step'] = step
        reason, poses = None, {}
        objects = self._as_list(advance.get('objects'))
        if not objects:
            reason = 'no_objects'
        for entry in objects:
            name = self._extract_object_name(entry)
            held_support = name == support_object and isinstance(entry, dict) and entry.get('require_released') is False
            if (
                name is None
                or (name in self._attachments and not held_support)
                or name in self._locked_targets
                or not self._object_collision_enabled.get(name, True)
            ):
                reason = f'{name}:not_free_dynamic_with_collision'
                break
            try:
                velocity = self._object_velocity_metrics(name)
                if isinstance(entry, dict) and entry.get('free_axial_spin'):
                    velocity = free_spin_metrics(velocity, self._resolve_object(name).get_pose()[1], entry)
                speeds = (velocity.get('linear_speed'), velocity.get('angular_speed'))
                if (
                    not velocity.get('valid')
                    or any(v is None or not np.isfinite(v) for v in speeds)
                    or (
                        support_object is None
                        and (
                            speeds[0] > float(advance.get('linear_velocity_threshold', 0.01))
                            or speeds[1] > float(advance.get('angular_velocity_threshold', 0.1))
                        )
                    )
                ):
                    reason = f'{name}:velocity'
                    break
                position, orientation = self._resolve_object(name).get_pose()
                position, orientation = np.asarray(position).copy(), np.asarray(orientation).copy()
                if not np.all(np.isfinite(position)) or not np.all(np.isfinite(orientation)):
                    reason = f'{name}:invalid_pose'
                    break
                if isinstance(entry, dict) and (
                    entry.get('target') or entry.get('target_name') or entry.get('target_pose')
                ):
                    if not self._object_targets_reached([entry], tolerance=0.03, orientation_tolerance=None):
                        reason = f'{name}:target'
                        break
                if support_object is not None:
                    support_position, support_orientation = self._resolve_object(support_object).get_pose()
                    position, orientation = relative_pose(support_position, support_orientation, position, orientation)
                    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(orientation)):
                        reason = f'{name}:invalid_relative_pose'
                        break
                poses[name] = (position, orientation)
                if name in state['poses']:
                    reference_position, reference_orientation = state['poses'][name]
                    position_drift, orientation_drift = pose_error(
                        current_position=position,
                        current_orientation=orientation,
                        target_position=reference_position,
                        target_orientation=reference_orientation,
                        position_reference_point=(
                            entry.get('position_reference_point') if isinstance(entry, dict) else None
                        ),
                    )
                    if isinstance(entry, dict) and entry.get('free_axial_spin'):
                        orientation_drift = axis_rotation_error(
                            orientation, reference_orientation, entry['orientation_axis']
                        )[0]
                    if (
                        not np.isfinite(position_drift)
                        or orientation_drift is None
                        or not np.isfinite(orientation_drift)
                        or position_drift > float(advance.get('position_drift_tolerance', 0.002))
                        or orientation_drift > float(advance.get('orientation_drift_tolerance', 0.03))
                    ):
                        reason = f'{name}:pose_drift'
                        break
            except Exception as exc:
                reason = f'{name}:readback:{type(exc).__name__}'
                break
        if reason is not None:
            state.update(count=0, poses={})
        else:
            if not state['poses']:
                state['poses'] = poses
            state['count'] += 1
        self._physical_settle_diagnostics = {
            'phase': self.phase,
            'step': step,
            'stable_steps': state['count'],
            'required_stable_steps': required,
            'reason': reason,
            'mode': 'supported_relative_pose' if support_object is not None else 'unloaded_velocity_and_pose',
        }
        return state['count'] >= required

    def _advance_condition_met(self, phase_spec: dict) -> bool:
        if not self._phase_interactions_complete(phase_spec):
            return False

        advance = phase_spec.get('advance', {})
        return self._evaluate_advance_condition(phase_spec=phase_spec, advance=advance)

    def _evaluate_advance_condition(self, *, phase_spec: dict, advance: dict) -> bool:  # noqa: C901
        from roboassemblybench.core.physical.support import phase_support

        if not advance:
            return True
        min_steps = int(advance.get('min_steps', 0))
        if self.phase_step_counter < min_steps:
            return False

        advance_type = advance.get('type', 'timer')
        if advance_type in ('support_ready', 'plumbers_support_ready'):
            from roboassemblybench.core.physical.support_runtime import support_status

            support = phase_support(phase_spec)
            return bool(support and support_status(self, support)['ready'])
        if advance_type in ('supported_settle', 'plumbers_supported_settle'):
            from roboassemblybench.core.physical.support_runtime import support_status

            support = phase_support(phase_spec)
            if not support or not support_status(self, support)['ready']:
                self._physical_settle_state = None
                self._physical_settle_diagnostics = dict(
                    phase=self.phase,
                    step=int(self.step_counter),
                    stable_steps=0,
                    required_stable_steps=int(advance.get('stable_steps', 120)),
                    reason='support_not_ready',
                )
                return False
            return self._physical_settle_ready(advance, support_object=support['object'])
        if advance_type == 'physical_settle':
            return self._physical_settle_ready(advance)
        if advance_type == 'gripper_open':
            openness = self._gripper_normalized_openness(advance['robot'])
            return openness is not None and openness >= float(advance.get('minimum_openness', 0.95))
        if advance_type == 'targets_rebased':
            return advance['object'] in self._rebased_anchors
        if advance_type == 'beam_table_supported':
            return self._beam_table_supported(advance)
        if advance_type == 'all_of':
            return all(
                self._evaluate_advance_condition(phase_spec=phase_spec, advance=condition)
                for condition in advance.get('conditions', advance.get('all', []))
            )
        if advance_type == 'any_of':
            conditions = advance.get('conditions', advance.get('any', []))
            if not conditions:
                return False
            return any(
                self._evaluate_advance_condition(phase_spec=phase_spec, advance=condition) for condition in conditions
            )
        if advance_type == 'timer':
            return True
        if advance_type in {'local_skill_complete', 'local_skills_complete', 'skill_complete', 'skills_complete'}:
            return self._local_skill_complete(phase_spec=phase_spec, advance=advance)
        orientation_tolerance = advance.get('orientation_tolerance')
        if orientation_tolerance is not None:
            orientation_tolerance = float(orientation_tolerance)
        if advance_type in {'robot_targets_reached', 'robot_pose_reached'}:
            return self._robot_targets_reached(
                phase_spec=phase_spec,
                tolerance=float(advance.get('tolerance', 0.04)),
                orientation_tolerance=orientation_tolerance,
            )
        if advance_type in {'object_targets_reached', 'object_pose_reached'}:
            return self._object_targets_reached(
                object_targets=advance.get('objects', []),
                tolerance=float(advance.get('tolerance', 0.04)),
                orientation_tolerance=orientation_tolerance,
            )
        if advance_type in {'object_lifted', 'objects_lifted'}:
            object_specs = advance.get('objects')
            if object_specs is None:
                object_specs = [
                    {
                        'object': advance.get('object'),
                        'robot': advance.get('robot'),
                        'min_lift': advance.get('min_lift'),
                        'min_height': advance.get('min_height'),
                        'require_attached': advance.get('require_attached', True),
                    }
                ]
            return self._object_lifted(
                object_specs,
                default_min_lift=float(advance.get('min_lift', 0.04)),
            )
        if advance_type in {'objects_static', 'object_static'}:
            object_specs = advance.get('objects')
            if object_specs is None:
                object_specs = [advance.get('object')]
            return self._objects_static(
                object_specs,
                linear_threshold=float(advance.get('linear_velocity_threshold', 1e-2)),
                angular_threshold=float(advance.get('angular_velocity_threshold', 0.5)),
            )
        if advance_type in {'object_attached', 'objects_attached', 'object_grasped', 'objects_grasped'}:
            object_specs = advance.get('objects')
            if object_specs is None:
                object_specs = [
                    {
                        'object': advance.get('object'),
                        'robot': advance.get('robot'),
                    }
                ]
            for object_spec in object_specs:
                if isinstance(object_spec, str):
                    object_name = object_spec
                    required_robot = advance.get('robot')
                else:
                    object_name = object_spec.get('object')
                    required_robot = object_spec.get('robot', advance.get('robot'))
                if object_name is None:
                    return False
                attachment_state = self._attachment_for(object_name, required_robot)
                if attachment_state is None:
                    return False
                if required_robot is not None and attachment_state.get('robot_name') != required_robot:
                    return False
            return True
        if advance_type in {'object_detached', 'objects_detached', 'object_released', 'objects_released'}:
            object_specs = advance.get('objects')
            if object_specs is None:
                object_specs = [advance.get('object')]
            for object_spec in object_specs:
                object_name = object_spec if isinstance(object_spec, str) else object_spec.get('object')
                if object_name is None or object_name in self._attachments:
                    return False
            return True
        if advance_type in {'robot_object_contact', 'gripper_object_contact'}:
            contact_specs = advance.get('contacts')
            if contact_specs is None:
                contact_specs = [advance]
            return self._robot_object_contact(contact_specs)
        if advance_type == 'success_criteria_met':
            return self._check_success()
        raise ValueError(f'Unsupported advance condition: {advance_type}')

    def _local_skill_complete(self, *, phase_spec: dict, advance: dict) -> bool:
        def _skill_name(raw_spec):
            if isinstance(raw_spec, str):
                return raw_spec
            if isinstance(raw_spec, dict):
                return raw_spec.get('name') or raw_spec.get('type')
            return None

        required = []
        explicit_skill = advance.get('skill') or advance.get('skill_name') or advance.get('name')
        explicit_robot = advance.get('robot') or advance.get('robot_name')
        if explicit_skill is not None:
            required.append((explicit_robot, explicit_skill))
        else:
            raw_entries = advance.get('skills')
            if raw_entries is None:
                raw_entries = []
                local_skills = phase_spec.get('local_skills')
                if isinstance(local_skills, dict):
                    raw_entries.extend(
                        {'robot': robot_name, **skill_spec}
                        if isinstance(skill_spec, dict)
                        else {'robot': robot_name, 'name': skill_spec}
                        for robot_name, skill_spec in local_skills.items()
                    )
                elif isinstance(local_skills, list):
                    raw_entries.extend(local_skills)
                if phase_spec.get('local_skill') is not None:
                    raw_entries.append(phase_spec.get('local_skill'))
            if not isinstance(raw_entries, list):
                raw_entries = [raw_entries]
            for entry in raw_entries:
                if isinstance(entry, str):
                    required.append((explicit_robot, entry))
                elif isinstance(entry, dict):
                    skill_name = _skill_name(entry)
                    if skill_name is not None:
                        required.append((entry.get('robot') or entry.get('robot_name') or explicit_robot, skill_name))

        if not required:
            return False

        for robot_name, skill_name in required:
            robot_names = [robot_name] if robot_name is not None else list(self.cfg.robot_names)
            if not any(
                (
                    self.phase_index,
                    self.phase_entry_step,
                    str(candidate_robot),
                    str(skill_name),
                )
                in self._local_skill_completions
                for candidate_robot in robot_names
            ):
                return False
        return True

    def _check_success(self) -> bool:
        if (
            self.phase_specs
            and self.phase_specs[-1].get('physical_unloaded_verification')
            and not self.policy_evaluation_mode
        ):
            final = self.phase_specs[-1]
            audit = getattr(self, '_physical_settle_diagnostics', None) or {}
            terminal_verified = bool(
                self.phase_index == len(self.phase_specs)
                and getattr(self, 'success', False)
                and audit.get('phase') == final['name']
                and audit.get('reason') is None
                and audit.get('stable_steps', 0) >= int(final['advance']['stable_steps'])
            )
            if self.failed or (
                not terminal_verified
                and (
                    self.phase_index != len(self.phase_specs) - 1
                    or not self._evaluate_advance_condition(phase_spec=final, advance=final['advance'])
                )
            ):
                return False
        if self.phase_specs and self.phase_specs[0].get('beam_coordinated'):
            final = self.phase_specs[-1]
            if (
                self.phase_index != len(self.phase_specs) - 1
                or final.get('name') != 'beam_final_unloaded_verification'
                or not self._evaluate_advance_condition(phase_spec=final, advance=final['advance'])
            ):
                return False
        for success_criterion in self.cfg.success_criteria:
            object_name = success_criterion['object']
            target_name = success_criterion.get('target') or success_criterion.get('target_name')
            target_like = success_criterion.get('target_pose', target_name)
            position_tolerance = float(
                success_criterion.get('position_tolerance', success_criterion.get('tolerance', 0.03))
            )
            orientation_tolerance = success_criterion.get('orientation_tolerance')
            object_position, object_orientation = self._resolve_object(object_name).get_pose()
            _, target_position, target_orientation, target_spec = self._resolve_target_pose_spec(target_like)
            position_tolerance, orientation_tolerance = self._target_tolerances(
                target_spec=target_spec,
                default_position_tolerance=position_tolerance,
                default_orientation_tolerance=orientation_tolerance,
            )
            if not pose_within_tolerance(
                current_position=object_position,
                current_orientation=object_orientation,
                target_position=target_position,
                target_orientation=target_orientation,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                position_reference_point=success_criterion.get('position_reference_point'),
                orientation_axis=success_criterion.get('orientation_axis'),
                twist_tolerance=success_criterion.get('twist_tolerance'),
            ):
                return False
            if bool(success_criterion.get('require_released', success_criterion.get('require_not_grasped', False))):
                if object_name in self._attachments:
                    return False
            if bool(success_criterion.get('require_attached', success_criterion.get('require_grasped', False))):
                attachment_state = self._attachments.get(object_name)
                if attachment_state is None:
                    return False
                required_robot = success_criterion.get('robot')
                if required_robot is not None and attachment_state.get('robot_name') != required_robot:
                    return False
            if bool(success_criterion.get('require_static', False)):
                static_metrics = self._object_velocity_metrics(
                    object_name,
                    linear_threshold=float(success_criterion.get('linear_velocity_threshold', 1e-2)),
                    angular_threshold=float(success_criterion.get('angular_velocity_threshold', 0.5)),
                )
                if success_criterion.get('free_axial_spin'):
                    static_metrics = free_spin_metrics(static_metrics, object_orientation, success_criterion)
                if not bool(static_metrics.get('valid')) or not bool(static_metrics.get('is_static')):
                    return False
            success_contact_spec = success_criterion.get('require_robot_object_contact')
            if success_contact_spec:
                normalized_contact_spec = dict(success_contact_spec)
                normalized_contact_spec.setdefault('object', object_name)
                if normalized_contact_spec.get('robot') is None:
                    return False
                if not self._robot_object_contact(normalized_contact_spec):
                    return False
        return True

    def _success_diagnostics(self) -> list[dict]:
        diagnostics = []
        for success_criterion in self.cfg.success_criteria:
            object_name = success_criterion['object']
            target_name = success_criterion.get('target') or success_criterion.get('target_name')
            target_like = success_criterion.get('target_pose', target_name)
            position_tolerance = float(
                success_criterion.get('position_tolerance', success_criterion.get('tolerance', 0.03))
            )
            orientation_tolerance = success_criterion.get('orientation_tolerance')
            object_position, object_orientation = self._resolve_object(object_name).get_pose()
            _, target_position, target_orientation, target_spec = self._resolve_target_pose_spec(target_like)
            position_tolerance, orientation_tolerance = self._target_tolerances(
                target_spec=target_spec,
                default_position_tolerance=position_tolerance,
                default_orientation_tolerance=orientation_tolerance,
            )
            position_error, orientation_error = pose_error(
                current_position=object_position,
                current_orientation=object_orientation,
                target_position=target_position,
                target_orientation=target_orientation,
                position_reference_point=success_criterion.get('position_reference_point'),
            )
            pose_passed = pose_within_tolerance(
                current_position=object_position,
                current_orientation=object_orientation,
                target_position=target_position,
                target_orientation=target_orientation,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                position_reference_point=success_criterion.get('position_reference_point'),
                orientation_axis=success_criterion.get('orientation_axis'),
                twist_tolerance=success_criterion.get('twist_tolerance'),
            )
            axial_diagnostics = {}
            if success_criterion.get('orientation_axis') is not None:
                swing_error, twist_error = axis_rotation_error(
                    object_orientation, target_orientation, success_criterion['orientation_axis']
                )
                axial_diagnostics = dict(
                    orientation_tolerance_mode='swing_twist',
                    orientation_axis=success_criterion['orientation_axis'],
                    swing_error=swing_error,
                    swing_tolerance=orientation_tolerance,
                    twist_error=twist_error,
                    twist_tolerance=success_criterion['twist_tolerance'],
                )
            released_passed = True
            if bool(success_criterion.get('require_released', success_criterion.get('require_not_grasped', False))):
                released_passed = object_name not in self._attachments
            attached_passed = True
            if bool(success_criterion.get('require_attached', success_criterion.get('require_grasped', False))):
                attachment_state = self._attachments.get(object_name)
                attached_passed = attachment_state is not None
                required_robot = success_criterion.get('robot')
                if attached_passed and required_robot is not None:
                    attached_passed = attachment_state.get('robot_name') == required_robot
            static_metrics = None
            static_passed = True
            if bool(success_criterion.get('require_static', False)):
                static_metrics = self._object_velocity_metrics(
                    object_name,
                    linear_threshold=float(success_criterion.get('linear_velocity_threshold', 1e-2)),
                    angular_threshold=float(success_criterion.get('angular_velocity_threshold', 0.5)),
                )
                if success_criterion.get('free_axial_spin'):
                    static_metrics = free_spin_metrics(static_metrics, object_orientation, success_criterion)
                static_passed = bool(static_metrics.get('valid')) and bool(static_metrics.get('is_static'))
            contact_passed = True
            success_contact_spec = success_criterion.get('require_robot_object_contact')
            if success_contact_spec:
                normalized_contact_spec = dict(success_contact_spec)
                normalized_contact_spec.setdefault('object', object_name)
                contact_passed = bool(
                    normalized_contact_spec.get('robot') is not None
                    and self._robot_object_contact(normalized_contact_spec)
                )
            diagnostics.append(
                {
                    'object': object_name,
                    'target': target_name,
                    'object_position': np.asarray(object_position).tolist(),
                    'target_position': np.asarray(target_position).tolist(),
                    'position_error': position_error,
                    'root_position_error': (
                        None
                        if target_position is None
                        else float(np.linalg.norm(np.asarray(object_position) - target_position))
                    ),
                    'position_reference_point': success_criterion.get('position_reference_point'),
                    'position_tolerance': position_tolerance,
                    'orientation_error': orientation_error,
                    'orientation_tolerance': orientation_tolerance,
                    **axial_diagnostics,
                    'pose_passed': pose_passed,
                    'released_passed': released_passed,
                    'attached_passed': attached_passed,
                    'static_metrics': static_metrics,
                    'static_passed': static_passed,
                    'contact_passed': contact_passed,
                    'passed': bool(
                        pose_passed and released_passed and attached_passed and static_passed and contact_passed
                    ),
                }
            )
        return diagnostics

    def get_tracked_robot_states(self, phase_spec: dict | None = None) -> dict:
        phase_spec = phase_spec or self.get_current_phase_spec()
        tracked_states = {}
        robot_targets = phase_spec.get('robot_targets', {})
        advance = phase_spec.get('advance', {})
        default_position_tolerance = self._effective_robot_target_tolerance(float(advance.get('tolerance', 0.04)))
        default_orientation_tolerance = advance.get('orientation_tolerance')
        if default_orientation_tolerance is not None:
            default_orientation_tolerance = float(default_orientation_tolerance)

        for robot_name in self.cfg.robot_names:
            current_position, current_orientation = self._get_robot_task_pose(robot_name)
            robot_target_spec = robot_targets.get(robot_name)
            if robot_target_spec is None:
                tracked_states[robot_name] = {
                    'position': np.asarray(current_position).tolist(),
                    'orientation': np.asarray(current_orientation).tolist(),
                    'gripper_opening': self._get_robot_gripper_opening(robot_name),
                    'target_name': None,
                    'task_target': None,
                    'task_target_orientation': None,
                    'position_error': None,
                    'orientation_error': None,
                    'position_tolerance': None,
                    'orientation_tolerance': None,
                    'target_reached': None,
                }
                continue

            target_info = self._resolve_phase_robot_target(
                phase_spec=phase_spec,
                robot_name=robot_name,
                default_tolerance=default_position_tolerance,
                default_orientation_tolerance=default_orientation_tolerance,
            )
            tracked_states[robot_name] = {
                'position': np.asarray(current_position).tolist(),
                'orientation': np.asarray(current_orientation).tolist(),
                'gripper_opening': self._get_robot_gripper_opening(robot_name),
                'target_name': target_info['target_name'],
                'task_target': None
                if target_info['target_position'] is None
                else np.asarray(target_info['target_position']).tolist(),
                'task_target_orientation': None
                if target_info['target_orientation'] is None
                else np.asarray(target_info['target_orientation']).tolist(),
                'position_error': target_info['position_error'],
                'orientation_error': target_info['orientation_error'],
                'position_tolerance': target_info['position_tolerance'],
                'orientation_tolerance': target_info['orientation_tolerance'],
                'target_reached': target_info['target_reached'],
            }
        return tracked_states

    def get_tracked_object_states(self) -> dict:
        tracked_states = {}
        for object_name in self.cfg.tracked_object_names:
            position, orientation = self._resolve_object(object_name).get_pose()
            attachment_state = self._attachments.get(object_name)
            locked_target = self._locked_targets.get(object_name)
            velocity_metrics = self._object_velocity_metrics(object_name)
            target_position = None
            target_orientation = None
            position_error = None
            orientation_error = None
            target_reached = None
            if locked_target is not None:
                target_pose = self.target_poses[locked_target]
                target_position = target_pose['position']
                target_orientation = target_pose['orientation']
                position_error, orientation_error = pose_error(
                    current_position=position,
                    current_orientation=orientation,
                    target_position=target_position,
                    target_orientation=target_orientation,
                )
                target_reached = pose_within_tolerance(
                    current_position=position,
                    current_orientation=orientation,
                    target_position=target_position,
                    target_orientation=target_orientation,
                    position_tolerance=0.0,
                    orientation_tolerance=0.0,
                )
            attachment_mode = None if attachment_state is None else attachment_state.get('mode')
            attachment_snapshot = None if attachment_state is None else copy.deepcopy(attachment_state)
            if attachment_snapshot is not None and str(attachment_mode).lower() == 'pure_physical_grasp':
                robot_name = attachment_snapshot.get('robot_name')
                if robot_name is not None:
                    current_relative_position, current_relative_orientation = self._current_relative_pose(
                        object_name,
                        robot_name,
                    )
                    attachment_snapshot['position'] = np.asarray(current_relative_position).tolist()
                    attachment_snapshot['orientation'] = np.asarray(current_relative_orientation).tolist()
                    attachment_snapshot['grasp_reference_position'] = copy.deepcopy(attachment_state['position'])
                    attachment_snapshot['grasp_reference_orientation'] = copy.deepcopy(attachment_state['orientation'])
                    attachment_snapshot['attach_contact_snapshot'] = copy.deepcopy(attachment_state['contact_metrics'])
                    attachment_snapshot['physical_hold_valid'] = self._physical_hold_valid(
                        object_name,
                        attachment_state,
                    )
                    attachment_snapshot['current_contact_metrics'] = copy.deepcopy(
                        attachment_state.get('current_contact_metrics')
                    )
                    attachment_snapshot['current_contact_step'] = attachment_state.get('current_contact_step')
            if attachment_mode == 'pure_physical_grasp':
                status = 'grasped_physical'
            elif attachment_state is not None:
                status = 'attached'
            elif locked_target is not None:
                status = 'locked'
            else:
                status = 'free'
            tracked_states[object_name] = {
                'position': np.asarray(position).tolist(),
                'orientation': np.asarray(orientation).tolist(),
                'linear_velocity': velocity_metrics.get('linear_velocity'),
                'angular_velocity': velocity_metrics.get('angular_velocity'),
                'linear_speed': velocity_metrics.get('linear_speed'),
                'angular_speed': velocity_metrics.get('angular_speed'),
                'is_static': velocity_metrics.get('is_static'),
                'pose_stable_override': velocity_metrics.get('pose_stable_override'),
                'scale': self._get_object_scale(object_name).tolist(),
                'attached_to': None if attachment_state is None else attachment_state.get('robot_name'),
                'grasped_by': None if attachment_mode != 'pure_physical_grasp' else attachment_state.get('robot_name'),
                'attachment': attachment_snapshot,
                'locked_target': locked_target,
                'target_position': None if target_position is None else np.asarray(target_position).tolist(),
                'target_orientation': None if target_orientation is None else np.asarray(target_orientation).tolist(),
                'position_error': position_error,
                'orientation_error': orientation_error,
                'target_reached': target_reached,
                'collision_enabled': self._object_collision_enabled.get(object_name),
                'status': status,
            }
        return tracked_states

    def get_phase_runtime_state(self) -> dict:
        phase_spec = self.get_current_phase_spec()
        timeout_steps = self._phase_timeout_steps(phase_spec)
        timeout_remaining = None
        if timeout_steps is not None:
            timeout_remaining = max(int(timeout_steps) - int(self.phase_step_counter), 0)
        return {
            'phase': self.phase,
            'phase_index': self.phase_index,
            'phase_status': self.phase_status,
            'phase_step_counter': self.phase_step_counter,
            'phase_elapsed_steps': int(self.step_counter - self.phase_entry_step),
            'phase_entry_step': self.phase_entry_step,
            'phase_attempt': self.phase_attempts.get(self.phase, 0),
            'timeout_steps': timeout_steps,
            'timeout_remaining': timeout_remaining,
            'phase_history': list(self.phase_history),
            'phase_transition_history': copy.deepcopy(self.phase_transition_history[-32:]),
            'phase_timeout_count': self.phase_timeout_count,
            'phase_recovery_count': self.phase_recovery_count,
            'success': self.success,
            'failed': self.failed,
            'terminal_reason': self.terminal_reason,
            'last_transition_reason': self.last_transition_reason,
            'handoff_count': len(self._handoff_history),
            'recovery_events': copy.deepcopy(self._recovery_history[-16:]),
        }

    def _beam_task_clock_event(self, event):
        """Process Beam bookkeeping once per real tick, without stepping physics.

        Initial scene observation may precede the live tensor view; it can
        run initial phase bookkeeping once. The episode elapsed-step counter
        remains zero until a later completed physics tick is observed.
        Legacy tasks keep their existing scheduling behavior.
        """
        if not self.phase_specs or not self.phase_specs[0].get('beam_coordinated'):
            return True
        stamp = self._beam_physics_stamp()
        if not stamp.get('valid'):
            if not hasattr(self, '_beam_task_state_stamp') and int(self.step_counter) == 0:
                if event == 'update' and not getattr(self, '_beam_clock_bootstrap_updated', False):
                    self._beam_clock_bootstrap_updated = True
                    return True
                return False
            self._set_terminal_state(
                'failed', reason='beam-task-clock-unavailable', status='failed', transition_type='failure', detail=stamp
            )
            return False
        token = (stamp['epoch'], stamp['index'])
        if not hasattr(self, '_beam_task_done_stamp'):
            # Prime from the first observed real state: a status query without
            # an intervening physics step does not consume an episode step.
            self._beam_task_done_stamp = token
        attr = '_beam_task_state_stamp' if event == 'update' else '_beam_task_done_stamp'
        previous = getattr(self, attr, None)
        if previous == token:
            return False
        if previous is not None and (previous[0] != token[0] or token[1] < previous[1]):
            self._set_terminal_state(
                'failed',
                reason='beam-task-clock-reset',
                status='failed',
                transition_type='failure',
                detail={'previous': previous, 'current': token},
            )
            return False
        setattr(self, attr, token)
        return True

    def _update_task_state(self):
        if self.success or self.failed or not self.phase_specs:
            return
        if not self._beam_task_clock_event('update'):
            return

        if self.policy_evaluation_mode:
            self._sync_object_states()
            self._policy_evaluation_interactions()
            self._sync_object_states()
            self.phase = 'policy_evaluation'
            self.phase_status = 'evaluating'
            self.phase_step_counter += 1
            return

        self._initialize_phase()
        self._sync_object_states()
        if self.success or self.failed:
            return
        phase_spec = self.get_current_phase_spec()
        self._beam_support_watchdog(phase_spec)
        if self.failed:
            return
        self._process_phase_interactions(phase_spec)
        self._sync_object_states()
        if self.success or self.failed:
            return

        if self._consume_phase_transition_request():
            self._initialize_phase()
            self._process_phase_interactions(self.get_current_phase_spec())
            self._sync_object_states()
            if self.success or self.failed:
                return
            phase_spec = self.get_current_phase_spec()

        if self._advance_condition_met(phase_spec):
            if self.phase_index + 1 < len(self.phase_specs):
                self._set_phase(self.phase_index + 1, reason='advance', transition_type='advance', status='running')
                self._initialize_phase()
                # Apply entry interactions before the next control action. In
                # particular, release phases must remove a transport joint or
                # lock the payload before the gripper starts opening.
                self._process_phase_interactions(self.get_current_phase_spec())
                self._sync_object_states()
                if self.success or self.failed:
                    return
            else:
                self.success = self._check_success()
                if self.success and self.phase != 'complete':
                    self._set_terminal_state('complete', reason='success-criteria-met', status='success')
                elif self._handle_phase_timeout(phase_spec):
                    if not self.failed:
                        self._initialize_phase()
                        self._process_phase_interactions(self.get_current_phase_spec())
                        self._sync_object_states()
                        if self.success or self.failed:
                            return
        elif self._handle_phase_timeout(phase_spec):
            if not self.failed:
                self._initialize_phase()
                self._process_phase_interactions(self.get_current_phase_spec())
                self._sync_object_states()
                if self.success or self.failed:
                    return

        self.phase_step_counter += 1

    def get_observations(self):
        self._update_task_state()
        obs: OrderedDict = super().get_observations()
        phase_spec = self.get_current_phase_spec()
        tracked_objects = self.get_tracked_object_states()
        tracked_robots = self.get_tracked_robot_states(phase_spec=phase_spec)
        runtime_state = self.get_phase_runtime_state()

        for robot_name in self.cfg.robot_names:
            if robot_name not in obs:
                continue
            robot_tracking = tracked_robots.get(robot_name, {})
            target_position = robot_tracking.get('task_target')
            target_orientation = robot_tracking.get('task_target_orientation')
            if target_position is None:
                target_position = None
                target_orientation = None

            obs[robot_name]['task_phase'] = self.phase
            obs[robot_name]['phase_step'] = self.phase_step_counter
            obs[robot_name]['task_target'] = target_position
            obs[robot_name]['task_target_orientation'] = target_orientation
            obs[robot_name]['task_target_position_error'] = robot_tracking.get('position_error')
            obs[robot_name]['task_target_orientation_error'] = robot_tracking.get('orientation_error')
            obs[robot_name]['task_target_reached'] = robot_tracking.get('target_reached')
            obs[robot_name]['tracked_objects'] = tracked_objects
            obs[robot_name]['tracked_robots'] = tracked_robots
            obs[robot_name]['task_runtime'] = runtime_state
            obs[robot_name]['recipe'] = self.cfg.recipe
        return obs

    def cleanup(self) -> None:
        try:
            try:
                from isaacsim.core.utils.prims import delete_prim
            except ImportError:
                from omni.isaac.core.utils.prims import delete_prim

            for joint_path in list(self._configured_joint_paths.values()):
                delete_prim(joint_path)
        except Exception:
            pass
        self._configured_joint_paths.clear()
        self._configured_joint_specs.clear()
        self._configured_joints_created = False
        self._object_pose_history.clear()
        for object_name in list(self._attachment_joints.keys()):
            self._remove_attachment_joint(object_name)
        self._contact_probes.clear()
        self._robot_link_pose_readers.clear()
        self.__dict__.pop('_physics_read_cache_stamp', None)
        self.__dict__.pop('_physics_read_cache', None)
        self.__dict__.pop('_physics_read_cache_counts', None)
        self._native_closure_geometry.clear()
        self._native_closure_clearance_reports.clear()
        super().cleanup()

    def is_done(self) -> bool:
        if not self._beam_task_clock_event('done'):
            return self.success or self.failed or self.step_counter >= self.max_steps
        self.step_counter += 1
        if self.policy_evaluation_mode and not self.success and not self.failed:
            success_now = self._check_success()
            self._policy_success_stable_count = self._policy_success_stable_count + 1 if success_now else 0
            if self._policy_success_stable_count >= self._policy_success_stable_steps:
                self._set_terminal_state(
                    'complete',
                    reason='policy-success-detector-stable',
                    status='success',
                    detail={
                        'stable_steps': int(self._policy_success_stable_count),
                        'required_stable_steps': int(self._policy_success_stable_steps),
                    },
                )
            elif self.step_counter >= self.max_steps:
                self._set_terminal_state(
                    'failed',
                    reason='policy-evaluation-max-steps',
                    status='failed',
                    detail={'success_diagnostics': self._success_diagnostics()},
                )
        return self.success or self.failed or self.step_counter >= self.max_steps

    def calculate_metrics(self) -> dict:
        criteria_passed = bool(self._check_success())
        reported_success = bool(self.success if self.policy_evaluation_mode else self.success or criteria_passed)
        return {
            'recipe': self.cfg.recipe,
            'seed': self.cfg.seed,
            'layout_seed': int(
                self.cfg.seed if getattr(self.cfg, 'layout_seed', None) is None else self.cfg.layout_seed
            ),
            'episode_idx': self.cfg.episode_idx,
            'success': reported_success,
            'failed': self.failed,
            'phase_status': self.phase_status,
            'phase_history': self.phase_history,
            'phase_transition_history': self.phase_transition_history,
            'phase_attempts': self.phase_attempts,
            'steps': self.step_counter,
            'tracked_objects': self.get_tracked_object_states(),
            'tracked_robots': self.get_tracked_robot_states(),
            'success_diagnostics': self._success_diagnostics(),
            'physical_settle': copy.deepcopy(getattr(self, '_physical_settle_diagnostics', None)),
            'object_stabilization_thresholds': copy.deepcopy(getattr(self, '_object_stabilization_thresholds', {})),
            'stabilization_policy_history': copy.deepcopy(getattr(self, '_stabilization_policy_history', [])),
            'friction_policy_history': copy.deepcopy(getattr(self, '_friction_policy_history', [])),
            'contact_recoveries': copy.deepcopy(getattr(self, '_physical_contact_recovery_history', [])),
            'grasp_loss_events': copy.deepcopy(getattr(self, '_continuous_grasp_loss_events', [])),
            'native_closure_clearance': copy.deepcopy(getattr(self, '_native_closure_clearance_reports', {})),
            'timeout_count': self.phase_timeout_count,
            'recovery_count': self.phase_recovery_count,
            'handoff_history': self._handoff_history,
            'recovery_history': self._recovery_history,
            'terminal_reason': self.terminal_reason,
            'domain_randomization': copy.deepcopy(getattr(self.cfg, 'domain_randomization', {})),
            'success_detector': {
                'policy_evaluation_mode': bool(self.policy_evaluation_mode),
                'passed': reported_success,
                'criteria_passed': criteria_passed,
                'stable_steps': int(self._policy_success_stable_count),
                'required_stable_steps': int(self._policy_success_stable_steps),
                'criteria': self._success_diagnostics(),
            },
            'policy_interaction_history': copy.deepcopy(self._policy_interaction_history),
        }
