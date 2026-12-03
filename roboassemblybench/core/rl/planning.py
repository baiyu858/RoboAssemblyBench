"""Prepare independent policy contracts and executable acceptance rules per insertion."""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

from .acceptance import AcceptanceRules
from .control import InsertionConfig
from .validate import QualificationConfig


def prepare_policy_plan(payload, binding, settings, *, rules=None):
    """Reuse the RL protocol, never reinterpret a different part's trained weights."""
    rules = rules or AcceptanceRules()
    config = asdict(InsertionConfig(**settings.get('controller_config', {})))
    qualification = asdict(QualificationConfig(**settings.get('qualification_config', {})))
    phases = {p['name']: p for p in payload['phases']}
    problems = []
    physical = (payload.get('fabrica_canonical') or payload).get('continuous_physics') is True
    if not physical:
        problems.append('continuous_physics_required')
    settle = phases.get(binding.settle_phase)
    if settle is None or settle.get('advance', {}).get('type') not in ('physical_settle', 'supported_settle'):
        problems.append('released_settle_phase_required')
    if not binding.socket_is_static and not binding.support_robot:
        problems.append('dynamic_socket_support_binding_required')
    checkpoint = settings.get('checkpoint')
    if not checkpoint:
        checkpoint = f'checkpoints/{binding.task_family}/{binding.stage_id}/policy.pt'
    # Existence is inventory only; runtime still checks hash, config, task contract and qualification.
    checkpoint_exists = Path(checkpoint).expanduser().is_file()
    gate = copy.deepcopy((settle or {}).get('advance', {}))
    deployment = dict(
        controller='residual_rl',
        backend='native_contact_insertion',
        checkpoint=checkpoint,
        binding=binding.to_dict(),
        controller_config=config,
        qualification_config=qualification,
    )
    for key in (
        'checkpoint_sha256',
        'entry_waypoint',
        'timeout_steps',
        'retreat_control',
        'released_rotation_tolerance',
        'released_pose_tolerances',
        'released_friction',
        'released_axial_rotation',
        'torque_soft_limit',
        'torque_hard_limit',
        'torque_relief',
        'axis_alignment',
    ):
        if key in settings:
            deployment[key] = copy.deepcopy(settings[key])
    return dict(
        schema_version=1,
        task_family=binding.task_family,
        stage_id=binding.stage_id,
        binding=binding.to_dict(),
        task_contract=binding.policy_contract(),
        controller_config=config,
        qualification_config=qualification,
        acceptance=dict(
            rules=rules.to_dict(),
            released_gate=gate,
            final_success_criteria=copy.deepcopy(payload.get('success', [])),
            local_seating_is_benchmark_success=False,
        ),
        checkpoint=dict(
            path=checkpoint,
            exists=checkpoint_exists,
            sha256=settings.get('checkpoint_sha256'),
            qualification_required=True,
            held_out_evaluation_required=True,
        ),
        ready_for_capture=not problems,
        preparation_issues=problems,
        deployment_overrides=deployment,
    )
