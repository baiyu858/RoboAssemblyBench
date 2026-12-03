"""Prepare every Fabrica insertion from metadata, compiled roles and task acceptance gates."""
from __future__ import annotations

from roboassemblybench.core.fabrica_canonical import load_fabrica_canonical_metadata
from roboassemblybench.core.rl.capture import request_binding, requested_stage_settings
from roboassemblybench.core.rl.planning import prepare_policy_plan

ASSEMBLIES = ('beam', 'car', 'cooling_manifold', 'duct', 'gamepad', 'stool_circular', 'plumbers_block')


def prepare_fabrica_policies(payload, *, rules=None):
    spec = payload['fabrica_canonical']
    assembly = spec['assembly']
    task = load_fabrica_canonical_metadata(spec.get('metadata_path'))['tasks'][assembly]
    steps = {str(s['move_part']): s for s in task['assembly_steps']}
    result = []
    for step in payload['fabrica_canonical_resolved']['assembly_order']:
        stage = str(step['move_part'])
        try:
            binding = request_binding(payload, stage)
        except ValueError as exc:
            # A task with bespoke phase names needs explicit authoring, not guessed phase indices.
            result.append(
                dict(
                    stage_id=stage,
                    ready_for_capture=False,
                    preparation_issues=['explicit_insertion_binding_required'],
                    detail=str(exc),
                )
            )
            continue
        plan = prepare_policy_plan(payload, binding, requested_stage_settings(payload, stage), rules=rules)
        original = steps[stage]
        candidate = str(original['optimizer_hold_part'])
        plan['support_authoring'] = dict(
            socket_part=str(step['socket_part']),
            metadata_hold_part=candidate,
            geometry_must_be_reviewed=True,
            note='Optimizer hold_part is a candidate; author the real contact region and grasp.',
        )
        result.append(plan)
    return dict(
        schema_version=1,
        assembly=assembly,
        recipe=payload.get('recipe_selector', payload['task_name']),
        physics_validation_completed=False,
        stages=result,
    )
