"""Execute the normal predecessor flow and capture an arbitrary insertion entry."""
import json
import time
from dataclasses import asdict
from pathlib import Path

from roboassemblybench.core.scene_profiles import deep_merge

from .control import InsertionConfig
from .recipe import infer_binding
from .snapshot import save_snapshot
from .task import InsertionTask


def policy_overrides(payload, stage_id, fields):
    settings = {'precision_insertion': {str(stage_id): fields}}
    return {'fabrica_canonical': settings} if payload.get('fabrica_canonical') is not None else settings


def requested_stage_settings(payload, stage_id):
    active = payload.get('precision_insertion_resolved', {}).get(str(stage_id))
    if active is not None:
        return dict(active)
    from .validate import QualificationConfig

    raw = (payload.get('fabrica_canonical') or payload).get('precision_insertion', {}).get(str(stage_id), {})
    return dict(
        raw,
        controller_config=asdict(InsertionConfig(**raw.get('controller_config', {}))),
        qualification_config=asdict(QualificationConfig(**raw.get('qualification_config', {}))),
    )


def request_binding(payload, stage_id=None, explicit=None):
    if explicit:
        return InsertionTask.from_dict(explicit)
    stages = payload.get('precision_insertion_resolved', {})
    if stage_id is None:
        if len(stages) != 1:
            raise ValueError('Specify --stage or --binding for the insertion to capture')
        stage_id = next(iter(stages))
    if str(stage_id) in stages:
        return InsertionTask.from_dict(stages[str(stage_id)]['binding'])
    settings = requested_stage_settings(payload, stage_id)
    return infer_binding(payload, str(stage_id), settings.get('entry_waypoint', 1), settings.get('binding'))


def capture_entry(
    recipe,
    *,
    stage_id=None,
    explicit_binding=None,
    output_dir,
    seed=4906,
    layout_seed=None,
    record_video=False,
    flow_snapshot=None,
):
    from roboassemblybench.core.task_registry import load_task_recipe
    from toolkits.factory_dual_franka_assembly.demo_policy import (
        DualFrankaAssemblyDemoPolicy,
    )
    from toolkits.factory_dual_franka_assembly.generate_demos import (
        LiveRolloutVideoRecorder,
        _build_env,
        _warm_up_runtime_cameras,
    )
    from toolkits.factory_dual_franka_assembly.render_schedule import (
        DEFAULT_LIVE_VIDEO_FPS,
        DEFAULT_LIVE_VIDEO_FRAME_STRIDE,
    )
    from toolkits.factory_dual_franka_assembly.scene_builder import (
        build_dual_franka_assembly_episode,
    )

    from .snapshot import json_value

    payload = load_task_recipe(recipe)
    binding = request_binding(payload, stage_id, explicit_binding)
    settings = requested_stage_settings(payload, binding.stage_id)
    names = [p['name'] for p in payload['phases']]
    entry_index = names.index(binding.rl_phase if binding.rl_phase in names else binding.entry_phase)
    overrides = {}
    # Later policy files need not exist to capture an earlier entry. Previous
    # learned insertions remain enabled when they are needed to reach this one.
    for key, value in payload.get('precision_insertion_resolved', {}).items():
        if names.index(value['phase']) >= entry_index:
            overrides = deep_merge(overrides, policy_overrides(payload, key, {'controller': 'planned'}))
    config = InsertionConfig(**settings.get('controller_config', {}))
    if flow_snapshot is not None:
        from .flow import build_flow_env

        if config.physics_hz != 240:
            raise ValueError('Physical flow continuation currently requires the recorded 240 Hz rate')
        env, _ = build_flow_env(flow_snapshot, recipe=recipe, overrides=overrides, video=record_video)
    else:
        cfg = build_dual_franka_assembly_episode(
            recipe,
            seed=seed,
            layout_seed=layout_seed,
            attach_runtime_cameras=record_video,
            control_fps=config.physics_hz,
            recipe_overrides=overrides,
        )
        if not record_video:
            for robot in cfg.robots:
                robot.sensors = []
            cfg.camera_metadata = []
        env = _build_env(
            [cfg],
            headless=True,
            rendering_fps=config.physics_hz,
            rendering_interval=DEFAULT_LIVE_VIDEO_FRAME_STRIDE - 1 if record_video else 999999,
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    task = None
    video = None
    policy = None
    try:
        if flow_snapshot is None:
            env.reset()
        task = next(iter(env.runner.current_tasks.values()))
        if record_video:
            _warm_up_runtime_cameras(env)
            video = LiveRolloutVideoRecorder(
                output_dir=output,
                episode_idx=0,
                task=task,
                fps=DEFAULT_LIVE_VIDEO_FPS,
                frame_stride=DEFAULT_LIVE_VIDEO_FRAME_STRIDE,
                encoder_backend='stream',
            )
        policy = DualFrankaAssemblyDemoPolicy()
        previous_phase = None
        while not task.failed and not task.success and task.step_counter < task.max_steps:
            if task.phase != previous_phase:
                from .flow import save_flow_snapshot

                temporary = output / 'flow_checkpoint.tmp'
                save_flow_snapshot(task, temporary)
                temporary.replace(output / 'flow_checkpoint.json')
                previous_phase = task.phase
            if task.phase == binding.entry_phase:
                save_snapshot(
                    task,
                    output / 'entry_snapshot.json',
                    binding=binding,
                    stage_settings=dict(settings, controller_config=asdict(config)),
                )
                result = dict(
                    scope='entry_capture_only',
                    captured=True,
                    benchmark_success=False,
                    binding=binding.to_dict(),
                    source_step=int(task.step_counter),
                    elapsed_seconds=time.monotonic() - started,
                    source_flow_snapshot=None if flow_snapshot is None else str(flow_snapshot),
                )
                (output / 'capture_results.json').write_text(json.dumps(result, default=json_value, indent=2))
                return result
            observations, _, _, _, _ = env.step([policy.act(task)])
            if video is not None:
                video.record(task, observations[0], step_index=int(task.step_counter))
            if task.step_counter % 240 == 0:
                print(f'[insertion-entry] step={task.step_counter} phase={task.phase}', flush=True)
                _write_capture_progress(task, output / 'capture_progress.json')
        raise RuntimeError(f'Entry capture failed at {task.phase}: {task.terminal_reason}')
    except BaseException:
        import traceback

        (output / 'worker_error.txt').write_text(traceback.format_exc())
        if policy is not None:
            (output / 'local_skill_diagnostics.json').write_text(
                json.dumps(policy.local_skill_diagnostics, default=json_value, indent=2)
            )
        finished = getattr(env.runner, 'last_finished_task_metrics', [])
        if finished or task is not None:
            try:
                metrics = finished[0] if finished else task.calculate_metrics()
            except Exception as exc:
                metrics = dict(terminal_reason=getattr(task, 'terminal_reason', None), metrics_error=repr(exc))
            (output / 'capture_failure.json').write_text(json.dumps(metrics, default=json_value, indent=2))
            if task is not None:
                from .flow import save_resume_snapshot

                try:
                    save_resume_snapshot(task, output, settle_phase='', passed=False, metrics=metrics)
                except Exception:
                    (output / 'failure_snapshot_error.txt').write_text(traceback.format_exc())
        raise
    finally:
        try:
            if video is not None:
                video.finalize()
        finally:
            env.close()


def _write_capture_progress(task, path):
    """Bounded diagnostics once per simulated second, using the current state."""
    from .snapshot import json_value

    held = {}
    for name, attachment in task._all_physical_grasps():
        robot = attachment['robot_name']
        saved = getattr(task, '_ur5e_contact_hold_commands', {}).get(robot, {})
        held[name] = dict(
            robot=robot,
            validation=attachment.get('last_hold_validation'),
            control=(saved.get('loaded_force_state') or {}).get('last_control'),
            command_pose=saved.get('pose'),
            joint_velocity=saved.get('velocity_q'),
            measured_tcp=task._get_robot_kinematics_pose(robot),
        )
    local = task.get_current_phase_spec().get('local_skill') or {}
    target = local.get('target_object_target')
    data = dict(
        step=int(task.step_counter),
        phase=task.phase,
        objects={
            name: {key: state.get(key) for key in ('position', 'orientation', 'linear_speed', 'angular_speed')}
            for name, state in task.get_tracked_object_states().items()
        },
        target_object=local.get('object'),
        target_pose=task.target_poses.get(target),
        grasps=held,
    )
    path.write_text(json.dumps(data, default=json_value, indent=2))
