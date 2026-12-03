"""Separate released-stage policy acceptance from held seating and benchmark success."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AcceptanceRules:
    min_episodes: int = 20
    min_success_rate: float = 0.95
    required_layouts: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.min_episodes) is not int or self.min_episodes < 1:
            raise ValueError('min_episodes must be a positive integer')
        if (
            isinstance(self.min_success_rate, bool)
            or not math.isfinite(self.min_success_rate)
            or not 0 < self.min_success_rate <= 1
        ):
            raise ValueError('min_success_rate must be in (0, 1]')
        if (
            isinstance(self.required_layouts, str)
            or any(not isinstance(x, str) or not x for x in self.required_layouts)
            or len(set(self.required_layouts)) != len(self.required_layouts)
        ):
            raise ValueError('required_layouts must contain distinct layout names')

    def to_dict(self):
        return asdict(self)


def assess_policy_runs(binding, runs, *, rules=None):
    """Require independent seeds and actual post-release settling for this binding.

    Each record contains task_contract, seed, layout_id and native task metrics.
    Local RL reward/success alone has no released-stage acceptance meaning.
    """
    rules = rules or AcceptanceRules()
    identities = set()
    layouts = set()
    successes = 0
    details = []
    for run in runs:
        if run.get('task_contract') != binding.policy_contract():
            raise ValueError('Evaluation record belongs to a different insertion task contract')
        seed, layout = run.get('seed'), run.get('layout_id')
        if type(seed) is not int or not isinstance(layout, str) or not layout:
            raise ValueError('Every evaluation run requires a seed and layout_id')
        if (seed, layout) in identities:
            raise ValueError('Duplicate evaluation seed/layout cannot count as an independent trial')
        identities.add((seed, layout))
        layouts.add(layout)
        metrics = run.get('metrics') or {}
        settle = metrics.get('physical_settle') or {}
        required = settle.get('required_stable_steps', 0)
        transitioned = any(
            t.get('from_phase') == binding.settle_phase and t.get('transition_type') in ('advance', 'terminal')
            for t in metrics.get('phase_transition_history', [])
        )
        released = (
            settle.get('phase') == binding.settle_phase
            and settle.get('reason') is None
            and type(required) is int
            and required >= 2
            and settle.get('stable_steps', 0) >= required
        )
        passed = bool(
            metrics.get('success') is True
            and not metrics.get('failed')
            and metrics.get('phase_status') in ('success', 'complete')
            and released
            and transitioned
        )
        successes += passed
        details.append(
            dict(seed=seed, layout_id=layout, passed=passed, released_settle_passed=bool(released and transitioned))
        )
    count = len(details)
    rate = successes / count if count else 0.0
    missing = sorted(set(rules.required_layouts) - layouts)
    return dict(
        scope='released_insertion_stage',
        whole_assembly_success=False,
        task_contract=binding.policy_contract(),
        rules=rules.to_dict(),
        episode_count=count,
        successes=successes,
        success_rate=rate,
        missing_layouts=missing,
        passed=count >= rules.min_episodes and rate >= rules.min_success_rate and not missing,
        episodes=details,
    )
