"""Assess independent, released-stage native runs for one insertion policy."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from roboassemblybench.core.rl.acceptance import AcceptanceRules, assess_policy_runs
from roboassemblybench.core.rl.task import InsertionTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument(
        '--runs', type=Path, required=True, help='JSON list of task_contract/seed/layout_id/metrics records'
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-episodes', type=int, default=20)
    parser.add_argument('--min-success-rate', type=float, default=0.95)
    parser.add_argument('--required-layout', action='append', default=[])
    args = parser.parse_args()
    binding = InsertionTask.from_dict(json.loads(args.binding.read_text()))
    runs = json.loads(args.runs.read_text())
    if not isinstance(runs, list):
        parser.error('--runs must contain a JSON list')
    report = assess_policy_runs(
        binding, runs, rules=AcceptanceRules(args.min_episodes, args.min_success_rate, tuple(args.required_layout))
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(
        f'{binding.task_family}/{binding.stage_id}: {report["successes"]}/{report["episode_count"]}, passed={report["passed"]}'
    )
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
