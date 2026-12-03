"""Write per-stage policy bindings and acceptance plans without starting Isaac Sim."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from roboassemblybench.core.rl.acceptance import AcceptanceRules
from roboassemblybench.core.task_registry import load_task_recipe
from roboassemblybench.tasks.fabrica.insertion import (
    ASSEMBLIES,
    prepare_fabrica_policies,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--recipe')
    group.add_argument('--all-fabrica', action='store_true')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--min-episodes', type=int, default=20)
    parser.add_argument('--min-success-rate', type=float, default=0.95)
    parser.add_argument('--required-layout', action='append', default=[])
    args = parser.parse_args()
    rules = AcceptanceRules(args.min_episodes, args.min_success_rate, tuple(args.required_layout))
    recipes = [f'fabrica_{assembly}_ur5e_staged' for assembly in ASSEMBLIES] if args.all_fabrica else [args.recipe]
    for recipe in recipes:
        plan = prepare_fabrica_policies(load_task_recipe(recipe), rules=rules)
        destination = args.output_dir / plan['assembly']
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'policy_plan.json').write_text(json.dumps(plan, indent=2, ensure_ascii=False) + '\n')
        for stage in plan['stages']:
            folder = destination / stage['stage_id']
            folder.mkdir(exist_ok=True)
            (folder / 'plan.json').write_text(json.dumps(stage, indent=2, ensure_ascii=False) + '\n')
            if 'binding' in stage:
                (folder / 'binding.json').write_text(json.dumps(stage['binding'], indent=2) + '\n')
        print(f'{plan["assembly"]}: {len(plan["stages"])} insertion plans -> {destination}')


if __name__ == '__main__':
    main()
