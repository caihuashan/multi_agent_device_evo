import math
from pathlib import Path

from .physical import DesignerRuntime as PhysicalRuntime


ROOT = Path(__file__).resolve().parents[2]/'RoboDesign'/'energy_assembly'
SLOTS = set('012345')


class DesignerRuntime(PhysicalRuntime):
    root = ROOT
    resource_profile = {**PhysicalRuntime.resource_profile,
                        'tools': ['robot_read', 'robot_edit', 'robot_workspace', 'robot_test', 'robot_submit', 'skill']}


def validate_tasks(tasks):
    seeds = set()
    for phase in ('stream', 'pareto'):
        for task in tasks[phase]:
            budget, trials = task.get('budget_cny'), task.get('trials')
            if (type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0
                    or type(trials) is not int or trials < 0 or 'files' in task):
                raise ValueError('Invalid RM task budget or files')
            for split in ('dev', 'grade'):
                cases = task.get(split)
                if not isinstance(cases, list) or not cases:
                    raise ValueError('Expected nonempty RM cases')
                slots = set()
                for case in cases:
                    if not isinstance(case, list) or len(case) != 2:
                        raise ValueError('Expected [slot string, seed]')
                    slot, seed = case
                    if (not isinstance(slot, str) or slot not in SLOTS or slot in slots
                            or type(seed) is not int or seed < 0 or seed in seeds):
                        raise ValueError('Use unique slots and disjoint RM seeds')
                    slots.add(slot)
                    seeds.add(seed)
                if phase == 'pareto' and split == 'grade' and slots != SLOTS:
                    raise ValueError('RM selection requires all six slots')
