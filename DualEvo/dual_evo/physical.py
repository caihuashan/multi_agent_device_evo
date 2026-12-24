"""RoboDesign runtime and cooperative transport case validation."""

import json
import math
import shutil
from pathlib import Path
import subprocess
import sys

from .dsh_backend import DshRuntime, _validate_capabilities


ROOT = Path(__file__).resolve().parents[2] / 'RoboDesign' / 'cooperative_transport'
PROFILES = {'flat', 'packed', 'puffy', 'loose', 'offcenter', 'carton'}


def validate_tasks(tasks):
    used = set()
    for task in tasks['stream'] + tasks['pareto']:
        budget = task.get('budget_cny')
        trials = task.get('trials')
        if (type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0
                or type(trials) is not int or trials < 0 or 'files' in task):
            raise ValueError('Expected fixed hardware and trial budgets, no task files')
        for split in ('dev', 'grade'):
            cases = task.get(split)
            if not isinstance(cases, list) or not cases or len(cases) > 100:
                raise ValueError('Expected 1..100 parcel cases')
            for case in cases:
                if not isinstance(case, list) or len(case) not in (2, 3):
                    raise ValueError('Expected [profile, seed, optional mass_g or difficulty]')
                profile, seed = case[:2]
                if len(case) == 3 and case[2] not in ('L1', 'L2', 'L3') and (type(case[2]) not in (int, float) or not 0 < case[2] <= 1000):
                    raise ValueError('Expected parcel mass in (0, 1000] grams')
                if profile not in PROFILES or type(seed) is not int or seed < 0 or (profile, seed) in used:
                    raise ValueError('Expected disjoint valid physical parcel cases')
                used.add((profile, seed))
        if len({case[0] for case in task['dev']}) != len(task['dev']):
            raise ValueError('Use a single development seed per selectable profile')


class DesignerRuntime(DshRuntime):
    root = ROOT
    resource_profile = {'tools': ['marsi_read', 'marsi_edit', 'marsi_test', 'marsi_submit', 'skill'],
                        'diagnostics': False, 'subagents': True}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.grader or self.retrieval_mode not in (None, 'offline'):
            raise ValueError('RoboDesign requires its own grader and offline executor retrieval')
        self.retrieval_mode = 'offline'
        self.no_search = True
        self.env.update(MARSI_PYTHON=sys.executable, MARSI_BRIDGE=str(self.root/'designer.py'))

    def validate_resources(self, parts):
        super().validate_resources(parts)
        _validate_capabilities(parts, self.resource_profile)
        if parts['tool'].get('diagnostics'):
            raise ValueError('Robot tasks do not permit generated diagnostic scripts')

    def bridge(self, work, action, payload):
        result = subprocess.run([sys.executable, '-B', self.root/'designer.py', action], cwd=work,
                                input=json.dumps(payload), capture_output=True, text=True, timeout=self.timeout)
        if result.returncode:
            raise RuntimeError(f'Physical {action} failed: {result.stderr[-1000:]}')
        return json.loads(result.stdout)

    def execute(self, task, phase, round_id, candidate, domain, work):
        self.bridge(work, 'init', {key: task[key] for key in ('budget_cny', 'trials', 'dev')})
        record, result = super().execute(task, phase, round_id, candidate, domain, work)
        target = self.output/'robots'/result.run_id
        target.parent.mkdir(exist_ok=True)
        shutil.move(work/'robot', str(target))
        record['robot_artifacts'] = str(target.relative_to(self.output))
        return record, result
