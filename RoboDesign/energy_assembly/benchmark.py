import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import mujoco as mj
import numpy as np

from .rm_arm.mobile import CATALOG, CONFIG, MOTOR, ROOT, trial, validate_mounts
from .rm_arm.phase1 import parts
from .rm_arm.transfer import TransferFailure
from .structure import Structure, MATERIALS
from .cameras import CAMERAS
from .strength import POLICY as STRENGTH_POLICY
from .structural_trial import trial as structural_trial


HOME = Path(__file__).resolve().parent/'designer'
LIMITS = {'upper_mm': (380, 620), 'fore_mm': (360, 560), 'deck_x_mm': (-246, 246),
          'deck_y_mm': (-136, 136), 'wheelbase_mm': (300, 488), 'fold_yaw_deg': (-180, 180),
          'drive_time_scale': (.9, 1.4)}
MILESTONES = {'settle': 10, 'grasp': 20, 'extract': 35, 'escape': 50, 'carry': 65,
              'insert': 75, 'release': 90}


def build(design):
    if 'structure_v1' in design:
        robot = Structure(design)
        return robot, {}, robot.cost
    if design.keys() != LIMITS.keys():
        raise ValueError(f'Expected {list(LIMITS)}')
    for key, (minimum, maximum) in LIMITS.items():
        value = design[key]
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            raise ValueError(f'{key} must be in [{minimum}, {maximum}]')
    arm = json.loads((ROOT/'design.json').read_text())
    arm['links_m'] = [design['upper_mm']/1000, design['fore_mm']/1000]
    offset = np.array([design['deck_x_mm'], design['deck_y_mm'], 0])/1000
    wheelbase = design['wheelbase_mm']/1000
    validate_mounts(arm, offset, wheelbase)
    options = dict(offset=offset, wheelbase=wheelbase, drive_scale=design['drive_time_scale'],
                   low_joints=[design['fold_yaw_deg'], *CONFIG['low_joints_deg'][1:]])
    subtotal = parts(arm)[1]['subtotal']
    cost = subtotal['cny'] + 4*MOTOR['cny'] + subtotal['usd']*7 + 100*sum(arm['links_m'])
    return arm, options, round(cost, 2)


def catalog():
    arm, _, _ = build(json.loads((HOME/'initial.json').read_text()))
    motors = arm['motors'] + [arm['gripper_motor']] + 4*[CONFIG['wheel_motor']]
    return dict(bounds=LIMITS, motor_order=motors, motors=CATALOG['motors'], materials=MATERIALS,
                strength_policy=STRENGTH_POLICY, cameras=CAMERAS,
                sensors={key: CATALOG['sensors'][key] for key in arm['sensors']})


def simulate(design, case):
    profile, seed = case
    arm, options, _ = build(design)
    if isinstance(arm, Structure):
        try:
            return structural_trial(arm, int(profile), seed, design['controller'])
        except (ValueError, mj.FatalError) as error:
            return dict(profile=profile, success=False, points=0, modes=[], mechanical_validation=False,
                        error=str(error)[:300], duration_s=0., validation={'faults': ['model']})
    try:
        result = trial(arm, int(profile), seed, quick_fail=True, **options)
    except TransferFailure as error:
        return dict(profile=profile, success=False, points=0, error=str(error), modes=[],
                    mechanical_validation=False, duration_s=0., stages=[])
    checks = result['inspection']
    modes = [mode for mode in ('box', 'sphere') if checks[mode+'_ok']]
    valid = result['mechanical_validation'] and bool(modes)
    stages = [stage['stage'] for stage in result['stages']]
    points = 100 if result['success'] else max((MILESTONES.get(name, 0) for name in stages), default=0)
    return dict(profile=profile, success=result['success'] and valid, points=points if valid else 0,
                mechanical_validation=valid, validation=result['validation'],
                error=result['controller_error'] or result['scoring_error'], stages=stages,
                duration_s=result['duration_s'], inspection=checks, modes=modes if valid else [])


def evaluate(design, cases):
    workers = min(len(cases), max(1, int(os.getenv('RM_WORKERS', '2'))))
    if workers == 1:
        results = [simulate(design, case) for case in cases]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(simulate, repeat(design), cases))
    valid_modes = [set(row['modes']) for row in results if row['mechanical_validation']]
    modes = set.intersection(*valid_modes) if valid_modes else set()
    count = sum(row['success'] for row in results)
    progress = sum(row['points'] for row in results)/(100*len(results))
    score = (.9*count/len(results) + .1*progress) if modes else 0.
    return dict(passed=bool(modes) and count == len(results), score=score, completed=count,
                modes=sorted(modes), results=results, production_verified=False)
