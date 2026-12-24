"""Trusted cooperative transport task bridge. The DSH plugin exposes only the four designer operations."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from RoboDesign.shared.bridge import STATE, SUBMISSION, WORK, save, serve
from experiment import run_case
import mujoco as mj
from marsi.design import CAT, ROOT, compile_design
from marsi.parcels import sample
from marsi.programs import ProgramError
from marsi.python_devices import PythonDevices
from marsi.scenarios import scenario


HOME = ROOT/'designer'


def load(path):
    return json.loads(path.read_text())


def validated_bill(design):
    if design['hardware'] is None:
        raise ValueError('Supply complete hardware in the first edit')
    camera, _, bill = compile_design(design['hardware'])
    with PythonDevices(camera, 'box', design):
        return bill


def trial(design, case, directory):
    profile, seed = case[:2]
    carton = profile == 'carton'
    parcel = None if carton else sample('box', profile, seed)
    setup = scenario(seed, case[2]) if len(case) == 3 and isinstance(case[2], str) else None
    mass = case[2] if len(case) == 3 else (100 if carton else parcel.mass_g)
    if setup:
        mass = setup['mass_g']
    camera, assemblies, bill = compile_design(design['hardware'])
    args = SimpleNamespace(task='box', packaging='carton' if carton else 'mailer', mass_g=mass,
                           seed=seed if carton or setup else 42, loss=.05, delay_ms=100, setup=setup)
    metadata = dict(**vars(args), design=design['hardware'], bill=bill, render_px=camera['render_px'],
                    catalog=CAT, render_scale=1, mujoco=mj.__version__,
                    software={key: value for key, value in design.items() if key != 'hardware'})
    try:
        result = run_case(args, camera, assemblies, directory, parcel, metadata)
    except ProgramError as error:
        result = {'status': 'program_error', 'error': str(error), 'mass_g': mass}
        save(directory/'program_error.json', result)
    return dict(profile=profile, setup=setup, **result)


def grade(cases):
    if not SUBMISSION.exists():
        return dict(passed=False, score=0., summary='No frozen robot submission', cost_cny=None)
    design = load(SUBMISSION)['design']
    cost = compile_design(design['hardware'])[2]['total_cny']
    workers = min(len(cases), int(os.getenv('MARSI_GRADE_WORKERS', '1')))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(trial, design, case, WORK/f'grade_{index}') for index, case in enumerate(cases)]
            results = [job.result() for job in jobs]
    else:
        results = [trial(design, case, WORK/f'grade_{index}') for index, case in enumerate(cases)]
    passed = sum(result['status'] == 'success' for result in results)
    summary = dict(cost_cny=cost, passed=passed, count=len(cases), results=results)
    save(WORK/'grade.json', summary)
    observed = [{key: row[key] for key in ('profile', 'mass_g', 'status', 'error_mm', 'silent_frames', 'error', 'failure') if key in row}
                for row in results]
    return dict(passed=passed == len(cases), score=passed/len(cases), cost_cny=cost,
                summary=json.dumps({**summary, 'results': observed}, separators=(',', ':')))


def operate(action, payload):
    if action == 'init':
        WORK.mkdir()
        design = load(HOME/'initial.json')
        for name in ('camera.py', 'car_a.py', 'car_b.py'):
            design[name] = (HOME/'initial'/name).read_text()
        state = dict(design=design, results=[], **payload)
        save(STATE, state)
        return {'ready': True}
    if action == 'grade':
        return grade(payload)
    state = load(STATE)
    design = state['design']
    if action == 'read':
        if payload == 'catalog':
            return CAT
        if payload == 'spec':
            return (HOME/'interface.md').read_text()
        if payload == 'results':
            return state['results']
        if payload != 'design':
            raise ValueError('Expected catalog, spec, results or design')
        return dict(design=design, bill=compile_design(design['hardware'])[2] if design['hardware'] else None, budget_cny=state['budget_cny'],
                    dev_level={case[0]:case[2] for case in state['dev'] if len(case)==3 and isinstance(case[2], str)},
                    dev_mass_g={case[0]:case[2] if len(case)==3 and not isinstance(case[2], str) else None for case in state['dev']},
                    profiles=[case[0] for case in state['dev']], remaining=state['trials']-len(state['results']))
    if SUBMISSION.exists():
        raise ValueError('Already submitted')
    if action == 'edit':
        updates = json.loads(payload)
        editable = design.keys() - {'runtime'}
        if not isinstance(updates, dict) or not updates or updates.keys() - editable:
            raise ValueError(f'Expected replacements for {sorted(editable)}')
        candidate = {**design, **updates}
        bill = validated_bill(candidate)
        state['design'] = candidate
        save(STATE, state)
        return dict(bill=bill, within_budget=bill['total_cny'] <= state['budget_cny'])
    if action == 'test':
        if design['hardware'] is None:
            raise ValueError('Supply complete hardware before testing')
        index = len(state['results'])
        if index >= state['trials']:
            raise ValueError('Development simulation budget exhausted')
        case = next((case for case in state['dev'] if case[0] == payload), None)
        if not case:
            raise ValueError('Choose a listed development profile')
        state['results'].append(dict(status='started', profile=payload))
        save(STATE, state)
        result = trial(design, case, WORK/f'test_{index}')
        result.pop('setup', None)
        state['results'][index] = result
        save(STATE, state)
        return result
    if action == 'submit':
        bill = validated_bill(design)
        if bill['total_cny'] > state['budget_cny']:
            raise ValueError('Over hardware budget')
        save(SUBMISSION, dict(design=design, bill=bill, note=payload))
        return dict(submitted=True, bill=bill)
    raise ValueError('Unknown designer action')


if __name__ == '__main__':
    serve(operate)
