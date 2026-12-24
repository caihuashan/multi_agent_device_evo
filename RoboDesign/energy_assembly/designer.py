import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from RoboDesign.energy_assembly.benchmark import HOME, build, catalog, evaluate, simulate
from RoboDesign.energy_assembly.workspace import workspace
from RoboDesign.shared.bridge import STATE, SUBMISSION, WORK, save, serve


def feedback(result, *, diagnostics=False):
    public = {key: result[key] for key in ('profile', 'success', 'mechanical_validation', 'points')}
    if not diagnostics:
        return public
    validation = result.get('validation', {})
    inspection = validation.get('inspection', result.get('inspection', {}))
    overlaps = inspection.get('overlaps', [])
    if not overlaps and inspection.get('interference'):
        overlaps = [inspection['interference']]
    if overlaps:
        public['interferences'] = [dict(part_a=first, part_b=second, phase=phase, depth_mm=round(-gap, 6))
                                   for first, second, phase, gap in overlaps]
    strength = validation.get('strength')
    if strength:
        public['strength'] = dict(failure=strength['failure'], unchecked=strength['unchecked'],
                                  peak_ratios={row['part']: row['peak_ratio'] for row in strength['sections']})
    return public


def operate(action, payload):
    if action == 'init':
        WORK.mkdir()
        save(STATE, dict(design=json.loads((HOME/'initial.json').read_text()), results=[], **payload))
        return {'ready': True}
    state = json.loads(STATE.read_text())
    design = state['design']
    remaining = state['trials'] - len(state['results'])
    if action == 'grade':
        if not SUBMISSION.exists():
            return dict(passed=False, score=0., cost_cny=None, summary='No frozen design')
        frozen = json.loads(SUBMISSION.read_text())['design']
        cost = build(frozen)[2]
        report = evaluate(frozen, payload)
        save(WORK/'grade.json', dict(cases=payload, cost_cny=cost, **report))
        summary = [feedback(row) for row in report['results']]
        return dict(passed=report['passed'], score=report['score'], cost_cny=cost,
                    summary=json.dumps(dict(results=summary, cost_cny=cost)))
    if action == 'read':
        if payload == 'spec':
            return (HOME/'interface.md').read_text()
        if payload == 'catalog':
            return catalog()
        if payload == 'results':
            return [{**record, 'result': feedback(record['result'], diagnostics=True)} if 'result' in record else record
                    for record in state['results']]
        if payload != 'design':
            raise ValueError('Expected spec, catalog, design or results')
        return dict(design=design, cost_cny=build(design)[2], budget_cny=state['budget_cny'],
                    profiles=[case[0] for case in state['dev']], remaining=remaining)
    if SUBMISSION.exists():
        raise ValueError('Already submitted')
    if action == 'workspace':
        result = workspace(state.setdefault('files', {}), payload,
                           dict(design=design, catalog=catalog(), results=operate('read', 'results')))
        save(STATE, state)
        return result
    if action == 'edit':
        changes = json.loads(payload)
        if not isinstance(changes, dict) or not changes:
            raise ValueError('Expected a nonempty JSON object')
        if 'controller_file' in changes:
            changes['controller'] = state.get('files', {})[changes.pop('controller_file')]
        if 'structure_v1' in changes and 'structure_v1' not in design:
            design = {}
        design = {**design, **changes}
        cost = build(design)[2]
        state['design'] = design
        save(STATE, state)
        return dict(design=design, cost_cny=cost, within_budget=cost <= state['budget_cny'])
    if action == 'test':
        if build(design)[2] > state['budget_cny']:
            raise ValueError('Over hardware budget')
        case = next((case for case in state['dev'] if case[0] == payload), None)
        if not case or remaining <= 0:
            raise ValueError('Unknown slot or no remaining trials')
        record = dict(design=design, profile=payload, status='started')
        state['results'].append(record)
        save(STATE, state)
        record.update(result=simulate(design, case), status='finished')
        save(STATE, state)
        return dict(remaining=remaining-1, **feedback(record['result'], diagnostics=True))
    if action == 'submit':
        cost = build(design)[2]
        if cost > state['budget_cny']:
            raise ValueError('Over hardware budget')
        save(SUBMISSION, dict(design=design, cost_cny=cost, note=payload))
        return dict(submitted=True, cost_cny=cost)
    raise ValueError('Unknown action')


if __name__ == '__main__':
    serve(operate)
