import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dual_evo.energy_assembly import ROOT, validate_tasks


class RMTasks(unittest.TestCase):
    def test_splits(self):
        tasks = json.loads((ROOT/'designer/tasks.json').read_text())
        validate_tasks(tasks)
        cases = tasks['pareto'][0]['grade']
        cases[0][1] = tasks['stream'][0]['dev'][0][1]
        with self.assertRaises(ValueError):
            validate_tasks(tasks)
        cases.pop(0)
        with self.assertRaises(ValueError):
            validate_tasks(tasks)


@unittest.skipUnless(os.getenv('ROBODESIGN_E2E') or os.getenv('MARSI_E2E'), 'requires RM simulation dependencies')
class RMBridge(unittest.TestCase):
    def setUp(self):
        import sys
        path = patch.object(sys, 'path', [str(ROOT.parents[1]), *sys.path])
        path.start()
        self.addCleanup(path.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)
        from RoboDesign.energy_assembly.designer import operate
        self.operate = operate
        operate('init', dict(dev=[['0', 1]], trials=1, budget_cny=7100))

    def test_freeze_and_limits(self):
        self.assertFalse(self.operate('grade', [])['passed'])
        for change in ['{"seed":1}', '{"fore_mm":NaN}', '{"fold_yaw_deg":true}', '{"upper_mm":5}']:
            with self.assertRaises(ValueError):
                self.operate('edit', change)
        with self.assertRaises(ValueError):
            self.operate('test', '2')
        self.operate('edit', '{"deck_x_mm":-180}')
        result = self.operate('test', '0')
        self.assertEqual(result['points'], 0)
        self.assertFalse(result['mechanical_validation'])
        self.assertEqual(set(result), {'profile', 'success', 'points', 'remaining', 'mechanical_validation'})
        history = self.operate('read', 'results')
        self.assertNotIn('inspection', history[0]['result'])
        self.assertNotIn('validation', history[0]['result'])
        private = json.loads(Path('robot/state.json').read_text())['results'][0]['result']
        self.assertEqual(private['duration_s'], 0.)
        self.assertFalse(private['inspection']['storage_ok'])
        self.assertEqual(private['validation']['drive_faults']['grip'], 'missing_transmission')
        with self.assertRaises(ValueError):
            self.operate('test', '0')
        self.operate('submit', 'freeze')
        for action in ('edit', 'submit', 'test'):
            with self.assertRaises(ValueError):
                self.operate(action, '0')
        grade = self.operate('grade', [['0', 2]])
        self.assertFalse(grade['passed'])
        self.assertEqual(grade['score'], 0)
        self.assertNotIn('transmission', grade['summary'])
        self.assertNotIn('storage', grade['summary'])
        report = json.loads(Path('robot/grade.json').read_text())['results'][0]
        self.assertIn('transmission', report['validation']['faults'])
        self.assertEqual(report['modes'], [])

    def test_interference_feedback(self):
        from RoboDesign.energy_assembly.designer import feedback

        pairs = [['part_post_1', 'flange_yaw', 'low', -1.0000000000000009],
                 ['part_post_1', 'coupler_yaw', 'low', -6.0]]
        inspection = dict(interference=pairs[0], overlaps=pairs)
        row = dict(profile='0', success=False, mechanical_validation=False, points=0,
                   validation=dict(inspection=inspection))
        with patch('RoboDesign.energy_assembly.designer.simulate', return_value=row):
            public = self.operate('test', '0')
        expected = [dict(part_a='part_post_1', part_b='flange_yaw', phase='low', depth_mm=1.),
                    dict(part_a='part_post_1', part_b='coupler_yaw', phase='low', depth_mm=6.)]
        self.assertEqual(public['interferences'], expected)
        self.assertEqual(self.operate('read', 'results')[0]['result']['interferences'], expected)
        self.assertNotIn('interferences', feedback(row))
        self.assertNotIn('validation', public)

    def test_motor_torque_limits(self):
        from RoboDesign.energy_assembly.benchmark import CATALOG
        from RoboDesign.energy_assembly.structure import Drive
        from RoboDesign.energy_assembly.structural_trial import command, motor_torque

        for spec in CATALOG['motors'].values():
            self.assertGreater(spec['no_load_rpm'], spec['rated_rpm'])
        spec = CATALOG['motors']['4310']
        drives = [Drive('jaw', 'jaw', 'jaw', 3)]
        for invalid in (False, float('nan'), float('inf'), '3'):
            with self.assertRaises(ValueError):
                command({'jaw': invalid}, drives)
        for sign in (-1, 1):
            request, = command({'jaw': sign*7}, drives)
            self.assertEqual(motor_torque(request, sign*120, spec), sign*3)
            self.assertEqual(motor_torque(request, sign*160, spec), sign*1.5)
            self.assertEqual(motor_torque(sign, sign*160, spec), sign)
            self.assertEqual(motor_torque(request, sign*200, spec), 0)
            self.assertEqual(motor_torque(request, sign*210, spec), 0)
            self.assertEqual(motor_torque(request, -sign*210, spec), sign*3)

    def test_root_section_loads(self):
        import mujoco as mj
        import numpy as np
        from RoboDesign.energy_assembly.strength import StrengthMonitor, section_limits

        limits = section_limits('aluminum', .47, .008, .014)
        np.testing.assert_allclose(limits[1:3], [31.36, 17.92])
        round_bar = section_limits('steel', .47, .01)
        self.assertEqual(round_bar[1], round_bar[2])
        model = mj.MjModel.from_xml_string('''<mujoco><worldbody>
            <body name="link_bar" pos="1 2 3" euler="0 0 90">
              <joint type="hinge" axis="0 0 1"/>
              <geom name="bar" type="box" size=".25 .004 .007" pos=".25 0 0" mass="2"/>
            </body></worldbody></mujoco>''')
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        monitor = StrengthMonitor(model, data, {'bar': 'aluminum'})
        for force in (0., -120.):
            data.xfrc_applied[1, 2] = force
            mj.mj_step(model, data)
            mj.mj_rnePostConstraint(model, data)
            failure = monitor.sample(data)
            weight = 19.62-force
            np.testing.assert_allclose(monitor.sections[0].load, [0, -.25*weight, 0, 0, 0, weight], atol=1e-10)
            if not force:
                self.assertIsNone(failure)
        self.assertEqual(failure['axis'], 'My')
        self.assertEqual(failure['reason'], 'structural_overload')
        self.assertAlmostEqual(failure['limit'], 31.36)
        self.assertAlmostEqual(failure['time_s'], .004)

    def test_overload_stops_trial(self):
        from RoboDesign.energy_assembly.strength import POLICY

        design = json.loads(self.operate('read', 'spec').split('```json')[1].split('```')[0])
        design['controller'] = ('def step(obs):\n'
                                '    assert sorted(obs) == ["motors", "sensors", "slot", "time"]\n'
                                '    if obs["time"] >= .01: return {}\n'
                                '    return {name: 1 if name == "turn" else 0 for name in obs["motors"]}')
        self.operate('edit', json.dumps(design))
        with patch.dict(POLICY['yield_mpa'], aluminum=1e-8):
            result = self.operate('test', '0')
        self.assertFalse(result['mechanical_validation'])
        self.assertEqual(result['points'], 0)
        failure = result['strength']['failure']
        self.assertEqual(failure['reason'], 'structural_overload')
        self.assertEqual(failure['part'], 'part_turn_0')
        self.assertAlmostEqual(failure['time_s'], .002)
        self.assertGreater(failure['ratio'], 1)

    def test_onboard_cameras(self):
        from RoboDesign.energy_assembly.benchmark import build, catalog, simulate
        from RoboDesign.energy_assembly.energy_rack import EnergyRack
        link = dict(name='turn', parent='base', joint=dict(type='motor_hinge', at=[0, 0, 56],
                    axis=[0, 0, 1], range=[-90, 90], motor='4310'),
                    parts=[dict(shape='box', at=[0, 0, 61], size=[40, 40, 10], material='aluminum')])
        deck = dict(name='front', body='base', model='imx708', at=[0, 160, -30], axis=[0, 1, 0], up=[0, 0, 1])
        wrist = dict(name='wrist', body='turn', model='imx708_wide', at=[0, 0, 66], axis=[0, 0, 1], up=[0, 1, 0])
        design = dict(structure_v1=dict(links=[link]), controller='''
def step(obs):
    frames = obs['cameras']
    if round(obs['time']*100) % 20 == 0:
        assert set(frames) == {'front', 'wrist'}
        assert frames['front']['rgb'] != frames['wrist']['rgb']
        assert len(frames['front']['rgb']) == 160*90*3
        assert frames['front']['K'][0][0] > frames['wrist']['K'][0][0]
        assert frames['front']['time'] == obs['time']
    else:
        assert not frames
    if obs['time'] >= .2: return {}
    return {key: 0 for key in obs['motors']}
''')
        plain, _, base_cost = build(design)
        original = EnergyRack(add_robot=plain.install).model
        design['structure_v1']['cameras'] = [deck, wrist]
        robot, _, cost = build(design)
        model = EnergyRack(add_robot=robot.install).model
        self.assertAlmostEqual(model.body_mass.sum()-original.body_mass.sum(), .008)
        self.assertEqual(model.camera('onboard_wrist').bodyid[0], model.body('link_turn').id)
        self.assertEqual(cost-base_cost, 420)
        self.assertEqual(catalog()['cameras']['imx708']['cny'], 175)
        result = simulate(design, ['0', 201])
        self.assertTrue(result['mechanical_validation'], result['validation']['faults'])
        self.assertEqual(result['error'], 'Return one torque per motor')
        self.assertAlmostEqual(result['duration_s'], .2)
        for invalid in [dict(body='world'), dict(body='energy_0'), dict(model='free'), dict(cny=0),
                        dict(up=deck['axis']), dict(name='wrist')]:
            design['structure_v1']['cameras'] = [dict(deck, **invalid), wrist]
            with self.assertRaises(ValueError):
                build(design)
        design['structure_v1']['cameras'] = [dict(deck, at=[100, 0, 80])]
        self.assertIn('unsupported_mount', simulate(design, ['0', 201])['validation']['faults'])

    def test_structure_lifecycle(self):
        def workspace(**request):
            return self.operate('workspace', json.dumps(request))

        source = ('def step(obs):\n'
                  '    if obs["time"] >= .04: return {}\n'
                  '    return {key: 0 for key in obs["motors"]}\n')
        workspace(action='write', name='ctrl.py', source=source)
        workspace(action='write', name='test.py', source='def analyze(ctx): return math.sqrt(ctx["args"])')
        self.assertEqual(workspace(action='run', name='test.py', args=9), 3)
        with self.assertRaises(ValueError):
            workspace(action='read', name='../state.json')
        workspace(action='write', name='blocked.py', source='def analyze(ctx): return open("/etc/hostname").read()')
        with self.assertRaises(ValueError):
            workspace(action='run', name='blocked.py')
        link = dict(name='turn', parent='base', joint=dict(type='motor_hinge', at=[0, 0, 56],
                    axis=[0, 0, 1], range=[-90, 90], motor='4310'),
                    parts=[dict(shape='box', at=[0, 0, 61], size=[40, 40, 10], material='aluminum')])
        changes = dict(structure_v1=dict(links=[link]), controller_file='ctrl.py')
        edited = self.operate('edit', json.dumps(changes))
        self.assertTrue(json.loads(json.dumps(edited, allow_nan=False))['within_budget'])
        self.assertEqual(self.operate('read', 'design')['cost_cny'], 2699)
        for key in ('gear', 'screw', 'motor_slide'):
            link['joint']['type'] = key
            with self.assertRaises(ValueError):
                self.operate('edit', json.dumps(changes))
        result = self.operate('test', '0')
        private = json.loads(Path('robot/state.json').read_text())['results'][0]['result']
        self.assertTrue(result['mechanical_validation'], private)
        self.assertIn('part_turn_0', result['strength']['peak_ratios'])
        self.assertEqual(result['strength'], self.operate('read', 'results')[0]['result']['strength'])
        self.assertAlmostEqual(private['duration_s'], .04, msg=str(private))
        self.assertEqual(private['error'], 'Return one torque per motor')
        self.assertFalse(result['success'])
        workspace(action='write', name='ctrl.py', source='pass')
        self.operate('submit', 'snapshot')
        self.assertEqual(json.loads(Path('robot/submission.json').read_text())['design']['controller'], source)
        with self.assertRaises(ValueError):
            workspace(action='run', name='test.py')
        self.assertFalse(self.operate('grade', [['1', 4]])['passed'])

    def test_closed_four_bar(self):
        from RoboDesign.energy_assembly.benchmark import simulate

        def bar(name, parent, joint, at, size):
            return dict(name=name, parent=parent, joint=joint,
                        parts=[dict(shape='box', material='aluminum', at=at, size=size)])

        def hinge(at):
            return dict(type='passive_hinge', axis=[0, 0, 1], at=at, range=[-60, 60])

        drive = dict(hinge([0, 0, 56]), type='motor_hinge', motor='4310')
        links = [bar('driver', 'base', drive, [0, 30, 61], [10, 70, 10]),
                 bar('support', 'base', dict(type='fixed'), [80, 0, 28], [10, 10, 56]),
                 bar('follower', 'support', hinge([80, 0, 56]), [80, 30, 61], [10, 70, 10]),
                 bar('bridge', 'driver', hinge([0, 60, 66]), [40, 60, 71], [90, 10, 10])]
        loop = dict(parent='bridge', child='follower', at=[80, 60, 66], axis=[0, 0, 1])
        sensor = dict(body='bridge', name='range', model='vl53l1x', at=[40, 60, 76], axis=[0, 0, 1])
        program = ('def step(obs):\n'
                   '    assert "range" in obs["sensors"]\n'
                   '    if obs["time"] >= .1: return {}\n'
                   '    return {name: .001 if name == "driver" else 0 for name in obs["motors"]}')
        design = dict(structure_v1=dict(links=links, loops=[loop], sensors=[sensor]), controller=program)
        result = simulate(design, ['0', 42])
        self.assertTrue(result['mechanical_validation'], result)
        self.assertAlmostEqual(result['duration_s'], .1, msg=str(result))
        loop['at'][0] = 150
        self.assertIn('unsupported_mount', simulate(design, ['0', 42])['validation']['faults'])

    def test_custom_wheels_and_slide(self):
        from RoboDesign.energy_assembly.benchmark import simulate
        spec = self.operate('read', 'spec')
        design = json.loads(spec.split('```json')[1].split('```')[0])
        robot = design['structure_v1']
        robot['wheels'] = []
        for index in range(4):
            side = (-1)**index
            front = (-1)**(index//2)*220
            name = f'tire{index}'
            robot['wheels'].append(name)
            axis = [0, side, 0]
            joint = dict(type='motor_hinge', motor='4310', axis=axis, at=[front, side*216, -35], range=[-180, 180])
            tire = dict(shape='cylinder', material='rubber', size=[130, 45], axis=axis, at=[front, side*238.5, -35])
            robot['links'].append(dict(name=name, parent='base', joint=joint, parts=[tire]))
        slider = dict(type='passive_slide', axis=[1, 0, 0], range=[-10, 10], at=[0, 0, 66])
        pad = dict(shape='box', size=[12, 12, 8], material='rubber', at=[0, 0, 70])
        robot['links'].append(dict(name='slider', parent='turn', joint=slider, parts=[pad]))
        design['controller'] += ' if obs["time"] < .7 else {}'
        result = simulate(design, ['2', 12])
        self.assertTrue(result['mechanical_validation'], result)
        self.assertAlmostEqual(result['duration_s'], .7, msg=str(result))

    def test_unconnected_motors_cannot_drive_joints(self):
        from RoboDesign.energy_assembly.rm_arm.mobile import Mobile, ROOT, WHEELS, chassis
        from RoboDesign.energy_assembly.rm_arm.transfer import Transfer, TransferFailure
        design = json.loads((ROOT/'design.json').read_text())
        task = Transfer(design, 0, configure=lambda scene: chassis(scene, design),
                        turret_height=Mobile.turret_height)
        model = task.model
        self.assertEqual([model.actuator(index).name for index in range(model.nu)],
                         ['axis_0', 'axis_1', 'axis_2', *WHEELS])
        self.assertEqual(model.neq, 0)
        with self.assertRaisesRegex(TransferFailure, 'axis_3, axis_4, axis_5, grip'):
            task.run()
        self.assertEqual(task.data.time, 0.)

    def test_mechanical_failure_only_zeros_its_slot(self):
        from RoboDesign.energy_assembly.benchmark import evaluate
        cases = [['0', 201], ['2', 202], ['5', 203]]
        failed = dict(mechanical_validation=False, modes=[], success=False, points=0)
        rows = [failed, dict(mechanical_validation=True, modes=['box'], success=True, points=100),
                dict(mechanical_validation=True, modes=['box'], success=False, points=65)]
        with patch.dict(os.environ, RM_WORKERS='1'), patch('RoboDesign.energy_assembly.benchmark.simulate', side_effect=rows):
            report = evaluate({}, cases)
        self.assertFalse(report['passed'])
        self.assertEqual(report['completed'], 1)
        self.assertAlmostEqual(report['score'], .9/3 + .1*165/300)

    def test_common_envelope(self):
        from RoboDesign.energy_assembly.benchmark import evaluate
        cases = [['0', 7], ['1', 8]]
        rows = [dict(mechanical_validation=True, modes=[mode], success=True, points=100) for mode in ('box', 'sphere')]
        with patch.dict(os.environ, RM_WORKERS='1'), patch('RoboDesign.energy_assembly.benchmark.simulate', side_effect=rows):
            report = evaluate({}, cases)
        self.assertFalse(report['passed'])
        self.assertEqual(report['score'], 0)
