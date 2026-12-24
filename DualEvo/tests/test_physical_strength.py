import csv
import io
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(os.environ.get('MARSI_E2E'), 'requires MuJoCo, EGL and OpenCV')
class PhysicalStrengthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dual_evo.physical import ROOT
        with patch.object(sys, 'path', [str(ROOT), *sys.path]):
            import experiment
        cls.sim = experiment

    def test_three_levels(self):
        from marsi.scenarios import scenario, initialize
        camera, parts, _ = self.design(dict(material='fr4', size_mm=[2, 64, 24], center_mm=[41, 0, 13]))
        model = self.sim.build(camera, parts, 'box')
        for level in ('L1', 'L2', 'L3'):
            setup = scenario(1234, level)
            self.assertEqual(setup, scenario(1234, level))
            self.assertTrue(60 < setup['mass_g'] < 150)
            self.assertNotEqual(setup['mass_g'], scenario(1235, level)['mass_g'])
            data = self.sim.mj.MjData(model)
            initialize(model, data, setup)
            self.assertAlmostEqual(data.body('load').xpos[1]*1000, setup['cargo_y_mm'])
            self.assertEqual(setup['cargo_y_mm'] == 0, level == 'L1')
            for index, (forward, lateral, angle) in enumerate(setup['cars_xy_mm_yaw_deg']):
                car = data.body(f'bot{index}')
                self.assertAlmostEqual(car.xpos[1]*1000, lateral)
                self.assertAlmostEqual(car.xmat[3], math.sin(math.radians(angle)))
                if level == 'L1':
                    self.assertEqual(abs(lateral), 55)
                    self.assertEqual(angle, 0)
                else:
                    side = 100 if level == 'L2' else 200
                    self.assertAlmostEqual(car.xpos[0]*1000, forward)
                    self.assertTrue(-450-side <= forward <= -450)
                    self.assertLessEqual(abs(lateral), side/2)
                    self.assertTrue(abs(angle) <= 45 if level == 'L2' else 0 <= angle < 360)

    def test_reverse_and_spin(self):
        camera, parts, _ = self.design(dict(material='fr4', size_mm=[2, 64, 24], center_mm=[41, 0, 13]))
        model = self.sim.build(camera, parts, 'box')
        data = self.sim.mj.MjData(model)
        self.sim.mj.mj_forward(model, data)
        start = data.body('bot0').xpos[0]
        center = data.body('bot1').xpos[:2].copy()
        data.ctrl[:] = [-3, -3, 3, -3]
        self.sim.mj.mj_step(model, data, nstep=1000)
        self.assertLess(data.body('bot0').xpos[0], start-.04)
        self.assertLess(math.dist(center, data.body('bot1').xpos[:2]), .005)
        self.assertGreater(abs(data.body('bot1').xmat[3]), .8)

    def design(self, *parts, sensor=None, mount='standard'):
        car = dict(parts=list(parts), sensor_on=sensor, mount=mount)
        return self.sim.compile_design(dict(camera='pi3', cars=[car, car]))

    def plate(self, material='fr4', thickness=1):
        return dict(material=material, center_mm=[40+thickness/2, 0, 16.5], size_mm=[thickness, 80, 30])

    def test_sections(self):
        for material, thickness in [('fr4', 1), ('fr4', 2), ('cfrp', 1), ('pla', 1.2)]:
            rating = self.design(self.plate(material, thickness))[2]['strength'][0][0]
            stress = self.sim.CAT['strength_policy']['properties'][material]['stress_mpa']
            limit = stress * 10 * thickness**2 / (6 * 20.5)
            self.assertAlmostEqual(rating['material_limit_n'], limit)
            self.assertAlmostEqual(rating['allowable_force_n'], min(rating['joint_limit_n'], limit)/3)
        tube = dict(material='al6061', center_mm=[42, 0, 30], stock='4x0.5', length_mm=80)
        rating = self.design(tube)[2]['strength'][0][0]
        self.assertAlmostEqual(rating['material_limit_n'], 240 * math.pi * (4**4 - 3**4) / (32*4*19))

    def test_bracket_options(self):
        camera, parts, standard = self.design(self.plate())
        _, stronger, reinforced = self.design(self.plate(), mount='reinforced')
        rating = standard['strength'][0][0]
        upgrade = reinforced['strength'][0][0]
        self.assertEqual(rating['limiting_mode'], 'bracket_yield')
        self.assertGreater(upgrade['allowable_force_n'], rating['allowable_force_n'])
        self.assertAlmostEqual(reinforced['total_cny']-standard['total_cny'], 4)
        baseline = self.sim.build(camera, parts, 'box')
        model = self.sim.build(camera, stronger, 'box')
        self.assertAlmostEqual(model.body('bot0').mass[0]-baseline.body('bot0').mass[0], .003)
        thicker = self.design(self.plate(thickness=2))[2]['strength'][0][0]
        for mode in ('hole_bearing', 'pull_through', 'edge_tear'):
            self.assertGreater(thicker['joint_limits_n'][mode], rating['joint_limits_n'][mode])
        with self.assertRaisesRegex(ValueError, 'edge distance'):
            self.design(dict(self.plate(), size_mm=[1,39,30]))
        with self.assertRaisesRegex(ValueError, 'edge distance'):
            self.design(dict(self.plate(), size_mm=[1,80,18]), mount='reinforced')
        with self.assertRaisesRegex(ValueError, 'mount'):
            self.design(self.plate(), mount='free')

    def test_mass_includes_ballast(self):
        camera, assemblies, _ = self.design(self.plate())
        bag = self.sim.sample('box', 'offcenter', 417)
        for packaging, parcel in [('carton', None), ('mailer', bag)]:
            for grams in (60, 150):
                model = self.sim.build(camera, assemblies, 'box', packaging, parcel, grams)
                self.assertAlmostEqual(model.body('load').mass[0]*1000, grams)

    def test_mailer_floor_contacts_and_settling(self):
        camera, assemblies, _ = self.design(self.plate())
        for index, profile in enumerate(('flat', 'loose', 'packed', 'offcenter', 'puffy', 'carton')):
            for offset, grams in enumerate((60, 150)):
                with self.subTest(profile=profile, grams=grams):
                    carton = profile == 'carton'
                    bag = None if carton else self.sim.sample('box', profile, 411 + 2*index + offset)
                    model = self.sim.build(camera, assemblies, 'box', 'carton' if carton else 'mailer', bag, grams)
                    data = self.sim.mj.MjData(model)
                    start = data.qpos[:2].copy()
                    self.sim.mj.mj_step(model, data, nstep=1000)
                    contacts = {model.geom(contact.geom2).name for contact in data.contact
                                if contact.geom1 == model.geom('floor').id and model.geom_bodyid[contact.geom2] == model.body('load').id}
                    self.assertEqual(contacts, {'cargo'} if carton else {f'support{number}' for number in range(4)})
                    self.assertLess(self.sim.np.linalg.norm(data.qpos[:2]-start), .0001)
                    self.assertLess(self.sim.np.linalg.norm(data.qvel[:3]), .0001)
                    data.qvel[0] = .02
                    self.sim.mj.mj_step(model, data, nstep=500)
                    stopped = data.qpos[:2].copy()
                    self.assertGreater(stopped[0], start[0])
                    self.sim.mj.mj_step(model, data, nstep=1000)
                    self.assertLess(self.sim.np.linalg.norm(data.qpos[:2]-stopped), .0001)
                    self.assertLess(self.sim.np.linalg.norm(data.qvel[:3]), .0001)

    def test_sensor_and_parent_loads(self):
        child = dict(self.plate(), center_mm=[41.5, 0, 16.5])
        _, assemblies, _ = self.design(child, self.plate(), sensor=0)
        names = ['pad0_0', 'pad0_1', 'fsr0', 'pad1_0', 'pad1_1', 'fsr1', 'floor']
        model = SimpleNamespace(geom=lambda key: SimpleNamespace(id=names.index(key)) if isinstance(key, str)
                                else SimpleNamespace(name=names[key]))
        log = self.sim.ContactLog(model, assemblies, csv.writer(io.StringIO()))
        data = SimpleNamespace(contact=[SimpleNamespace(geom=[geom, 6], frame=self.sim.np.eye(3), pos=[0]*3)
                                        for geom in [0, 2, 1]])

        def force(model, data, number, wrench):
            wrench[:] = [.3, -.4, 0, 0, 0, 0]

        with patch.object(self.sim.mj, 'mj_contactForce', force):
            self.assertEqual(log.record(model, data, 1), [1.5, 0.])
        self.assertEqual([row['peak_n'] for row in log.damage.records[0]], [1., 1.5])
        threshold = assemblies[0][1]['strength']['allowable_force_n']
        log.damage.update([[0., threshold], [0., 0.]], 2)
        self.assertIsNone(log.damage.failure)
        log.damage.update([[0., threshold + .001], [0., 0.]], 3)
        self.assertEqual(log.damage.failure['part'], 1)
        self.assertEqual(log.damage.failure['step_start_ms'], 3)

    def test_first_overload_stops_simulation(self):
        args = SimpleNamespace(task='box', packaging='carton', seed=42, loss=.05, delay_ms=100)
        with patch.dict(self.sim.CAT['strength_policy']['mount'], pcb_limit_per_anchor_n=.001), tempfile.TemporaryDirectory() as tmp:
            camera, assemblies, _ = self.design(self.plate())
            result = self.sim.simulate(args, camera, assemblies, Path(tmp), None)
            self.assertEqual(result['status'], 'hardware_failure')
            failed = result['failure']
            self.assertEqual(failed['limiting_mode'], 'chassis_anchor')
            self.assertEqual(result['time_s'], (failed['step_start_ms']+1)/1000)
            self.assertTrue(result['part_loads'][failed['car']][0]['damaged'])
            self.assertTrue((Path(tmp)/'end.png').exists())
            with (Path(tmp)/'steps.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), failed['step_start_ms']+1)
