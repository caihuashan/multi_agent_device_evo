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

    def design(self, *parts, sensor=None):
        car = dict(parts=list(parts), sensor_on=sensor)
        return self.sim.compile_design(dict(camera='pi3', cars=[car, car]))

    def plate(self, material='fr4', thickness=1):
        return dict(material=material, center_mm=[40+thickness/2, 0, 16.5], size_mm=[thickness, 80, 30])

    def test_sections(self):
        for material, thickness in [('fr4', 1), ('fr4', 2), ('cfrp', 1), ('pla', 1.2)]:
            rating = self.design(self.plate(material, thickness))[2]['strength'][0][0]
            stress = self.sim.CAT['strength_policy']['properties'][material]['stress_mpa']
            limit = stress * 10 * thickness**2 / (6 * 19.5)
            self.assertAlmostEqual(rating['material_limit_n'], limit)
            self.assertAlmostEqual(rating['allowable_force_n'], min(60, limit)/3)
        tube = dict(material='al6061', center_mm=[42, 0, 30], stock='4x0.5', length_mm=80)
        rating = self.design(tube)[2]['strength'][0][0]
        self.assertAlmostEqual(rating['material_limit_n'], 240 * math.pi * (4**4 - 3**4) / (32*4*12))

    def test_mass_includes_ballast(self):
        camera, assemblies, _ = self.design(self.plate())
        bag = self.sim.sample('box', 'offcenter', 417)
        for packaging, parcel in [('carton', None), ('mailer', bag)]:
            for grams in (60, 150):
                model = self.sim.build(camera, assemblies, 'box', packaging, parcel, grams)
                self.assertAlmostEqual(model.body('load').mass[0]*1000, grams)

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
            wrench[:] = [3, -4, 0, 0, 0, 0]

        with patch.object(self.sim.mj, 'mj_contactForce', force):
            self.assertEqual(log.record(model, data, 1), [15., 0.])
        self.assertEqual([row['peak_n'] for row in log.damage.records[0]], [10., 15.])
        threshold = assemblies[0][1]['strength']['allowable_force_n']
        log.damage.update([[0., threshold], [0., 0.]], 2)
        self.assertIsNone(log.damage.failure)
        log.damage.update([[0., threshold + .001], [0., 0.]], 3)
        self.assertEqual(log.damage.failure['part'], 1)
        self.assertEqual(log.damage.failure['step_start_ms'], 3)

    def test_first_overload_stops_simulation(self):
        args = SimpleNamespace(task='box', packaging='carton', seed=42, loss=.05, delay_ms=100)
        with patch.dict(self.sim.CAT['strength_policy'], assumed_joint_limit_n=.001), tempfile.TemporaryDirectory() as tmp:
            camera, assemblies, _ = self.design(self.plate())
            result = self.sim.simulate(args, camera, assemblies, Path(tmp), None)
            self.assertEqual(result['status'], 'hardware_failure')
            failed = result['failure']
            self.assertEqual(failed['limiting_mode'], 'joint')
            self.assertEqual(result['time_s'], (failed['step_start_ms']+1)/1000)
            self.assertTrue(result['part_loads'][failed['car']][0]['damaged'])
            self.assertTrue((Path(tmp)/'end.png').exists())
            with (Path(tmp)/'steps.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), failed['step_start_ms']+1)
