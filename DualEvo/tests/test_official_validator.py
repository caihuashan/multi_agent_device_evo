import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv('ROBODESIGN_E2E') or os.getenv('MARSI_E2E'), 'requires MuJoCo')
class MechanicalAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        paths = patch.object(sys, 'path', [str(root), *sys.path])
        paths.start()
        cls.addClassCleanup(paths.stop)
        import mujoco
        import numpy
        from RoboDesign.energy_assembly import official_validator
        cls.mj = mujoco
        cls.np = numpy
        cls.validator = official_validator

    def fixture(self, extra='', mass=1, motor_x=0, output_y=-.013, joint_type='hinge'):
        xml = f'''<mujoco><worldbody>
          <geom name="deck" type="box" pos="0 0 .04" size=".19 .12 .04"/>
          <geom name="motor_shoulder" type="cylinder" zaxis="0 1 0" pos="{motor_x} -.04 .1" size=".02 .02"/>
          <geom name="flange_shoulder" type="cylinder" zaxis="0 1 0" pos="0 -.018 .1" size=".015 .002"/>
          <geom name="coupler_shoulder" type="cylinder" zaxis="0 1 0" pos="0 {output_y} .1" size=".01 .003"/>
          {extra}
          <body pos="0 0 .1">
            <joint name="axis_1" type="{joint_type}" axis="0 1 0" range="-95 10"/>
            <geom name="link" type="box" pos=".06 0 0" size=".06 .01 .008" mass="{mass}"/>
          </body></worldbody><actuator><motor name="axis_1" joint="axis_1" ctrlrange="-3 3"/></actuator></mujoco>'''
        model = self.mj.MjModel.from_xml_string(xml)
        data = self.mj.MjData(model)
        self.mj.mj_forward(model, data)
        groups = {model.geom(index).name: 'shoulder' for index in (1, 2, 3)}
        if '<geom name="motor_extra"' in extra:
            groups['motor_extra'] = 'extra'
        return self.validator.Inspection(model, data, range(model.ngeom), groups, data.body(0), self.np.zeros(3))

    def check_arm(self, fixture, degrees=()):
        drives = [self.validator.Drive('axis_1', 'axis_1', 'shoulder', 3.)]
        targets = [{'axis_1': self.np.radians(angle)} for angle in degrees]
        return self.validator.preflight(fixture, drives, targets)

    def test_valid_direct_drive(self):
        fixture = self.fixture()
        result = self.check_arm(fixture, [-90, 0])
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['inspection']['frames'], 181)
        self.assertEqual(fixture.data.time, 0.)
        self.assertEqual(fixture.data.qpos[0], 0.)

    def test_motor_into_beam(self):
        fixture = self.fixture('<geom name="rail" type="box" pos="0 -.065 .1" size=".01 .01 .02"/>')
        result = self.check_arm(fixture)
        self.assertEqual(result['faults'], ['interference'])
        self.assertAlmostEqual(result['inspection']['interference'][-1], -5., places=2)

    def test_coincident_motors_and_submillimetre_gap(self):
        for offset in [0, .0405]:
            with self.subTest(offset=offset):
                extra = f'<geom name="motor_extra" type="cylinder" zaxis="0 1 0" pos="{offset} -.04 .1" size=".02 .02"/>'
                result = self.check_arm(self.fixture(extra))
                self.assertIn('motor_clearance', result['faults'])
                self.assertEqual('interference' in result['faults'], offset == 0)
                self.assertAlmostEqual(result['inspection']['motor_gap_mm'], -40. if offset == 0 else .5)

    def test_excess_height(self):
        fixture = self.fixture('<geom name="mast" type="box" pos=".16 0 .17" size=".01 .01 .09"/>')
        result = self.check_arm(fixture)
        self.assertEqual(result['faults'], ['storage'])
        self.assertAlmostEqual(result['inspection']['storage_mm'][2], 260.)

    def test_floating_component(self):
        fixture = self.fixture('<geom name="loose" type="box" pos=".16 0 .17" size=".01 .01 .01"/>')
        result = self.check_arm(fixture)
        self.assertEqual(result['faults'], ['disconnected_parts'])
        self.assertEqual(result['inspection']['disconnected'], ['loose'])

    def test_drive_without_connected_shaft(self):
        result = self.check_arm(self.fixture(output_y=-.008))
        self.assertEqual(result['drive_faults']['axis_1'], 'disconnected_output')
        result = self.check_arm(self.fixture(motor_x=.01))
        self.assertEqual(result['drive_faults']['axis_1'], 'misaligned_drive')

    def test_motor_cannot_drive_slide_without_conversion(self):
        result = self.check_arm(self.fixture(joint_type='slide'))
        self.assertEqual(result['drive_faults']['axis_1'], 'unsupported_transmission')

    def test_mid_motion_collision(self):
        extra = '''<geom name="post" type="box" pos=".07 .04 .12" size=".01 .01 .04"/>
                   <geom name="stop" type="box" pos=".07 .02 .17" size=".01 .03 .01"/>'''
        fixture = self.fixture(extra)
        self.assertTrue(self.check_arm(fixture)['passed'])
        fixture.data.qpos[0] = -self.np.pi/2
        self.mj.mj_forward(fixture.model, fixture.data)
        endpoint = self.validator.Inspection(fixture.model, fixture.data, fixture.ids, {},
                                             fixture.data.body(0), self.np.zeros(3))
        self.assertTrue(self.check_arm(endpoint)['passed'])
        result = self.check_arm(self.fixture(extra), [-90])
        self.assertEqual(result['faults'], ['interference'])
        self.assertEqual(result['inspection']['interference'][:3], ['stop', 'link', 'deploy_preview'])

    def test_insufficient_holding_torque(self):
        result = self.check_arm(self.fixture(mass=10))
        self.assertEqual(result['faults'], ['holding_torque'])
        self.assertAlmostEqual(result['overloads']['axis_1']['required_nm'], 5.886)

    def test_joint_limit_rejected_without_moving(self):
        fixture = self.fixture()
        result = self.check_arm(fixture, [-110])
        self.assertEqual(result['faults'], ['joint_limits'])
        self.assertEqual(fixture.data.qpos[0], 0.)
